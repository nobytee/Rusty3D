//! Gaussian splats: a place photographed from all sides and kept as millions of soft coloured blobs. PLY as the training programs write
//! it and as SuperSplat packs it, SPLAT, and SPZ. The colour is the one from straight ahead; how it changes with the side one looks from
//! (the spherical harmonics) is left out.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rayon::prelude::*;

use crate::near::Near;
use crate::ply::{self, Column, Table};
use crate::points::{Bytes, Rows, crowd};
use crate::raster::{Quality, View};
use crate::space::V;
use crate::{Body, Error, Mesh, Up, zstd};

/// The most that are kept: of more every second or third, each larger.
const MOST: usize = 4_000_000;
/// The file's own limit is far higher; no scene has so many.
const MOST_PACKED: usize = 32_000_000;

#[derive(Clone, Copy)]
pub struct Splat {
    at: V,
    /// How it spreads: xx, xy, xz, yy, yz, zz.
    spread: [f32; 6],
    /// `0xRRGGBB` and how solid it is in the highest byte; 0: nothing to see.
    colour: u32,
}

const NONE: Splat = Splat { at: [0.0; 3], spread: [0.0; 6], colour: 0 };

pub struct Splats {
    /// Those that are seen most come first, in [`CLASSES`] classes; within one as in the file, where neighbours are often together.
    all: Vec<Splat>,
}

const CLASSES: usize = 16;

impl Splat {
    /// `size`: along its own three axes; `turn`: a quaternion, the real part first.
    fn new(at: V, size: V, turn: [f32; 4], [r, g, b, a]: [u8; 4]) -> Splat {
        let one = 1.0 / turn.iter().map(|v| v * v).sum::<f32>().sqrt();
        let [w, x, y, z] = turn.map(|v| v * one);
        let axes = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
            [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
            [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let long: [V; 3] = std::array::from_fn(|k| axes[k].map(|v| v * size[k]));
        let of = |i: usize, j: usize| long[0][i] * long[0][j] + long[1][i] * long[1][j] + long[2][i] * long[2][j];
        let spread = [of(0, 0), of(0, 1), of(0, 2), of(1, 1), of(1, 2), of(2, 2)];
        // (this is also false for what is no number)
        let fine = at.iter().chain(&spread).all(|v| v.abs() < 1e18);
        if a < 3 || !fine { NONE } else { Splat { at, spread, colour: u32::from_be_bytes([a, r, g, b]) } }
    }

    /// The cameras of the training programs look along z with y pointing down.
    fn upright(self) -> Splat {
        let ([x, y, z], [xx, xy, xz, yy, yz, zz]) = (self.at, self.spread);
        Splat { at: [x, -y, -z], spread: [xx, -xy, -xz, yy, yz, zz], ..self }
    }

    /// About its area from any side.
    fn area(&self) -> f32 {
        let [xx, xy, xz, yy, yz, zz] = self.spread;
        (xx * yy - xy * xy + xx * zz - xz * xz + yy * zz - yz * yz).max(0.0).sqrt()
    }
}

fn byte(v: f32) -> u8 {
    (v * 255.0 + 0.5) as u8
}

/// The first number of the harmonics as a share of full light.
fn first(v: f32) -> u8 {
    byte(0.5 + 0.282_094_8 * v)
}

fn solid(v: f32) -> u8 {
    byte(1.0 / (1.0 + (-v).exp()))
}

/// `bits` of a number from `at` on, as a share of the most they can say.
fn share(v: u32, at: u32, bits: u32) -> f32 {
    let most = (1u32 << bits) - 1;
    (v >> at & most) as f32 / most as f32
}

/// A turn of which the largest of the four numbers was left out: all of them together have the length 1. `which` one it is.
fn turn_of([a, b, c]: V, which: u32) -> [f32; 4] {
    let d = (1.0 - a * a - b * b - c * c).max(0.0).sqrt();
    match which {
        0 => [d, a, b, c],
        1 => [a, d, b, c],
        2 => [a, b, d, c],
        _ => [a, b, c, d],
    }
}

/// `one` makes a splat from a row; of too many rows only some are kept, and cover for the others.
fn read(rows: &Rows, near: &Near, one: impl Fn(usize, &[u8]) -> Splat + Sync) -> Result<Vec<Splat>, Error> {
    let step = rows.count.div_ceil(MOST);
    rows.every(step, NONE, near, |i, r| wider(one(i, r), step))
}

fn wider(s: Splat, step: usize) -> Splat {
    if step == 1 { s } else { Splat { spread: s.spread.map(|v| v * step as f32), ..s } }
}

// ---------------------------------------------------------------------------------------------------------------------
// The formats
// ---------------------------------------------------------------------------------------------------------------------

struct Usual {
    at: [Column; 3],
    size: [Column; 3],
    turn: [Column; 4],
    colour: [Column; 3],
    solid: Column,
}

fn usual(t: &Table) -> Option<Usual> {
    let [a, b, c] = t.three([&[b"rot_0"], &[b"rot_1"], &[b"rot_2"]])?;
    Some(Usual {
        at: t.three([&[b"x"], &[b"y"], &[b"z"]])?,
        size: t.three([&[b"scale_0"], &[b"scale_1"], &[b"scale_2"]])?,
        turn: [a, b, c, t.find(&[b"rot_3"])?],
        colour: t.three([&[b"f_dc_0"], &[b"f_dc_1"], &[b"f_dc_2"]])?,
        solid: t.find(&[b"opacity"])?,
    })
}

/// SuperSplat's: each 256 have a box, and numbers of 11 and 10 bits say where in it they are.
struct Packed {
    low: [Column; 3],
    high: [Column; 3],
    small: [Column; 3],
    large: [Column; 3],
    dark: Option<([Column; 3], [Column; 3])>,
    words: [Column; 4],
}

fn packed(chunk: &Table, t: &Table) -> Option<Packed> {
    let [a, b, c] = t.three([&[b"packed_position"], &[b"packed_rotation"], &[b"packed_scale"]])?;
    let dark = chunk.three([&[b"min_r"], &[b"min_g"], &[b"min_b"]]).zip(chunk.three([&[b"max_r"], &[b"max_g"], &[b"max_b"]]));
    Some(Packed {
        low: chunk.three([&[b"min_x"], &[b"min_y"], &[b"min_z"]])?,
        high: chunk.three([&[b"max_x"], &[b"max_y"], &[b"max_z"]])?,
        small: chunk.three([&[b"min_scale_x"], &[b"min_scale_y"], &[b"min_scale_z"]])?,
        large: chunk.three([&[b"max_scale_x"], &[b"max_scale_y"], &[b"max_scale_z"]])?,
        dark,
        words: [a, b, c, t.find(&[b"packed_color"])?],
    })
}

/// A PLY, when it has splats. `file`: all of it, or its beginning when it is on the disk.
pub fn from_ply(file: &[u8], source: Bytes, near: &Near) -> Option<Result<Mesh, Error>> {
    let (tables, start) = ply::tables(file)?;
    let first_of = |t: &Table| Some((usual(t)?, t.row?));
    if let Some((u, row)) = tables.first().and_then(first_of) {
        let made = Rows::new(source, start as u64, row, tables[0].count).and_then(|rows| {
            let all = read(&rows, near, |_, r| {
                let of = |c: Column| c.get(r) as f32;
                let [red, green, blue] = u.colour.map(|c| first(of(c)));
                Splat::new(u.at.map(of), u.size.map(|c| of(c).exp()), u.turn.map(of), [red, green, blue, solid(of(u.solid))]).upright()
            })?;
            mesh(all, rows.count, near)
        });
        return Some(made);
    }
    let [chunk, t, ..] = &tables[..] else { return None };
    let (p, wide, row) = (packed(chunk, t)?, chunk.row?, t.row?);
    Some((|| {
        let long = usize::try_from(chunk.count).ok().and_then(|n| n.checked_mul(wide)).filter(|n| *n <= MOST_PACKED / 256 * 256).ok_or(Error::TooBig)?;
        let boxes = source.some(start as u64, long)?;
        let rows = Rows::new(source, (start + long) as u64, row, t.count)?;
        let all = read(&rows, near, |i, r| {
            let Some(own) = boxes.get(i / 256 * wide..).and_then(|b| b.get(..wide)) else { return NONE };
            let within = |low: [Column; 3], high: [Column; 3], v: V| -> V {
                std::array::from_fn(|k| {
                    let (low, high) = (low[k].get(own) as f32, high[k].get(own) as f32);
                    low + (high - low) * v[k]
                })
            };
            let [at, turn, size, colour] = p.words.map(|c| c.get(r) as u32);
            let three = |v: u32| [share(v, 21, 11), share(v, 11, 10), share(v, 0, 11)];
            let light = [24, 16, 8].map(|at| share(colour, at, 8));
            let [red, green, blue] = p.dark.map_or(light, |(low, high)| within(low, high, light)).map(byte);
            let turn = turn_of([20, 10, 0].map(|at| (share(turn, at, 10) - 0.5) * std::f32::consts::SQRT_2), turn >> 30);
            Splat::new(within(p.low, p.high, three(at)), within(p.small, p.large, three(size)).map(f32::exp), turn, [red, green, blue, colour as u8]).upright()
        })?;
        mesh(all, rows.count, near)
    })())
}

pub fn is_splat_head(head: &[u8]) -> bool {
    // (it has no mark of its own: the first ones have a place and a size that are numbers)
    let float = |r: &[u8], at: usize| f32::from_le_bytes([r[at], r[at + 1], r[at + 2], r[at + 3]]);
    head.len() >= 32 && head.chunks_exact(32).take(16).all(|r| (0..6).all(|k| float(r, k * 4).abs() < 1e9) && (3..6).all(|k| float(r, k * 4) >= 0.0))
}

/// 32 bytes each: three numbers for the place, three for the size, four bytes of colour, four for the turn.
pub fn splat(source: Bytes, near: &Near) -> Result<Mesh, Error> {
    let rows = Rows::new(source, 0, 32, u64::MAX)?;
    let all = read(&rows, near, |_, r| {
        let float = |at: usize| f32::from_le_bytes([r[at], r[at + 1], r[at + 2], r[at + 3]]);
        let turn = [28, 29, 30, 31].map(|i| (r[i] as f32 - 128.0) / 128.0);
        Splat::new([0, 4, 8].map(float), [12, 16, 20].map(float), turn, [r[24], r[25], r[26], r[27]]).upright()
    })?;
    mesh(all, rows.count, near)
}

pub fn is_spz_head(head: &[u8]) -> bool {
    head.starts_with(&[0x1f, 0x8b]) || head.starts_with(b"NGSP")
}

/// Niantic's: first all places, then how solid all are, all colours, sizes and turns. One packed stream, or since version 4 one for each.
pub fn spz(data: &[u8], near: &Near) -> Result<Mesh, Error> {
    let split = data.starts_with(b"NGSP");
    let mut stream = flate2::read::GzDecoder::new(data);
    let mut head = [0; 16];
    if split {
        head.copy_from_slice(data.get(..16).ok_or(Error::Empty)?);
    } else {
        stream.read_exact(&mut head)?;
    }
    let number = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let (version, count) = (number(4), number(8) as usize);
    if !head.starts_with(b"NGSP") || !(2..=4).contains(&version) || split != (version == 4) {
        return Err(Error::Unsupported);
    }
    if count > MOST_PACKED {
        return Err(Error::TooBig);
    }
    let sizes = [9, 1, 3, 3, if version == 2 { 3 } else { 4 }];
    near.take(count * 20)?;
    let mut parts: [Vec<u8>; 5] = Default::default();
    if split {
        // (a list says how long each part is; they stand one after the other behind it)
        let whole = |at: usize| data.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap_or_default())).ok_or(Error::Empty);
        let list = data.get(16..20).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).ok_or(Error::Empty)?;
        let mut at = list.saturating_add(head[15] as usize * 16);
        let mut places = Vec::new();
        for i in 0..5 {
            let long = usize::try_from(whole(list.saturating_add(i * 16))?).unwrap_or(usize::MAX);
            let end = at.checked_add(long).ok_or(Error::Empty)?;
            places.push(data.get(at..end).ok_or(Error::Empty)?);
            at = end;
        }
        let cancel = near.cancel;
        parts.par_iter_mut().zip(places).zip(sizes).try_for_each(|((part, from), size)| {
            *part = zstd::unpack(from, count * size, false, cancel)?;
            Ok::<_, Error>(())
        })?;
    } else {
        for (part, size) in parts.iter_mut().zip(sizes) {
            // (piece by piece: a file that says it has millions and has none does not get their memory)
            while part.len() < count * size {
                near.go_on()?;
                let piece = (count * size - part.len()).min(1 << 20) as u64;
                if stream.by_ref().take(piece).read_to_end(part)? == 0 {
                    return Err(Error::Empty);
                }
            }
        }
    }
    if parts.iter().zip(sizes).any(|(p, size)| p.len() < count * size) || count == 0 {
        return Err(Error::Empty);
    }
    let [places, solids, colours, scales, turns] = &parts;
    let unit = 1.0 / (1u32 << head[13].min(23)) as f32;
    let step = count.div_ceil(MOST);
    let all = (0..count.div_ceil(step)).into_par_iter().map(|i| {
        let i = i * step;
        let at = std::array::from_fn(|k| {
            let b = &places[i * 9 + k * 3..];
            (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 * unit
        });
        let size = std::array::from_fn(|k| (scales[i * 3 + k] as f32 / 16.0 - 10.0).exp());
        let [r, g, b] = std::array::from_fn(|k| first((colours[i * 3 + k] as f32 / 255.0 - 0.5) / 0.15));
        // (here the real part is the last one)
        let [x, y, z, w] = if version == 2 {
            turn_of(std::array::from_fn(|k| turns[i * 3 + k] as f32 / 127.5 - 1.0), 3)
        } else {
            let v = u32::from_le_bytes([turns[i * 4], turns[i * 4 + 1], turns[i * 4 + 2], turns[i * 4 + 3]]);
            // nine bits and a sign each
            turn_of([20, 10, 0].map(|at| (share(v, at, 9) * std::f32::consts::FRAC_1_SQRT_2) * if v >> (at + 9) & 1 == 1 { -1.0 } else { 1.0 }), v >> 30)
        };
        wider(Splat::new(at, size, [w, x, y, z], [r, g, b, solids[i]]), step)
    });
    mesh(all.collect(), count, near)
}

fn mesh(mut all: Vec<Splat>, count: usize, near: &Near) -> Result<Mesh, Error> {
    if all.par_iter().any(|s| s.colour == 0) {
        all.retain(|s| s.colour != 0);
    }
    near.go_on()?;
    let (min, max) = subject(&all).ok_or(Error::Empty)?;
    let mid: V = std::array::from_fn(|k| (min[k] + max[k]) * 0.5);
    let wide = (0..3).map(|k| (max[k] - min[k]).powi(2)).sum::<f32>().max(1e-30) * 0.25;
    // How much of the picture each one is. While it is turned there is time only for some: these should be the ones that matter.
    // (squared: what is far away is smaller, and most of it is beside the picture)
    let weight = |s: &Splat| (s.colour >> 24) as f32 * s.area() / wide / (4.0 + (0..3).map(|k| (s.at[k] - mid[k]).powi(2)).sum::<f32>() / wide).powi(2);
    let mut some: Vec<f32> = all.iter().step_by((all.len() / 20_000).max(1)).map(weight).collect();
    some.sort_unstable_by(|a, b| b.total_cmp(a));
    let edges: [f32; CLASSES - 1] = std::array::from_fn(|i| some[(i + 1) * some.len() / CLASSES]);
    // (and somewhat by chance: of a thing made of many small ones all would be missing, and now each part of it keeps some)
    let luck = |i: usize| 0.25 * 16f32.powf(((i as u32).wrapping_mul(0x9E37_79B1) >> 16) as f32 / 65536.0);
    let class: Vec<u8> = all.par_iter().enumerate().map(|(i, s)| edges.partition_point(|e| *e > weight(s) * luck(i)) as u8).collect();
    let sorted: Vec<Vec<Splat>> = (0..CLASSES as u8).into_par_iter().map(|c| all.iter().zip(&class).filter(|(_, of)| **of == c).map(|(s, _)| *s).collect()).collect();
    let mut left = &mut all[..];
    let mut to = Vec::new();
    for s in &sorted {
        let (own, rest) = left.split_at_mut(s.len());
        to.push(own);
        left = rest;
    }
    to.into_par_iter().zip(&sorted).for_each(|(to, from)| to.copy_from_slice(from));
    Mesh::of(Body::Splats(Splats { all }), min, max, Up::Y, count).ok_or(Error::Empty)
}

/// The box around what the scene is about. Around it there is mostly a room or a sky, ten times as large and with few splats: the picture
/// is made for the crowd in the middle.
fn subject(all: &[Splat]) -> Option<(V, V)> {
    let some: Vec<V> = all.iter().step_by((all.len() / 50_000).max(1)).map(|s| s.at).collect();
    let part = |mut v: Vec<f32>, p: f32| {
        v.sort_unstable_by(f32::total_cmp);
        v.get(((v.len().max(1) - 1) as f32 * p) as usize).copied().unwrap_or(0.0)
    };
    let far = |a: &V, b: &V| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
    let mut mid: V = std::array::from_fn(|k| part(some.iter().map(|p| p[k]).collect(), 0.5));
    let mut half = f32::INFINITY;
    for _ in 0..4 {
        half = part(some.iter().map(|p| far(p, &mid)).collect(), 0.45);
        let close: Vec<&V> = some.iter().filter(|p| far(p, &mid) <= half * 1.5).collect();
        mid = std::array::from_fn(|k| part(close.iter().map(|p| p[k]).collect(), 0.5));
    }
    let most = part(some.iter().map(|p| far(p, &mid)).collect(), 0.97);
    let close: Vec<V> = if most > half * 3.0 { some.iter().filter(|p| far(p, &mid) <= half * 1.4).copied().collect() } else { some };
    crowd(close.len(), |i| close[i])
}

// ---------------------------------------------------------------------------------------------------------------------
// The picture
// ---------------------------------------------------------------------------------------------------------------------

/// The picture is made in squares: in each the splats are laid one behind the other, from the nearest on, until nothing shines through
/// any more. Most of a scene is never looked at that way.
const SIDE: usize = 32;
/// How far a splat reaches: here it is as good as gone.
const REACH: f32 = 8.4;

/// A splat on the screen: its middle, the inverse of its spread, and how far it reaches across and down. `colour` 0: not seen.
#[derive(Clone, Copy, Default)]
struct Flat {
    x: f32,
    y: f32,
    a: f32,
    b: f32,
    c: f32,
    wide: f32,
    high: f32,
    colour: u32,
}

/// See `raster::Scratch`.
#[derive(Default)]
pub struct Scratch {
    flats: Vec<Flat>,
    near: Vec<f32>,
    lists: Vec<AtomicU64>,
    tiles: Vec<u32>,
}

impl Splats {
    pub fn draw(&self, view: &View, (w, h): (usize, usize), quality: Quality, scratch: &mut Scratch, go: &(impl Fn() -> bool + Sync)) -> Option<Vec<u8>> {
        /// While it is turned: so many, the most visible ones.
        const MOVING: usize = 600_000;
        /// The most places in the lists of all squares. (A scene of splats that all fill the picture would take gigabytes.)
        const PLACES: usize = 48_000_000;
        let mut n = if quality == Quality::Fast { self.all.len().min(MOVING) } else { self.all.len() };
        // (these cover for the others)
        let grown = (self.all.len() as f32 / n as f32).sqrt().min(3.0);
        let (across, down) = (w.div_ceil(SIDE), h.div_ceil(SIDE));
        let squares = across * down;
        let Scratch { flats, near, lists, tiles } = scratch;
        if flats.len() < n {
            flats.resize(n, Flat::default());
            near.resize(n, 0.0);
        }
        let run = (n / (rayon::current_num_threads() * 4)).clamp(1 << 11, 1 << 16);
        let mut starts: Vec<Vec<u32>> = flats[..n]
            .par_chunks_mut(run)
            .zip(near[..n].par_chunks_mut(run))
            .zip(self.all[..n].par_chunks(run))
            .map(|((flats, near), splats)| {
                let mut counts = vec![0u32; squares];
                if go() {
                    for ((flat, near), s) in flats.iter_mut().zip(near).zip(splats) {
                        (*flat, *near) = laid(s, grown, view, w, h);
                        if flat.colour != 0 {
                            each_square(flat, across, down, |i| counts[i] += 1);
                        }
                    }
                }
                counts
            })
            .collect();
        // where in the one long list each square's own begins, and there each run's own
        let (mut places, mut runs) = (0, starts.len());
        let mut begins = vec![0usize; squares + 1];
        for (i, begin) in begins.iter_mut().take(squares).enumerate() {
            *begin = starts.iter().map(|s| s[i] as usize).sum();
        }
        while begins.iter().sum::<usize>() > PLACES && runs > 1 {
            runs -= 1;
            begins.iter_mut().zip(&starts[runs]).for_each(|(b, s)| *b -= *s as usize);
        }
        n = n.min(runs * run);
        for (i, begin) in begins.iter_mut().enumerate() {
            let own = std::mem::replace(begin, places);
            let mut at = places;
            for s in starts.iter_mut().take(runs).filter(|_| i < squares) {
                at += std::mem::replace(&mut s[i], at as u32) as usize;
            }
            places += own;
        }
        if lists.len() < places {
            lists.resize_with(places, AtomicU64::default);
        }
        let (flats, near) = (&flats[..n], &near[..n]);
        flats.par_chunks(run).zip(near.par_chunks(run)).zip(starts.par_iter_mut()).enumerate().for_each(|(r, ((flats, near), at))| {
            for (i, (flat, near)) in flats.iter().zip(near).enumerate() {
                if flat.colour != 0 {
                    // (first by the distance, and then by the number: the picture is the same each time)
                    let key = (near.to_bits() as u64) << 32 | (r * run + i) as u64;
                    each_square(flat, across, down, |i| {
                        lists[at[i] as usize].store(key, Relaxed);
                        at[i] += 1;
                    });
                }
            }
        });
        if !go() {
            return None;
        }
        tiles.resize(squares * SIDE * SIDE, 0);
        tiles.par_chunks_mut(SIDE * SIDE).with_max_len(1).enumerate().for_each_init(
            || (Vec::new(), Square::new()),
            |(keys, square), (i, out)| {
                if go() {
                    keys.clear();
                    keys.extend(lists[begins[i]..begins[i + 1]].iter().map(|k| k.load(Relaxed)));
                    square.fill(keys, flats, [i % across, i / across], out);
                }
            },
        );
        let tiles = &tiles[..];
        let mut data = vec![0u8; w * h * 4];
        data.par_chunks_mut(w * 4 * 8).enumerate().for_each(|(i, rows)| {
            for (j, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = i * 8 + j;
                for (x, out) in row.chunks_mut(SIDE * 4).enumerate() {
                    let from = &tiles[((y / SIDE * across + x) * SIDE + y % SIDE) * SIDE..][..out.len() / 4];
                    out.chunks_exact_mut(4).zip(from).for_each(|(out, c)| out.copy_from_slice(&c.to_le_bytes()));
                }
            }
        });
        go().then_some(data)
    }
}

#[inline(always)]
fn each_square(f: &Flat, across: usize, down: usize, mut each: impl FnMut(usize)) {
    let at = |v: f32, most: usize| ((v.max(0.0) as usize) / SIDE).min(most - 1);
    let (left, right) = (at(f.x - f.wide, across), at(f.x + f.wide, across));
    for y in at(f.y - f.high, down)..=at(f.y + f.high, down) {
        (left..=right).for_each(|x| each(y * across + x));
    }
}

/// The splat as the eye sees it, and how far it is.
#[inline(always)]
fn laid(s: &Splat, grown: f32, view: &View, w: usize, h: usize) -> (Flat, f32) {
    let none = (Flat::default(), 0.0);
    let [r, u, f] = view.turn(s.at);
    // What stands between the eye and the scene is a wall that was behind the photographer.
    let clear = (f / view.away - 0.45) * 8.0;
    // (written so that what is no number is left out too)
    if !(clear > 0.0) {
        return none;
    }
    let one = view.scale / f;
    let (x, y) = (view.centre[0] + r * one, view.centre[1] - u * one);
    // how the place on the screen changes with the place in the scene
    let (across, down) = (r / f, u / f);
    let to: [V; 2] = [std::array::from_fn(|k| (view.axes[0][k] - view.axes[2][k] * across) * one), std::array::from_fn(|k| -(view.axes[1][k] - view.axes[2][k] * down) * one)];
    let [xx, xy, xz, yy, yz, zz] = s.spread.map(|v| v * grown);
    let by = |v: V| [xx * v[0] + xy * v[1] + xz * v[2], xy * v[0] + yy * v[1] + yz * v[2], xz * v[0] + yz * v[1] + zz * v[2]];
    let dot = |a: V, b: V| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (p, q) = (by(to[0]), by(to[1]));
    // (none is smaller than a part of a pixel, or it would come and go while the scene turns)
    let (a, b, c) = (dot(to[0], p) + 0.2, dot(to[0], q), dot(to[1], q) + 0.2);
    let det = a * c - b * b;
    let (wide, high) = ((a * REACH).sqrt(), (c * REACH).sqrt());
    if !(det > 0.0 && x + wide > 0.0 && y + high > 0.0 && x - wide < w as f32 && y - high < h as f32) {
        return none;
    }
    let one = 1.0 / det;
    let solid = ((s.colour >> 24) as f32 * clear.min(1.0)) as u32;
    let colour = if solid == 0 { 0 } else { s.colour & 0xff_ffff | solid << 24 };
    (Flat { x, y, a: c * one, b: -b * one, c: a * one, wide, high, colour }, f)
}

/// What a thread draws a square in.
struct Square {
    /// How much still shines through, and the light so far.
    left: [[f32; SIDE]; SIDE],
    light: [[[f32; SIDE]; 3]; SIDE],
}

impl Square {
    fn new() -> Self {
        Square { left: [[1.0; SIDE]; SIDE], light: [[[0.0; SIDE]; 3]; SIDE] }
    }

    fn fill(&mut self, mut keys: &mut [u64], flats: &[Flat], at: [usize; 2], out: &mut [u32]) {
        const GONE: f32 = 0.004;
        const LOOK: usize = 32;
        if keys.is_empty() {
            return out.fill(0);
        }
        self.left = [[1.0; SIDE]; SIDE];
        self.light = [[[0.0; SIDE]; 3]; SIDE];
        let mut open = u32::MAX;
        // (sorted only as far as they are seen)
        'all: while !keys.is_empty() {
            let n = (keys.len() / 8).max(256).min(keys.len());
            if n < keys.len() {
                keys.select_nth_unstable(n - 1);
            }
            let (now, rest) = keys.split_at_mut(n);
            now.sort_unstable();
            for some in now.chunks(LOOK) {
                for key in some {
                    self.lay(&flats[*key as u32 as usize], at, open);
                }
                for (y, row) in self.left.iter().enumerate() {
                    if open >> y & 1 == 1 && row.iter().fold(0f32, |a, v| a.max(*v)) < GONE {
                        open &= !(1 << y);
                    }
                }
                if open == 0 {
                    break 'all;
                }
            }
            keys = rest;
        }
        for ((out, left), light) in out.chunks_exact_mut(SIDE).zip(&self.left).zip(&self.light) {
            for (x, out) in out.iter_mut().enumerate() {
                let full = 1.0 - left[x];
                let one = 1.0 / full.max(1e-6);
                let part = |k: usize| (light[k][x] * one).min(255.0) as u32;
                *out = if full < 0.004 { 0 } else { ((full * 255.0 + 0.5) as u32) << 24 | part(0) << 16 | part(1) << 8 | part(2) };
            }
        }
    }

    #[inline(always)]
    fn lay(&mut self, f: &Flat, at: [usize; 2], open: u32) {
        let [left, top] = at.map(|v| (v * SIDE) as f32);
        let (x, y) = (f.x - left - 0.5, f.y - top - 0.5);
        let from = (y - f.high).ceil().max(0.0) as usize;
        let to = ((y + f.high).floor() + 1.0).clamp(0.0, SIDE as f32) as usize;
        let c = f.colour;
        let solid = (c >> 24) as f32 / 255.0;
        let light = [(c >> 16 & 255) as f32, (c >> 8 & 255) as f32, (c & 255) as f32];
        let one = 1.0 / f.a;
        for row in from..to {
            if open >> row & 1 == 0 {
                continue;
            }
            let dy = row as f32 - y;
            let (b, c) = (f.b * dy, f.c * dy * dy);
            // where in this row it begins and ends
            let half = b * b - f.a * (c - REACH);
            if half <= 0.0 {
                continue;
            }
            let (mid, half) = (x - b * one, half.sqrt() * one);
            let begin = (mid - half).ceil().max(0.0) as usize;
            let end = ((mid + half).floor() + 1.0).clamp(0.0, SIDE as f32) as usize;
            if begin >= end {
                continue;
            }
            let through = &mut self.left[row][begin..end];
            let [red, green, blue] = &mut self.light[row];
            let lights = red[begin..end].iter_mut().zip(&mut green[begin..end]).zip(&mut blue[begin..end]);
            for (i, (through, ((red, green), blue))) in through.iter_mut().zip(lights).enumerate() {
                let dx = (begin as i32 + i as i32) as f32 - x;
                // e^(-q/2), nearly: so far as it reaches this differs by less than the eye sees, and it needs no table
                let v = (1.0 - 0.0585 * ((f.a * dx + 2.0 * b) * dx + c)).max(0.0);
                let v = v * v;
                let v = v * v;
                let part = v * v * solid * *through;
                *through -= part;
                *red += part * light[0];
                *green += part * light[1];
                *blue += part * light[2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::{Camera, render};

    /// Some blobs on a ball: place, size, turn, colour, how solid.
    fn scene() -> Vec<(V, V, [f32; 4], [f32; 4])> {
        (0..3000)
            .map(|i| {
                let (a, z) = (i as f32 * 2.399_963, i as f32 / 1500.0 - 1.0);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let t = [1.0, a.sin() * 0.4, z * 0.5, 0.2f32];
                let one = 1.0 / t.iter().map(|v| v * v).sum::<f32>().sqrt();
                ([a.cos() * r, z * 1.5, a.sin() * r], [0.05, 0.08, 0.03], t.map(|v| v * one), [0.9, 0.5 + z * 0.4, 0.2, 0.9])
            })
            .collect()
    }

    fn ply_file() -> Vec<u8> {
        let names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
        let mut d = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", scene().len()).into_bytes();
        names.iter().for_each(|n| d.extend(format!("property float {n}\n").bytes()));
        d.extend(b"end_header\n");
        for (p, s, t, c) in scene() {
            let colour = [c[0], c[1], c[2]].map(|v| (v - 0.5) / 0.282_094_8);
            let all = [&p[..], &colour, &[7.0, (c[3] / (1.0 - c[3])).ln()], &s.map(f32::ln), &t].concat();
            all.iter().for_each(|v| d.extend(v.to_le_bytes()));
        }
        d
    }

    fn splat_file() -> Vec<u8> {
        let mut d = Vec::new();
        for (p, s, t, c) in scene() {
            p.iter().chain(&s).for_each(|v| d.extend(v.to_le_bytes()));
            d.extend(c.map(byte));
            d.extend(t.map(|v| (v * 128.0 + 128.0).round().min(255.0) as u8));
        }
        d
    }

    fn spz_file(version: u32) -> Vec<u8> {
        let s = scene();
        let mut d = b"NGSP".to_vec();
        d.extend(version.to_le_bytes());
        d.extend((s.len() as u32).to_le_bytes());
        d.extend([0, 12, 0, 0]);
        // (its y points up)
        s.iter().for_each(|s| [s.0[0], -s.0[1], -s.0[2]].iter().for_each(|v| d.extend(&((v * 4096.0).round() as i32).to_le_bytes()[..3])));
        s.iter().for_each(|s| d.push(byte(s.3[3])));
        s.iter().for_each(|s| (0..3).for_each(|k| d.push((((s.3[k] - 0.5) / 0.282_094_8 * 0.15 + 0.5) * 255.0).round() as u8)));
        s.iter().for_each(|s| s.1.iter().for_each(|v| d.push(((v.ln() + 10.0) * 16.0).round() as u8)));
        for (_, _, [w, x, y, z], _) in s {
            let t = [x, -y, -z];
            if version == 2 {
                t.iter().for_each(|v| d.push(((v + 1.0) * 127.5).round() as u8));
            } else {
                assert!(w > 0.5);
                let part = |v: f32| ((v.abs() / std::f32::consts::FRAC_1_SQRT_2 * 511.0).round() as u32).min(511) | if v < 0.0 { 512 } else { 0 };
                d.extend((3 << 30 | part(t[0]) << 20 | part(t[1]) << 10 | part(t[2])).to_le_bytes());
            }
        }
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(&d).unwrap();
        z.finish().unwrap()
    }

    fn packed_file() -> Vec<u8> {
        let s = scene();
        let chunks = s.len().div_ceil(256);
        let mut d = format!("ply\nformat binary_little_endian 1.0\nelement chunk {chunks}\n").into_bytes();
        for e in ["min_", "max_", "min_scale_", "max_scale_"] {
            "xyz".chars().for_each(|x| d.extend(format!("property float {e}{x}\n").bytes()));
        }
        d.extend(format!("element vertex {}\n", s.len()).bytes());
        ["position", "rotation", "scale", "color"].iter().for_each(|n| d.extend(format!("property uint packed_{n}\n").bytes()));
        d.extend(b"end_header\n");
        for _ in 0..chunks {
            [[-2.0f32; 3], [2.0; 3], [-4.0; 3], [-2.0; 3]].iter().flatten().for_each(|v| d.extend(v.to_le_bytes()));
        }
        let three = |v: V, low: f32, wide: f32| {
            let [a, b, c] = v.map(|v| (v - low) / wide);
            ((a * 2047.0).round() as u32) << 21 | ((b * 1023.0).round() as u32) << 11 | (c * 2047.0).round() as u32
        };
        for (p, size, [_, x, y, z], c) in s {
            let turn = [x, y, z].iter().fold(0, |a, v| a << 10 | ((v / std::f32::consts::SQRT_2 + 0.5) * 1023.0).round() as u32);
            [three(p, -2.0, 4.0), turn, three(size.map(f32::ln), -4.0, 2.0), u32::from_be_bytes(c.map(byte))].iter().for_each(|v| d.extend(v.to_le_bytes()));
        }
        d
    }

    #[test]
    fn the_same_scene_in_all_formats() {
        let files = [("ply", ply_file()), ("splat", splat_file()), ("spz", spz_file(2)), ("spz", spz_file(3)), ("ply", packed_file())];
        let mut first = None;
        for (i, (ext, data)) in files.iter().enumerate() {
            assert!(crate::is_mesh(ext, &data[..data.len().min(crate::HEAD_LEN)]), "{i}");
            let m = Mesh::from_bytes(ext, data).unwrap();
            assert_eq!((m.kind(), m.count, m.up), (crate::Kind::Splats, 3000, Up::Y), "{i}");
            let Body::Splats(s) = &m.body else { panic!() };
            // (the order differs with the last bit of a number)
            let mut all: Vec<Splat> = s.all.clone();
            all.sort_by(|a, b| a.at[1].total_cmp(&b.at[1]));
            // y pointed down in the file: the red ones are at the bottom there and on top here
            assert!(all[0].at[1] < -1.45 && all[0].colour >> 8 & 255 > 200, "{i}: {:?} {:x}", all[0].at, all[0].colour);
            let first = first.get_or_insert_with(|| all.clone());
            for a in first.iter().step_by(97) {
                // (the packed ones round their places, and with that their order)
                let far = |b: &Splat| (0..3).map(|k| (a.at[k] - b.at[k]).abs()).fold(0.0, f32::max);
                let b = all.iter().min_by(|x, y| far(x).total_cmp(&far(y))).unwrap();
                assert!((0..3).all(|k| (a.at[k] - b.at[k]).abs() < 0.003), "{i}: {:?} {:?}", a.at, b.at);
                assert!((0..6).all(|k| (a.spread[k] - b.spread[k]).abs() < 0.0006), "{i}: {:?} {:?}", a.spread, b.spread);
                assert!((0..4).all(|k| (a.colour >> (k * 8) & 255).abs_diff(b.colour >> (k * 8) & 255) < 5), "{i}: {:x} {:x}", a.colour, b.colour);
            }
            let cam = Camera::framed(&m, 120, 90);
            let p = render(&m, &cam, 120, 90, Quality::Fine);
            assert!(p.data == render(&m, &cam, 120, 90, Quality::Fine).data);
            let middle = &p.data[(45 * 120 + 60) * 4..][..4];
            assert!(middle[2] > 200 && middle[0] < 80 && middle[3] > 240, "{i}: {middle:?}");
            assert!(p.data[..4] == [0; 4]);
        }
        let cut = &files[0].1[..files[0].1.len() / 2];
        assert!((1400..1500).contains(&Mesh::from_bytes("ply", cut).unwrap().count));
        assert!(Mesh::from_bytes("spz", &files[2].1[..200]).is_err());
    }

    #[test]
    fn one_splat_is_drawn_as_the_formula_says() {
        let cam = Camera { yaw: 0.0, pitch: 0.0, ..Camera::new(Up::Y) };
        let s = Splat::new([0.0; 3], [0.3, 0.1, 0.1], [1.0, 0.0, 0.0, 0.0], [200, 100, 50, 255]);
        let m = Mesh::of(Body::Splats(Splats { all: vec![s] }), [-1.0; 3], [1.0; 3], Up::Y, 1).unwrap();
        let p = render(&m, &cam, 201, 201, Quality::Fine);
        let view = View::new(&m, &cam, 201, 201);
        let one = view.scale / view.away;
        for (x, y) in [(100, 100), (112, 100), (130, 104), (100, 108), (80, 97)] {
            let (dx, dy) = ((x as f32 - 100.0) / one / 0.3, (y as f32 - 100.0) / one / 0.1);
            let full = (-(dx * dx + dy * dy) / 2.0).exp() * 255.0;
            let got = &p.data[(y * 201 + x) * 4..][..4];
            assert!((got[3] as f32 - full).abs() < 9.0, "{x} {y}: {got:?} {full}");
            assert!(got[3] < 9 || (got[2].abs_diff(200) < 4 && got[1].abs_diff(100) < 4 && got[0].abs_diff(50) < 4), "{got:?}");
        }
    }
}
