//! OpenVDB: clouds, smoke and fire from simulations, and surfaces kept as how far everything is from them. A tree whose leaves have
//! 8 x 8 x 8 values, each packed for itself. The first become a [`Fog`], the others triangles.

use std::sync::atomic::AtomicU32;

use rayon::prelude::*;

use crate::alembic::half;
use crate::fog::{Fog, Lattice};
use crate::near::Near;
use crate::parse::joined;
use crate::reader::Reader;
use crate::round::{Corners, pack};
use crate::space::V;
use crate::{Body, Error, Mesh, Tri, Up, going, lz4};

/// The side of a leaf, and how many values it has.
const SIDE: i32 = 8;
pub const LEAF: usize = 512;
/// More leaves than this are no preview: four thousand million values.
const LEAVES: usize = 8_000_000;
const TILES: usize = 4_000_000;

pub type Cell = [i32; 3];

pub fn is_vdb_head(head: &[u8]) -> bool {
    head.starts_with(b" BDV\0\0\0\0")
}

#[derive(Clone, Copy, PartialEq)]
enum Number {
    Half,
    Float,
    Double,
    Int,
    Long,
}

/// What each place has: how many numbers, what they are, and how they stand in the lists.
#[derive(Clone, Copy)]
struct Kind {
    number: Number,
    parts: usize,
    listed: Number,
}

impl Number {
    fn size(self) -> usize {
        match self {
            Number::Half => 2,
            Number::Float | Number::Int => 4,
            Number::Double | Number::Long => 8,
        }
    }

    #[inline(always)]
    fn read(self, b: &[u8]) -> f32 {
        match self {
            Number::Half => half(u16::from_le_bytes([b[0], b[1]])),
            Number::Float => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Number::Int => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Number::Double => f64::from_le_bytes(b.try_into().unwrap_or_default()) as f32,
            Number::Long => i64::from_le_bytes(b.try_into().unwrap_or_default()) as f32,
        }
    }
}

impl Kind {
    /// By the name of the tree: `Tree_float_5_4_3_HalfFloat`.
    fn of(tree: &str) -> Option<Kind> {
        let (tree, small) = tree.strip_suffix("_HalfFloat").map_or((tree, false), |t| (t, true));
        let (number, parts) = match tree.strip_prefix("Tree_")?.strip_suffix("_5_4_3")? {
            "float" => (Number::Float, 1),
            "double" => (Number::Double, 1),
            "int32" => (Number::Int, 1),
            "int64" => (Number::Long, 1),
            "vec3s" => (Number::Float, 3),
            "vec3d" => (Number::Double, 3),
            _ => return None,
        };
        Some(Kind { number, parts, listed: if small && matches!(number, Number::Float | Number::Double) { Number::Half } else { number } })
    }

    /// The numbers in `b`; of several for one place, how long the arrow is that they make.
    fn list(self, number: Number, b: &[u8], out: &mut [f32]) {
        let size = number.size();
        if self.parts == 1 {
            // (each on its own: the usual one is then a plain copy)
            match number {
                Number::Float => out.iter_mut().zip(b.chunks_exact(4)).for_each(|(o, b)| *o = Number::Float.read(b)),
                Number::Half => out.iter_mut().zip(b.chunks_exact(2)).for_each(|(o, b)| *o = Number::Half.read(b)),
                n => out.iter_mut().zip(b.chunks_exact(size)).for_each(|(o, b)| *o = n.read(b)),
            }
        } else {
            out.iter_mut().zip(b.chunks_exact(size * self.parts)).for_each(|(o, b)| *o = b.chunks_exact(size).map(|b| number.read(b).powi(2)).sum::<f32>().sqrt());
        }
    }

    fn one(self, b: &[u8]) -> f32 {
        let mut v = [0.0];
        self.list(self.number, b, &mut v);
        v[0]
    }
}

const ZIP: u32 = 1;
const USED: u32 = 2;
const BLOSC: u32 = 4;

/// Where the values of a node are in the file, and what those are that are not in use.
#[derive(Clone, Copy, Default)]
struct Packed {
    form: u8,
    others: usize,
    count: usize,
    at: usize,
    len: usize,
    packed: bool,
}

impl Packed {
    /// Goes over the values of a node with `n` places. `used`: how many of them are in use.
    fn new(r: &mut Reader, n: usize, used: usize, kind: Kind, packing: u32) -> Option<Packed> {
        let form = r.take(1)?[0];
        if form > 6 {
            return None;
        }
        let others = r.at;
        let size = kind.number.size() * kind.parts;
        r.take(match form {
            2 | 4 => size,
            5 => 2 * size,
            _ => 0,
        })?;
        if (3..=5).contains(&form) {
            r.take(n / 8)?;
        }
        let count = if packing & USED != 0 && form != 6 { used } else { n };
        let full = count * kind.listed.size() * kind.parts;
        let mut packed = false;
        let mut len = full;
        // (of small numbers an empty list is not there at all, of others at least its length)
        let there = count > 0 || kind.listed == kind.number;
        if there && packing & (ZIP | BLOSC) != 0 {
            // (less than nothing: it did not get smaller, and is there as it was)
            let said = r.long()? as i64;
            packed = said > 0;
            len = usize::try_from(said.unsigned_abs()).ok()?;
            if !packed && len != full {
                return None;
            }
        }
        let at = r.at;
        r.take(len)?;
        Some(Packed { form, others, count, at, len, packed })
    }
}

/// What a thread needs to unpack with.
#[derive(Default)]
struct Unpacker {
    bytes: Vec<u8>,
    mixed: Vec<u8>,
    list: Vec<f32>,
}

impl Unpacker {
    fn values(&mut self, g: &Grid, d: &[u8], p: &Packed, mask: &[u64], out: &mut [f32]) -> Option<()> {
        let mut body = d.get(p.at..p.at + p.len)?;
        let full = p.count * g.kind.listed.size() * g.kind.parts;
        if p.packed {
            self.bytes.clear();
            if g.packing & BLOSC != 0 {
                blosc(body, full, &mut self.bytes, &mut self.mixed)?;
            } else {
                std::io::Read::read_to_end(&mut std::io::Read::take(flate2::read::ZlibDecoder::new(body), full as u64), &mut self.bytes).ok()?;
            }
            if self.bytes.len() != full {
                return None;
            }
            body = &self.bytes;
        }
        if p.count == out.len() {
            g.kind.list(g.kind.listed, body, out);
            return Some(());
        }
        self.list.resize(p.count, 0.0);
        g.kind.list(g.kind.listed, body, &mut self.list);
        // those in use one after the other, and between them one of two others
        let size = g.kind.number.size() * g.kind.parts;
        let other = |i: usize| g.kind.one(&d[p.others + i * size..][..size]);
        let (a, b, bits) = match p.form {
            0 => (g.back, g.back, None),
            1 => (-g.back, -g.back, None),
            2 => (other(0), other(0), None),
            3 => (-g.back, g.back, Some(0)),
            4 => (other(0), g.back, Some(1)),
            _ => (other(0), other(1), Some(2)),
        };
        let bits = bits.map(|n| &d[p.others + n * size..][..out.len() / 8]);
        let mut next = self.list.iter();
        for (i, o) in out.iter_mut().enumerate() {
            *o = if mask[i / 64] >> (i % 64) & 1 == 1 { *next.next()? } else if bits.is_some_and(|w| w[i / 8] >> (i % 8) & 1 == 1) { b } else { a };
        }
        Some(())
    }
}

/// Blosc: blocks of LZ4, mostly with the first bytes of all numbers together, then all second ones...
fn blosc(b: &[u8], size: usize, out: &mut Vec<u8>, mixed: &mut Vec<u8>) -> Option<()> {
    let whole = |at: usize| b.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let (flags, wide) = (*b.get(2)?, *b.get(3)? as usize);
    let (full, block) = (whole(4)?, whole(8)?);
    // (a very short list was made longer with nothing before it was packed)
    if full < size || full > size.max(128) || block == 0 || wide == 0 {
        return None;
    }
    let (wanted, size) = (size, full);
    if flags & 2 != 0 {
        out.extend_from_slice(b.get(16..16 + wanted)?);
        return Some(());
    }
    // (only the packer that OpenVDB uses, and not the one that mixes single bits)
    if flags >> 5 != 1 || flags & 4 != 0 {
        return None;
    }
    for i in 0..size.div_ceil(block) {
        let long = block.min(size - i * block);
        // (cut into one part for each byte of a number, unless it is said that they are not, or this is a short rest)
        let parts = if flags & 16 == 0 && wide <= 16 && block / wide >= 128 && long == block { wide } else { 1 };
        let mut at = whole(16 + i * 4)?;
        mixed.clear();
        for _ in 0..parts {
            let n = whole(at)?;
            let part = b.get(at + 4..(at + 4).checked_add(n)?)?;
            at += 4 + n;
            if n == long / parts {
                mixed.extend_from_slice(part);
            } else {
                lz4::unpack(part, long / parts, mixed)?;
            }
        }
        if mixed.len() != long {
            return None;
        }
        if flags & 1 != 0 && wide > 1 {
            let (n, from) = (long / wide, out.len());
            out.resize(from + long, 0);
            let to = &mut out[from..];
            if wide == 4 {
                // (nearly always these are numbers of four bytes)
                let (a, rest) = mixed.split_at(n);
                let (b, rest) = rest.split_at(n);
                let (c, rest) = rest.split_at(n);
                to.chunks_exact_mut(4).zip(a).zip(b).zip(c).zip(rest).for_each(|((((to, a), b), c), d)| to.copy_from_slice(&[*a, *b, *c, *d]));
            } else {
                (0..n).for_each(|i| (0..wide).for_each(|k| to[i * wide + k] = mixed[k * n + i]));
            }
            to[n * wide..].copy_from_slice(&mixed[n * wide..]);
        } else {
            out.extend_from_slice(mixed);
        }
    }
    out.truncate(wanted);
    Some(())
}

/// From the number of a place to where it is: along x, y and z, and where the first one is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Map {
    pub axes: [[f64; 3]; 3],
    pub start: [f64; 3],
}

impl Map {
    fn read(r: &mut Reader, deep: bool) -> Option<Map> {
        let three = |r: &mut Reader| Some([r.double()?, r.double()?, r.double()?]);
        let plain = |s: [f64; 3], start| Map { axes: [[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]], start };
        let name = r.text()?;
        let map = match name {
            b"UniformScaleMap" | b"ScaleMap" => {
                let size = three(r)?;
                // (the same again in other words)
                r.take(4 * 24)?;
                plain(size, [0.0; 3])
            }
            b"UniformScaleTranslateMap" | b"ScaleTranslateMap" => {
                let (start, size) = (three(r)?, three(r)?);
                r.take(4 * 24)?;
                plain(size, start)
            }
            b"TranslationMap" => plain([1.0; 3], three(r)?),
            b"AffineMap" | b"UnitaryMap" => {
                let mut m = [[0.0; 4]; 4];
                for v in m.iter_mut().flatten() {
                    *v = r.double()?;
                }
                Map { axes: [0, 1, 2].map(|i| [m[i][0], m[i][1], m[i][2]]), start: [m[3][0], m[3][1], m[3][2]] }
            }
            // one that widens like the view of a camera: shown as a straight box
            b"NonlinearFrustumMap" if !deep => {
                let (low, high) = (three(r)?, three(r)?);
                let (_, depth) = (r.double()?, r.double()?);
                let own = Map::read(r, true)?;
                let wide = high[0] - low[0];
                let by = [1.0 / wide, 1.0 / wide, depth / (high[2] - low[2])];
                let axes: [[f64; 3]; 3] = std::array::from_fn(|i| own.axes[i].map(|v| v * by[i]));
                let mid = [(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0, low[2]];
                Map { axes, start: std::array::from_fn(|k| own.start[k] - (0..3).map(|i| mid[i] * axes[i][k]).sum::<f64>()) }
            }
            _ => return None,
        };
        map.axes.iter().flatten().chain(&map.start).all(|v| v.abs() < 1e15).then_some(map)
    }

    /// What turns the way across a surface along with the surface: for each axis the way that is across the two others.
    fn across(&self) -> [V; 3] {
        let a = self.axes;
        let cross = |p: [f64; 3], q: [f64; 3]| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
        let rows = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
        let most = rows.iter().flatten().fold(1e-300, |a: f64, v| a.max(v.abs()));
        rows.map(|r| r.map(|v| (v / most) as f32))
    }

    pub fn put(&self, p: [f64; 3]) -> V {
        std::array::from_fn(|k| (self.start[k] + (0..3).map(|i| p[i] * self.axes[i][k]).sum::<f64>()) as f32)
    }
}

pub struct Leaf {
    /// Its first place.
    pub at: Cell,
    pub mask: [u64; 8],
    values: Packed,
}

/// A box of places that all have the same value.
pub struct Tile {
    pub at: Cell,
    pub side: i32,
    pub value: f32,
}

pub struct Grid {
    pub name: String,
    kind: Kind,
    packing: u32,
    /// What there is where nothing is.
    back: f32,
    surface: bool,
    cloud: bool,
    pub map: Map,
    pub leaves: Vec<Leaf>,
    pub tiles: Vec<Tile>,
}

/// What a grid says of itself, before its tree is read.
struct Entry {
    name: String,
    kind: Kind,
    at: usize,
    values: usize,
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Notes: name, kind and bytes of each.
fn notes(r: &mut Reader, mut each: impl FnMut(&[u8], &[u8])) -> Option<()> {
    for _ in 0..r.whole()? {
        let (name, _, value) = (r.text()?, r.text()?, r.text()?);
        each(name, value);
    }
    Some(())
}

fn words<const N: usize>(b: &[u8]) -> [u64; N] {
    let mut out = [0; N];
    out.iter_mut().zip(b.chunks_exact(8)).for_each(|(o, b)| *o = u64::from_le_bytes(b.try_into().unwrap_or_default()));
    out
}

fn ones(mask: &[u64]) -> usize {
    mask.iter().map(|w| w.count_ones() as usize).sum()
}

/// The places of a node that a mask has.
fn each_bit(mask: &[u64], mut each: impl FnMut(usize) -> Option<()>) -> Option<()> {
    for (i, w) in mask.iter().enumerate() {
        let mut left = *w;
        while left != 0 {
            each(i * 64 + left.trailing_zeros() as usize)?;
            left &= left - 1;
        }
    }
    Some(())
}

impl Grid {
    /// The tree, and where the values of its leaves are.
    fn read(d: &[u8], e: &Entry, near: &Near) -> Result<Grid, Error> {
        let mut r = Reader { d, at: e.at };
        let mut class = Vec::new();
        let mut head = |r: &mut Reader| {
            let packing = r.whole()?;
            notes(r, |name, v| {
                if name == b"class" {
                    class = v.to_vec();
                }
            })?;
            let map = Map::read(r, false)?;
            // (how many lists of values there are: always one)
            r.whole()?;
            let back = e.kind.one(r.take(e.kind.number.size() * e.kind.parts)?);
            Some((packing, map, back))
        };
        let (packing, map, back) = head(&mut r).ok_or(Error::Unsupported)?;
        let mut g = Grid { name: e.name.clone(), kind: e.kind, packing, back, surface: false, cloud: false, map, leaves: Vec::new(), tiles: Vec::new() };
        g.surface = class == b"level set" || class == b"unknown" && back > 0.0;
        g.cloud = class == b"fog volume";
        g.root(&mut r, near).ok_or_else(|| going(near.cancel).err().unwrap_or(Error::Unsupported))?;
        if g.leaves.len() > LEAVES || g.tiles.len() > TILES {
            return Err(Error::TooBig);
        }
        let mut r = Reader { d, at: e.values };
        let (kind, packing) = (g.kind, g.packing);
        for (i, leaf) in g.leaves.iter_mut().enumerate() {
            if i % 65_536 == 0 {
                near.go_on()?;
            }
            // (the mask is there a second time)
            let own = r.take(64).and_then(|_| Packed::new(&mut r, LEAF, ones(&leaf.mask), kind, packing));
            leaf.values = own.ok_or(Error::Unsupported)?;
        }
        Ok(g)
    }

    fn root(&mut self, r: &mut Reader, near: &Near) -> Option<()> {
        let (tiles, children) = (r.whole()?, r.whole()?);
        let cell = |r: &mut Reader| Some([r.whole()? as i32, r.whole()? as i32, r.whole()? as i32]);
        for _ in 0..tiles {
            let at = cell(r)?;
            let value = self.kind.one(r.take(self.kind.number.size() * self.kind.parts)?);
            if r.take(1)?[0] != 0 {
                self.tiles.push(Tile { at, side: 4096, value });
            }
        }
        for _ in 0..children {
            let at = cell(r)?;
            self.node::<512>(r, at, 5, 128, near)?;
        }
        Some(())
    }

    /// A node with 32 or 16 parts along each side; `below`: how many places wide these are. `N`: the words of its masks.
    fn node<const N: usize>(&mut self, r: &mut Reader, at: Cell, bits: usize, below: i32, near: &Near) -> Option<()> {
        near.go_on().ok()?;
        let n = N * 64;
        let children: [u64; N] = words(r.take(N * 8)?);
        let used: [u64; N] = words(r.take(N * 8)?);
        let part = |i: usize| -> Option<Cell> {
            let c = [i >> (2 * bits), i >> bits & ((1 << bits) - 1), i & ((1 << bits) - 1)];
            Some([at[0].checked_add(c[0] as i32 * below)?, at[1].checked_add(c[1] as i32 * below)?, at[2].checked_add(c[2] as i32 * below)?])
        };
        let values = Packed::new(r, n, ones(&used), self.kind, self.packing)?;
        if ones(&used) > 0 {
            let mut list = vec![0.0; n];
            Unpacker::default().values(self, r.d, &values, &used, &mut list)?;
            each_bit(&used, |i| {
                self.tiles.push(Tile { at: part(i)?, side: below, value: list[i] });
                Some(())
            })?;
        }
        each_bit(&children, |i| {
            let at = part(i)?;
            if below == SIDE {
                let mask = words(r.take(64)?);
                self.leaves.push(Leaf { at, mask, values: Packed::default() });
                return Some(());
            }
            self.node::<64>(r, at, 4, SIDE, near)
        })?;
        (self.leaves.len() <= LEAVES + 4096 && self.tiles.len() <= TILES + 32_768).then_some(())
    }

    fn active(&self) -> u64 {
        self.leaves.iter().map(|l| ones(&l.mask) as u64).sum::<u64>() + self.tiles.iter().map(|t| (t.side as u64).pow(3)).sum::<u64>()
    }

    /// The box of all places in use, from the first to behind the last.
    fn extent(&self) -> Option<[Cell; 2]> {
        let leaf = |l: &Leaf| {
            let (mut low, mut high) = ([8; 3], [0; 3]);
            let _ = each_bit(&l.mask, |i| {
                for (k, c) in [i >> 6, i >> 3 & 7, i & 7].into_iter().enumerate() {
                    (low[k], high[k]) = (low[k].min(c as i32), high[k].max(c as i32 + 1));
                }
                Some(())
            });
            (high[0] > 0).then(|| [std::array::from_fn(|k| l.at[k] + low[k]), std::array::from_fn(|k| l.at[k].saturating_add(high[k]))])
        };
        let both = |a: [Cell; 2], b: [Cell; 2]| [std::array::from_fn(|k| a[0][k].min(b[0][k])), std::array::from_fn(|k| a[1][k].max(b[1][k]))];
        let tiles = self.tiles.par_iter().with_min_len(1 << 12).map(|t| [t.at, t.at.map(|v| v.saturating_add(t.side))]);
        self.leaves.par_iter().with_min_len(1 << 12).filter_map(leaf).chain(tiles).reduce_with(both)
    }

    /// Every leaf with its values, by several threads. `T`: what a thread keeps for itself.
    pub fn each_leaf(&self, d: &[u8], leaves: &[&Leaf], mut each: impl FnMut(&Leaf, &[f32; LEAF])) {
        let mut own = Unpacker::default();
        let mut values = [0.0; LEAF];
        for leaf in leaves {
            // (one that is broken is left out)
            if own.values(self, d, &leaf.values, &leaf.mask, &mut values).is_some() {
                each(leaf, &values);
            }
        }
    }
}

/// The names that programs give their smoke and their fire.
const SMOKE: [&str; 6] = ["density", "smoke", "soot", "cloud", "fog", "dens"];
const FIRE: [&str; 7] = ["flame", "flames", "fire", "burn", "heat", "temperature", "temp"];

pub fn read(d: &[u8], near: &Near, max: u64) -> Result<Mesh, Error> {
    let (entries, up) = entries(d).ok_or(Error::Unsupported)?;
    let named = |names: &[&str]| names.iter().find_map(|n| entries.iter().position(|e| e.name.eq_ignore_ascii_case(n) && e.kind.parts == 1));
    // (that a name says it does not make it one: some give the distance to a surface this name)
    let open = |i: usize| Grid::read(d, &entries[i], near).map(Some);
    let mut smoke = named(&SMOKE).map_or(Ok(None), open)?.filter(|g| is_fog(g));
    let fire = named(&FIRE).map_or(Ok(None), open)?.filter(|g| is_fog(g));
    if smoke.is_none() && fire.is_none() {
        let mut surfaces = Vec::new();
        let mut best: Option<Grid> = None;
        for e in entries.iter().take(256) {
            // (one that cannot be read does not hide the others)
            let g = match Grid::read(d, e, near) {
                Ok(g) => g,
                Err(Error::Unsupported) => continue,
                Err(e) => return Err(e),
            };
            if g.leaves.is_empty() && g.tiles.is_empty() {
                continue;
            }
            let rank = |g: &Grid| (g.kind.parts == 1, g.cloud, g.active());
            if g.surface && g.kind.parts == 1 {
                surfaces.push(g);
            } else if best.as_ref().is_none_or(|b| rank(b) < rank(&g)) {
                best = Some(g);
            }
        }
        if !surfaces.is_empty() {
            let (mut tris, mut round) = (Vec::new(), Vec::new());
            for g in &surfaces {
                let (mut t, mut r) = surface(d, g, max / 36, near)?;
                tris.append(&mut t);
                round.append(&mut r);
            }
            near.go_on()?;
            let mesh = Mesh::new(tris, up).ok_or(Error::Empty)?;
            // (the grid says how the surface stands at each place, better than its triangles do)
            let _ = mesh.round.set(round);
            return Ok(mesh);
        }
        smoke = best;
    }
    let main = smoke.as_ref().or(fire.as_ref()).ok_or(Error::Empty)?;
    // (a fire that stands somewhere else than its smoke is left out)
    let fire = fire.as_ref().filter(|f| f.map == main.map);
    let extent = [smoke.as_ref(), fire].into_iter().flatten().filter_map(Grid::extent).reduce(|a, b| [std::array::from_fn(|k| a[0][k].min(b[0][k])), std::array::from_fn(|k| a[1][k].max(b[1][k]))]).ok_or(Error::Empty)?;
    let lattice = Lattice::over(extent);
    near.take(lattice.cells() * 2)?;
    let hot = fire.is_some_and(|f| !f.name.to_ascii_lowercase().starts_with(['f', 'b']));
    let fog = Fog::new(d, smoke.as_ref(), fire, hot, lattice, main.map, up, near)?;
    let corners: Vec<V> = (0..8).map(|i| main.map.put(std::array::from_fn(|k| (if i >> k & 1 == 1 { extent[1][k] - 1 } else { extent[0][k] }) as f64))).collect();
    let min = std::array::from_fn(|k| corners.iter().map(|c| c[k]).fold(f32::INFINITY, f32::min));
    let max = std::array::from_fn(|k| corners.iter().map(|c| c[k]).fold(f32::NEG_INFINITY, f32::max));
    Mesh::of(Body::Fog(Box::new(fog)), min, max, up, usize::try_from(main.active()).unwrap_or(usize::MAX)).ok_or(Error::Empty)
}

fn is_fog(g: &Grid) -> bool {
    !g.surface && !(g.leaves.is_empty() && g.tiles.is_empty())
}

/// The grids that are read here, and which way is up.
fn entries(d: &[u8]) -> Option<(Vec<Entry>, Up)> {
    let mut r = Reader { d, at: 8 };
    // (since 2012: how a node says what is packed)
    if r.whole()? < 222 {
        return None;
    }
    let _ = r.long()?;
    // (whether it says where each grid is: every program writes that)
    if r.take(1)?[0] == 0 {
        return None;
    }
    r.take(36)?;
    let mut up = Up::Y;
    notes(&mut r, |name, v| {
        if name == b"creator" && v.windows(7).any(|w| w.eq_ignore_ascii_case(b"blender")) {
            up = Up::Z;
        }
    })?;
    let mut out = Vec::new();
    for _ in 0..r.whole()? {
        let name = text(r.text()?);
        let kind = Kind::of(&text(r.text()?));
        let shared = !r.text()?.is_empty();
        let (at, values, end) = (r.size()?, r.size()?, r.size()?);
        if let Some(kind) = kind.filter(|_| !shared) {
            // (a number behind the name when two have the same)
            out.push(Entry { name: name.split('\u{1e}').next().unwrap_or_default().to_string(), kind, at, values });
        }
        r.at = end;
        if end > d.len() {
            break;
        }
    }
    Some((out, up))
}

// ---------------------------------------------------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------------------------------------------------

/// The surface where the distance is nothing. In every box of eight neighbours that it goes through there is one point of it, in the
/// middle of where it crosses the edges; around every edge that it crosses, the four boxes there make a face.
fn surface(d: &[u8], g: &Grid, max: u64, near: &Near) -> Result<(Vec<Tri>, Vec<Corners>), Error> {
    /// The values of so many leaves are kept; of more only every second or fourth in each direction.
    const MOST: usize = 300_000;
    let mut shift = 0;
    while g.leaves.len() >> (3 * shift) > MOST && shift < 3 {
        shift += 1;
    }
    let mut order: Vec<&Leaf> = g.leaves.iter().collect();
    order.par_sort_unstable_by_key(|l| l.at);
    loop {
        // (as parts of the farthest that is kept: sixteen bits are far finer than the eye)
        let side = (SIDE >> shift) as usize;
        let each = side * side * side;
        near.take(order.len() * each * 2)?;
        let one = 32_000.0 / g.back.abs().max(1e-30);
        let mut values = vec![0i16; order.len() * each];
        let cancel = near.cancel;
        values.par_chunks_mut(each * 64).zip(order.par_chunks(64)).try_for_each(|(to, leaves)| {
            going(cancel)?;
            to.fill(32_000);
            let mut next = 0;
            g.each_leaf(d, leaves, |leaf, v| {
                while leaves[next].at != leaf.at {
                    next += 1;
                }
                let to = &mut to[next * each..][..each];
                for (i, to) in to.iter_mut().enumerate() {
                    let c = [i / side / side, i / side % side, i % side].map(|c| c << shift);
                    *to = (v[c[0] << 6 | c[1] << 3 | c[2]] * one).clamp(-32_000.0, 32_000.0) as i16;
                }
            });
            Ok::<_, Error>(())
        })?;
        let find = |at: Cell| order.binary_search_by(|l| l.at.cmp(&at)).ok();
        let runs: Vec<Netted> = (0..order.len())
            .into_par_iter()
            .chunks(64)
            .map(|run| {
                let mut out = Netted::default();
                if going(cancel).is_ok() {
                    run.iter().for_each(|i| netted(*i, &order, &values, side, shift, &find, &g.map, &mut out));
                }
                out
            })
            .collect();
        near.go_on()?;
        let all: usize = runs.iter().map(|r| r.0.len()).sum();
        if all as u64 <= max.min(24_000_000) {
            let (tris, round): (Vec<_>, Vec<_>) = runs.into_iter().unzip();
            let (tris, round) = (joined(tris, cancel), joined(round, cancel));
            return Ok((tris, round.into_par_iter().with_min_len(1 << 14).map(|r| r.map(AtomicU32::new)).collect()));
        }
        shift += 1;
        if shift > 3 {
            return Err(Error::TooBig);
        }
    }
}

/// Triangles, and how the surface stands at the corners of each: see `round.rs`.
type Netted = (Vec<Tri>, Vec<[u32; 3]>);

/// The faces of one leaf.
#[allow(clippy::too_many_arguments)]
fn netted(leaf: usize, order: &[&Leaf], values: &[i16], side: usize, shift: usize, find: &impl Fn(Cell) -> Option<usize>, map: &Map, out: &mut Netted) {
    // its own values, and one more on each side
    const WIDE: usize = 10;
    let each = side * side * side;
    let own = &values[leaf * each..][..each];
    let at = order[leaf].at;
    let wide = side + 2;
    let mut v = [0f32; WIDE * WIDE * WIDE];
    let place = |x: usize, y: usize, z: usize| (x * WIDE + y) * WIDE + z;
    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                v[place(x + 1, y + 1, z + 1)] = own[(x * side + y) * side + z] as f32;
            }
        }
    }
    for i in (0..27).filter(|i| *i != 13) {
        let d = [i / 9, i / 3 % 3, i % 3].map(|k| k - 1);
        let other = find(std::array::from_fn(|k| at[k].wrapping_add(d[k] * SIDE)));
        let range = |d: i32| match d {
            -1 => 0..1,
            0 => 1..side + 1,
            _ => side + 1..wide,
        };
        for x in range(d[0]) {
            for y in range(d[1]) {
                for z in range(d[2]) {
                    // (where there is no leaf all is far away, on the side that the next place is on)
                    v[place(x, y, z)] = match other {
                        Some(o) => {
                            let c = |v: usize| (v + side - 1) % side;
                            values[o * each + (c(x) * side + c(y)) * side + c(z)] as f32
                        }
                        None => 32_000f32.copysign(v[place(x.clamp(1, side), y.clamp(1, side), z.clamp(1, side))]),
                    };
                }
            }
        }
    }
    let mut points = [[0f32; 3]; WIDE * WIDE * WIDE];
    let mut stands = [0u32; WIDE * WIDE * WIDE];
    let turned = map.across();
    let step = (1usize << shift) as f64;
    let steps = [WIDE * WIDE, WIDE, 1];
    let mut any = false;
    for x in 0..=side {
        for y in 0..=side {
            for z in 0..=side {
                let i = place(x, y, z);
                let c: [f32; 8] = std::array::from_fn(|k| v[i + (k >> 2) * steps[0] + (k >> 1 & 1) * steps[1] + (k & 1)]);
                let inside = c.iter().fold(0u32, |a, v| a << 1 | (*v < 0.0) as u32);
                if inside == 0 || inside == 255 {
                    continue;
                }
                any = true;
                let (mut sum, mut n) = ([0f32; 3], 0.0);
                for (a, bit) in (0..8).flat_map(|a| [4, 2, 1].map(|bit| (a, bit))).filter(|(a, bit)| a & bit == 0) {
                    let (p, q) = (c[a], c[a | bit]);
                    if (p < 0.0) != (q < 0.0) {
                        let t = p / (p - q);
                        let own = [a >> 2 & 1, a >> 1 & 1, a & 1].map(|v| v as f32);
                        let along = [bit >> 2 & 1, bit >> 1 & 1, bit & 1].map(|v| v as f32);
                        (0..3).for_each(|k| sum[k] += own[k] + along[k] * t);
                        n += 1.0;
                    }
                }
                // where it grows fastest: across the surface
                let grows: [f32; 3] = [4, 2, 1].map(|bit| (0..8).map(|a| if a & bit > 0 { c[a] } else { -c[a] }).sum());
                stands[i] = pack(std::array::from_fn(|k| (0..3).map(|i| grows[i] * turned[i][k]).sum()));
                let c = [x, y, z];
                points[i] = map.put(std::array::from_fn(|k| at[k] as f64 + (c[k] as f64 - 1.0 + (sum[k] / n) as f64) * step));
            }
        }
    }
    if !any {
        return;
    }
    for x in 1..=side {
        for y in 1..=side {
            for z in 1..=side {
                let i = place(x, y, z);
                let inside = v[i] < 0.0;
                for k in 0..3 {
                    if (v[i + steps[k]] < 0.0) == inside {
                        continue;
                    }
                    let (a, b) = (steps[(k + 1) % 3], steps[(k + 2) % 3]);
                    let mut q = [i, i - a, i - a - b, i - b];
                    if !inside {
                        q.reverse();
                    }
                    let (n, q) = (q.map(|i| stands[i]), q.map(|i| points[i]));
                    out.0.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                    out.1.extend([[n[0], n[1], n[2]], [n[0], n[2], n[3]]]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;
    use crate::{Camera, Kind, Quality, render};

    fn file(packed: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(packed).read_to_end(&mut out).unwrap();
        assert!(crate::is_mesh("vdb", &out[..out.len().min(crate::HEAD_LEN)]));
        out
    }

    fn fogs() -> [Vec<u8>; 2] {
        [file(include_bytes!("../tests/files/fog.vdb.gz")), file(include_bytes!("../tests/files/fog-half.vdb.gz"))]
    }

    #[test]
    fn a_ball_that_is_kept_as_distances() {
        let m = Mesh::from_bytes("vdb", &file(include_bytes!("../tests/files/ball.vdb.gz"))).unwrap();
        assert!(m.kind() == Kind::Triangles && m.tris.len() > 300);
        // of radius 1 around (1, 0, 0), and closed
        let far = |p: &V| ((p[0] - 1.0).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt();
        assert!(m.tris.iter().flatten().all(|p| (far(p) - 1.0).abs() < 0.03));
        let mut edges = std::collections::HashMap::new();
        for t in &m.tris {
            for k in 0..3 {
                let of = |p: V| p.map(|v| (v * 1e4).round() as i64);
                let (a, b) = (of(t[k]), of(t[(k + 1) % 3]));
                *edges.entry((a, b)).or_insert(0) += 1;
                *edges.entry((b, a)).or_insert(0) -= 1;
            }
        }
        assert!(edges.values().all(|n| *n == 0), "every edge is met from both sides");
        // the grid says how it stands
        for (t, r) in m.tris.iter().zip(m.round.get().unwrap()) {
            for (p, n) in t.iter().zip(crate::round::unpack(r)) {
                let n = n.unwrap();
                assert!((n[0] * (p[0] - 1.0) + n[1] * p[1] + n[2] * p[2]) / far(p) > 0.98, "{p:?} {n:?}");
            }
        }
    }

    #[test]
    fn smoke_is_read_and_seen() {
        for data in fogs() {
            let m = Mesh::from_bytes("vdb", &data).unwrap();
            assert_eq!((m.kind(), m.count, m.up), (Kind::Fog, 640, Up::Y));
            assert_eq!((m.min, m.max), ([1.0, 1.0, 0.5], [5.5, 4.5, 4.0]));
            let entries = entries(&data).unwrap().0;
            let go = std::sync::atomic::AtomicBool::new(false);
            let near = Near::new(None, &go, 1 << 30);
            let g = Grid::read(&data, &entries[0], &near).unwrap();
            let mut met = 0;
            g.each_leaf(&data, &g.leaves.iter().collect::<Vec<_>>(), |leaf, v| {
                for (i, v) in v.iter().enumerate() {
                    let p = [leaf.at[0] + (i >> 6) as i32, leaf.at[1] + (i >> 3 & 7) as i32, leaf.at[2] + (i & 7) as i32];
                    if leaf.mask[i / 64] >> (i % 64) & 1 == 1 {
                        let n = ((p[0] - 2) * 64 + (p[1] - 2) * 8 + p[2] - 1) as f32;
                        assert!((n % 40.0 / 40.0 + 0.25 - v).abs() < 0.001, "{p:?} {v}");
                        met += 1;
                    }
                }
            });
            assert_eq!(met, 640);
            let cam = Camera::framed(&m, 100, 80);
            for quality in [Quality::Fine, Quality::Fast] {
                let p = render(&m, &cam, 100, 80, quality);
                assert!(p.data[(40 * 100 + 50) * 4 + 3] > 230 && p.data[3] == 0);
            }
        }
    }

    #[test]
    fn a_very_long_grid_gets_larger_cells() {
        let on = Lattice::over([[-5, 0, 0], [4000, 3000, 2000]]);
        assert!(on.cells() <= 48_000_000 && on.cells() > 1_000_000);
        // (from one end of all numbers to the other)
        assert!(Lattice::over([[i32::MIN; 3], [i32::MAX; 3]]).cells() <= 48_000_000);
    }

    #[test]
    fn a_cloud_as_flat_as_nothing_is_drawn_in_a_moment() {
        let mut flat = fogs()[0].to_vec();
        // (how wide a place is: the first of three)
        let at = flat.windows(8).position(|w| w == 0.5f64.to_le_bytes()).unwrap();
        flat[at..at + 8].copy_from_slice(&1e-30f64.to_le_bytes());
        if let Ok(m) = Mesh::from_bytes("vdb", &flat) {
            let mut c = crate::Camera::framed(&m, 60, 40);
            for away in [1.0, 1e-4] {
                c.zoom *= away;
                assert_eq!(crate::render(&m, &c, 60, 40, crate::Quality::Fine).data.len(), 60 * 40 * 4);
            }
        }
    }

    #[test]
    fn broken_files_are_no_crash() {
        let ball = file(include_bytes!("../tests/files/ball.vdb.gz"));
        for data in [&fogs()[0], &fogs()[1], &ball] {
            let head = data.len().min(2500);
            for i in (0..head).chain((head..data.len()).step_by(211)) {
                let mut other = data.to_vec();
                other[i] ^= 0x55;
                let _ = Mesh::from_bytes("vdb", &other);
                if i % 13 == 0 {
                    let _ = Mesh::from_bytes("vdb", &data[..i]);
                }
            }
        }
    }
}
