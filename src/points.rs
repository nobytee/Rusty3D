//! Clouds of points: laser scans, photogrammetry, the sensors of cars and robots. LAS, PCD, plain lists (XYZ, PTS), and a PLY without
//! faces (`ply.rs` reads that one's head and gives its rows here).

use std::borrow::Cow;
use std::path::Path;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::near::Near;
use crate::paint::rgb;
use crate::parse::{listed, lines};
use crate::space::V;
use crate::{Body, Error, Mesh, PLAIN, Up, going, ply, read_at, splats};

/// The most that are kept: of a larger cloud every second, third or tenth. (A screen has far fewer pixels.)
const MOST: usize = 6_000_000;

/// A place and its colour, `0xRRGGBB`.
pub type Dot = (V, u32);

pub struct Points {
    pub dots: Vec<Dot>,
    /// How far a point is from the next one, about.
    pub apart: f32,
}

/// Where the rows of a file are: in memory already, or still on the disk. Scans are the largest files there are, and of those only a part
/// is kept: each thread reads its pieces into the same few megabytes again and again.
#[derive(Clone, Copy)]
pub enum Bytes<'a> {
    Memory(&'a [u8]),
    Disk(&'a Path, u64),
}

impl<'a> Bytes<'a> {
    fn len(self) -> u64 {
        match self {
            Bytes::Memory(d) => d.len() as u64,
            Bytes::Disk(_, len) => len,
        }
    }

    /// Up to `n` bytes from a place.
    pub fn some(self, at: u64, n: usize) -> Result<Cow<'a, [u8]>, Error> {
        let end = at.saturating_add(n as u64).min(self.len());
        let at = at.min(end);
        match self {
            Bytes::Memory(d) => Ok(Cow::Borrowed(&d[at as usize..end as usize])),
            Bytes::Disk(path, _) => {
                let mut out = vec![0; (end - at) as usize];
                read_at(&std::fs::File::open(path)?, at, &mut out)?;
                Ok(Cow::Owned(out))
            }
        }
    }
}

/// The part of a file with rows of `row` bytes each.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    source: Bytes<'a>,
    start: u64,
    row: usize,
    pub count: usize,
}

/// What a thread has of the file just now.
#[derive(Default)]
struct Piece {
    rows: std::ops::Range<usize>,
    buffer: Vec<u8>,
    file: Option<std::fs::File>,
    /// Something went wrong: the rest of its rows is nothing.
    bad: bool,
}

impl<'a> Rows<'a> {
    /// (A file that was not copied to its end shows what it has.)
    pub fn new(source: Bytes<'a>, start: u64, row: usize, count: u64) -> Result<Self, Error> {
        let count = count.min(source.len().saturating_sub(start) / row.max(1) as u64);
        let count = usize::try_from(count).map_err(|_| Error::TooBig)?;
        if count == 0 || row == 0 { Err(Error::Empty) } else { Ok(Rows { source, start, row, count }) }
    }

    /// Some thousand rows from all over the file, to see what is in them.
    pub fn sample(&self) -> Result<Vec<u8>, Error> {
        const PLACES: usize = 64;
        let each = (256 * self.row).min(1 << 16) / self.row;
        let mut out = Vec::new();
        for i in 0..PLACES.min(self.count) {
            let at = (self.count.saturating_sub(each)) as u64 * i as u64 / PLACES as u64;
            out.extend_from_slice(&self.source.some(self.start + at * self.row as u64, each * self.row)?);
        }
        Ok(out)
    }

    /// Every `step`th row: `read` gets its number and its bytes.
    pub fn every<T: Send + Sync + Clone>(&self, step: usize, empty: T, near: &Near, read: impl Fn(usize, &[u8]) -> T + Sync) -> Result<Vec<T>, Error> {
        let n = self.count.div_ceil(step);
        near.take(n.saturating_mul(size_of::<T>()))?;
        let (row, cancel) = (self.row, near.cancel);
        // Pieces that stay in the processor's own memory while they are gone through; and each thread gets several beside each other, as
        // it opens the file for itself: Windows lets only one at a time read through the same opened one.
        let each = ((1 << 18) / row / step).max(1);
        let wrong = OnceLock::new();
        let load = |piece: &mut Piece, i: usize| -> Result<(), Error> {
            going(cancel)?;
            piece.rows = i..((i / each + 1) * each).min(n);
            if let Bytes::Disk(path, _) = self.source {
                let long = (piece.rows.len() * step).min(self.count - i * step) * row;
                piece.buffer.resize(long, 0);
                if piece.file.is_none() {
                    piece.file = Some(std::fs::File::open(path)?);
                }
                if let Some(file) = &piece.file {
                    read_at(file, self.start + i as u64 * step as u64 * row as u64, &mut piece.buffer)?;
                }
            }
            Ok(())
        };
        // (made by all threads: to fill the list with nothing first would take one of them as long as all the reading)
        let out = (0..n).into_par_iter().with_min_len(each * 8).map_init(Piece::default, |piece, i| {
            if !piece.rows.contains(&i)
                && let Err(e) = if wrong.get().is_some() { Err(Error::Cancelled) } else { load(piece, i) }
            {
                let _ = wrong.set(e);
                (piece.rows, piece.bad) = (i..usize::MAX, true);
            }
            if piece.bad {
                return empty.clone();
            }
            let bytes = match self.source {
                Bytes::Memory(d) => &d[self.start as usize + i * step * row..],
                Bytes::Disk(..) => &piece.buffer[(i - piece.rows.start) * step * row..],
            };
            read(i * step, &bytes[..row])
        });
        let out = out.collect();
        if let Some(e) = wrong.into_inner() {
            return Err(e);
        }
        Ok(out)
    }

    /// The points, and how many the file has. A place is kept as the difference from the first one: maps count in metres from the
    /// equator, and an f32 has no centimetres there.
    pub fn points(&self, near: &Near, read: impl Fn(&[u8]) -> ([f64; 3], u32) + Sync) -> Result<(Vec<Dot>, usize), Error> {
        let first = self.source.some(self.start, self.row * 1000)?;
        let from = first.chunks_exact(self.row).map(|r| read(r).0).find(|p| p.iter().all(|v| v.is_finite())).unwrap_or_default();
        let dots = self.every(self.count.div_ceil(MOST), ([0.0; 3], 0), near, |_, r| {
            let (p, c) = read(r);
            ([(p[0] - from[0]) as f32, (p[1] - from[1]) as f32, (p[2] - from[2]) as f32], c)
        })?;
        Ok((dots, self.count))
    }
}

/// A cloud (or splats) that is read from the disk piece by piece; `None`: this file has to be in memory as a whole. `head`: its first bytes.
pub fn from_disk(ext: &str, path: &Path, len: u64, near: &Near) -> Option<Result<Mesh, Error>> {
    let source = Bytes::Disk(path, len);
    let head = || source.some(0, 1 << 20);
    match ext {
        "las" => Some(head().and_then(|h| las(&h, source, near))),
        "ply" => match head() {
            Ok(h) => splats::from_ply(&h, source, near).or_else(|| ply::cloud(&h, source, near)),
            Err(e) => Some(Err(e)),
        },
        "splat" => Some(splats::splat(source, near)),
        "pcd" => match head() {
            Ok(h) if memchr::memmem::find(&h[..h.len().min(4096)], b"\nDATA binary\n").is_some() => Some(pcd(&h, source, near)),
            _ => None,
        },
        _ => None,
    }
}

/// Rows of text: `read` gets the numbers of one.
pub fn text(data: &[u8], near: &Near, read: impl Fn(&[f64]) -> Option<([f64; 3], u32)> + Sync) -> Result<(Vec<Dot>, usize), Error> {
    let one = |line: &[u8]| {
        let mut row = [0.0; 32];
        read(numbers(line, &mut row))
    };
    let from = lines(data).take(1000).find_map(one).ok_or(Error::Empty)?.0;
    // (a guess from the length: a short row has some twenty letters)
    near.take((data.len() / 20).saturating_mul(16))?;
    let mut all: Vec<Dot> = listed(
        data,
        |b| b == b'\n',
        |piece| lines(piece).filter_map(one).map(|(p, c)| (std::array::from_fn(|k| (p[k] - from[k]) as f32), c)).collect(),
        near.cancel,
    );
    near.go_on()?;
    let (count, step) = (all.len(), all.len().div_ceil(MOST).max(1));
    if step > 1 {
        all = all.iter().step_by(step).copied().collect();
    }
    Ok((all, count))
}

/// The numbers at the beginning of a line; whatever is no number ends them.
pub fn numbers<'a>(line: &[u8], into: &'a mut [f64; 32]) -> &'a [f64] {
    let mut n = 0;
    for word in line.split(|b| matches!(b, b' ' | b'\t' | b',' | b';' | b'\r')).filter(|w| !w.is_empty()).take(32) {
        let Some(v) = decimal(word) else { break };
        into[n] = v;
        n += 1;
    }
    &into[..n]
}

/// (the numbers of a map have more digits than an f32 has room for)
fn decimal(word: &[u8]) -> Option<f64> {
    let negative = word.first() == Some(&b'-');
    let (mut v, mut digits, mut behind, mut point) = (0u64, 0, 0, false);
    for b in &word[negative as usize..] {
        match b {
            b'0'..=b'9' if digits < 18 => {
                v = v * 10 + (b - b'0') as u64;
                digits += 1;
                behind += point as usize;
            }
            b'.' if !point => point = true,
            _ => return std::str::from_utf8(word).ok()?.parse().ok(),
        }
    }
    const TEN: [f64; 19] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18];
    let v = v as f64 / TEN[behind];
    (digits > 0).then_some(if negative { -v } else { v })
}

/// The model from its points. `coloured`: they have colours. `up`: which way is up; `None`: the file does not say, and a landscape is flat
/// where a statue stands.
pub fn mesh((mut dots, count): (Vec<Dot>, usize), coloured: bool, up: Option<Up>, near: &Near) -> Result<Mesh, Error> {
    // (sensors write a number that is none for "nothing there")
    if !dots.par_iter().all(|(p, _)| p.iter().all(|v| v.is_finite())) {
        dots.retain(|(p, _)| p.iter().all(|v| v.is_finite()));
    }
    near.go_on()?;
    let (min, max) = crowd(dots.len(), |i| dots[i].0).ok_or(Error::Empty)?;
    let size: V = std::array::from_fn(|k| max[k] - min[k]);
    let up = up.unwrap_or(if size[2] < size[0].min(size[1]) * 0.6 { Up::Z } else { Up::Y });
    if !coloured {
        // without colours, the height: from a cool grey to a light warm one
        let k = if up == Up::Z { 2 } else { 1 };
        let (low, one) = (min[k], 1.0 / size[k].max(1e-20));
        let mix = |a: f32, b: f32, t: f32| (a + (b - a) * t) as u8;
        dots.par_iter_mut().for_each(|(p, c)| {
            let t = ((p[k] - low) * one).clamp(0.0, 1.0);
            *c = rgb([mix(74.0, 240.0, t), mix(116.0, 222.0, t), mix(158.0, 188.0, t)]);
        });
    }
    let apart = apart(&dots, min, max);
    Mesh::of(Body::Points(Points { dots, apart }), min, max, up, count).ok_or(Error::Empty)
}

/// The box that nearly all points are in. Scans have dust far away from everything: it is drawn, but the picture is not made for it.
pub fn crowd(n: usize, at: impl Fn(usize) -> V) -> Option<(V, V)> {
    let step = (n / 60_000).max(1);
    let (mut min, mut max) = ([0.0; 3], [0.0; 3]);
    for k in 0..3 {
        let mut v: Vec<f32> = (0..n).step_by(step).map(|i| at(i)[k]).collect();
        v.sort_unstable_by(f32::total_cmp);
        let (first, last) = (*v.first()?, *v.last()?);
        let (low, high) = (v[v.len() / 100], v[v.len() - 1 - v.len() / 100]);
        let more = (high - low) * 0.15;
        (min[k], max[k]) = (first.max(low - more), last.min(high + more));
    }
    Some((min, max))
}

/// How far the points are from each other: a fine grid is laid over them, and the boxes with a point in them are about as many as the
/// surface has area.
fn apart(at: &[Dot], min: V, max: V) -> f32 {
    let long = (0..3).map(|k| max[k] - min[k]).fold(0.0, f32::max).max(1e-20);
    let step = (at.len() / 400_000).max(1);
    for side in [128usize, 64, 32, 16, 8] {
        let one = side as f32 / long;
        let mut full = vec![false; side * side * side];
        let (mut boxes, mut inside) = (0usize, 0usize);
        for (p, _) in at.iter().step_by(step) {
            let c: [f32; 3] = std::array::from_fn(|k| (p[k] - min[k]) * one);
            if c.iter().all(|v| (0.0..side as f32).contains(v)) {
                inside += 1;
                let here = &mut full[(c[2] as usize * side + c[1] as usize) * side + c[0] as usize];
                boxes += !*here as usize;
                *here = true;
            }
        }
        // (with too few in each the grid says nothing: a coarser one)
        if inside >= boxes * 4 || side == 8 {
            // (a slanted surface goes through more boxes than its area has)
            return 1.2 / one * (boxes.max(1) as f32 / (inside.max(1) * step) as f32).sqrt();
        }
    }
    0.0
}

// ---------------------------------------------------------------------------------------------------------------------
// LAS
// ---------------------------------------------------------------------------------------------------------------------

pub fn is_las_head(head: &[u8]) -> bool {
    // (a text that begins with ~ is another LAS: the log of a borehole)
    head.starts_with(b"LASF")
}

/// `data`: the file, or as much of its beginning as there is.
pub fn las(data: &[u8], source: Bytes, near: &Near) -> Result<Mesh, Error> {
    let bytes = |at: usize, n: usize| data.get(at..at + n).ok_or(Error::Empty);
    let half = |at: usize| Ok::<_, Error>(u16::from_le_bytes(bytes(at, 2)?.try_into().unwrap_or_default()) as usize);
    let whole = |at: usize| Ok::<_, Error>(u32::from_le_bytes(bytes(at, 4)?.try_into().unwrap_or_default()) as usize);
    let float = |at: usize| Ok::<_, Error>(f64::from_le_bytes(bytes(at, 8)?.try_into().unwrap_or_default()));
    let (start, format, row) = (whole(96)?, bytes(104, 1)?[0], half(105)?);
    // (the two highest bits: packed by LASzip)
    if format >= 64 {
        return Err(Error::Unsupported);
    }
    let least = match format {
        0 => 20,
        1 => 28,
        2 => 26,
        3 => 34,
        4 => 57,
        5 => 63,
        6 => 30,
        7 => 36,
        8 => 38,
        9 => 59,
        10 => 67,
        _ => return Err(Error::Unsupported),
    };
    if row < least {
        return Err(Error::Unsupported);
    }
    let scale = [float(131)?, float(139)?, float(147)?];
    let from = [float(155)?, float(163)?, float(171)?];
    let mut count = whole(107)? as u64;
    if data[25] >= 4 && data.len() >= 255 {
        count = count.max(u64::from_le_bytes(bytes(247, 8)?.try_into().unwrap_or_default()));
    }
    let rows = Rows::new(source, start as u64, row, count)?;
    let colour = match format {
        2 => Some(20),
        3 | 5 => Some(28),
        7 | 8 | 10 => Some(30),
        _ => None,
    };
    let at = |r: &[u8]| -> [f64; 3] { std::array::from_fn(|k| i32::from_le_bytes([r[k * 4], r[k * 4 + 1], r[k * 4 + 2], r[k * 4 + 3]]) as f64 * scale[k] + from[k]) };
    let part = |r: &[u8], at: usize| u16::from_le_bytes([r[at], r[at + 1]]);
    let some = rows.sample()?;
    let some = || some.chunks_exact(row);
    if let Some(c) = colour {
        // Sixteen bits for each part, but many programs put eight in there; and some leave them all empty.
        let most = some().flat_map(|r| [0, 2, 4].map(|k| part(r, c + k))).max().unwrap_or(0);
        if most > 0 {
            let down = if most > 255 { 8 } else { 0 };
            let read = |r: &[u8]| (at(r), rgb([0, 2, 4].map(|k| (part(r, c + k) >> down).min(255) as u8)));
            return mesh(rows.points(near, read)?, true, Some(Up::Z), near);
        }
    }
    // how strongly the light came back
    let (low, one) = range(some().map(|r| part(r, 12) as f64).collect());
    let read = |r: &[u8]| (at(r), grey(((part(r, 12) as f64 - low) * one) as f32));
    mesh(rows.points(near, read)?, one < 1e8, Some(Up::Z), near)
}

/// A brightness has no unit: where the darkest of some begin, and what makes the brightest of them a 1.
pub fn range(mut v: Vec<f64>) -> (f64, f64) {
    v.retain(|v| v.is_finite());
    v.sort_unstable_by(f64::total_cmp);
    let edge = v.len() / 50;
    let (low, high) = (v.get(edge).copied().unwrap_or(0.0), v.get(v.len().saturating_sub(1 + edge)).copied().unwrap_or(0.0));
    (low, 1.0 / (high - low).max(1e-9))
}

/// (never black: it would be a hole in the picture)
pub fn grey(v: f32) -> u32 {
    rgb([(40.0 + v.clamp(0.0, 1.0) * 200.0) as u8; 3])
}

// ---------------------------------------------------------------------------------------------------------------------
// PCD
// ---------------------------------------------------------------------------------------------------------------------

pub fn is_pcd_head(head: &[u8]) -> bool {
    lines(head).take(20).any(|l| l.starts_with(b"FIELDS ") || l.starts_with(b"COLUMNS "))
}

#[derive(Clone, Copy)]
struct Field {
    at: usize,
    size: usize,
    kind: u8,
}

impl Field {
    #[inline(always)]
    fn get(self, r: &[u8]) -> f64 {
        let b = &r[self.at..self.at + self.size];
        match (self.kind, b) {
            (b'F', [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]) as f64,
            (b'F', _) => b.try_into().map_or(f64::NAN, f64::from_le_bytes),
            (b'I', [a]) => *a as i8 as f64,
            (b'I', [a, b]) => i16::from_le_bytes([*a, *b]) as f64,
            (b'I', [a, b, c, d]) => i32::from_le_bytes([*a, *b, *c, *d]) as f64,
            _ => b.iter().rev().fold(0u64, |v, b| v << 8 | *b as u64) as f64,
        }
    }
}

pub fn pcd(data: &[u8], source: Bytes, near: &Near) -> Result<Mesh, Error> {
    let (mut names, mut sizes, mut kinds, mut counts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut start, mut count, mut how) = (0, 0usize, &b""[..]);
    let whole = |w: &[u8]| std::str::from_utf8(w).ok().and_then(|w| w.parse::<usize>().ok()).unwrap_or(0);
    for line in lines(data) {
        start += line.len() + 1;
        let mut words = line.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty());
        match words.next() {
            Some(b"FIELDS" | b"COLUMNS") => names = words.collect(),
            Some(b"SIZE") => sizes = words.map(whole).collect(),
            Some(b"TYPE") => kinds = words.map(|w| w[0]).collect(),
            Some(b"COUNT") => counts = words.map(whole).collect(),
            Some(b"POINTS") => count = whole(words.next().unwrap_or_default()),
            Some(b"DATA") => {
                how = words.next().unwrap_or_default();
                break;
            }
            _ => {}
        }
    }
    let data = data.get(start..).ok_or(Error::Empty)?;
    counts.resize(names.len(), 1);
    if sizes.len() != names.len() || kinds.len() != names.len() || sizes.iter().any(|s| !matches!(s, 1 | 2 | 4 | 8)) || counts.iter().any(|c| *c > 1 << 16) {
        return Err(Error::Unsupported);
    }
    // where each is in a row: in bytes, or as the number of the word in a text
    let text = how == b"ascii";
    let mut row = 0;
    let fields: Vec<Field> = (0..names.len())
        .map(|i| {
            let f = Field { at: row, size: sizes[i], kind: kinds[i] };
            row += if text { counts[i] } else { sizes[i] * counts[i] };
            f
        })
        .collect();
    // (one that says it is there no times is not)
    let find = |n: &[u8]| names.iter().position(|m| *m == n).filter(|i| counts[*i] > 0).map(|i| fields[i]);
    let (Some(x), Some(y), Some(z)) = (find(b"x"), find(b"y"), find(b"z")) else { return Err(Error::Empty) };
    // three bytes in one number; written as a fraction it is the same four bytes
    let packed = find(b"rgb").or(find(b"rgba"));
    let bright = find(b"intensity").filter(|_| packed.is_none());
    let of_packed = |v: f64, kind: u8| (if kind == b'F' { (v as f32).to_bits() } else { v as i64 as u32 }) & 0xff_ffff;
    let coloured = packed.is_some() || bright.is_some();
    if text {
        let (low, one) = bright.map_or((0.0, 0.0), |b| {
            let mut row = [0.0; 32];
            range(lines(data).take(20_000).filter_map(|l| numbers(l, &mut row).get(b.at).copied()).collect())
        });
        let read = |n: &[f64]| {
            let p = [*n.get(x.at)?, *n.get(y.at)?, *n.get(z.at)?];
            let c = match (packed, bright) {
                (Some(c), _) => of_packed(*n.get(c.at)?, c.kind),
                (_, Some(b)) => grey(((n.get(b.at)? - low) * one) as f32),
                _ => PLAIN,
            };
            Some((p, c))
        };
        return mesh(self::text(data, near, read)?, coloured, None, near);
    }
    if row == 0 {
        return Err(Error::Empty);
    }
    let unpacked;
    let mut place = (source, start as u64);
    if how == b"binary_compressed" {
        let size = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).ok_or(Error::Empty);
        let (packed, full) = (size(0)?, size(4)?);
        near.take(full.saturating_mul(2))?;
        let columns = lzf(data.get(8..).and_then(|d| d.get(..packed)).ok_or(Error::Empty)?, full, near)?;
        // (first all x, then all y and so on: put back into rows)
        let n = full / row;
        let mut out = vec![0u8; n * row];
        out.par_chunks_mut(row << 13).enumerate().for_each(|(r, rows)| {
            let mut from = 0;
            let mut at = 0;
            for i in 0..names.len() {
                let wide = sizes[i] * counts[i];
                for (j, row) in rows.chunks_exact_mut(row).enumerate() {
                    row[at..at + wide].copy_from_slice(&columns[from + ((r << 13) + j) * wide..][..wide]);
                }
                (from, at) = (from + n * wide, at + wide);
            }
        });
        unpacked = out;
        place = (Bytes::Memory(&unpacked), 0);
    } else if how != b"binary" {
        return Err(Error::Unsupported);
    }
    let rows = Rows::new(place.0, place.1, row, count as u64)?;
    let (low, one) = match bright {
        Some(b) => range(rows.sample()?.chunks_exact(row).map(|r| b.get(r)).collect()),
        None => (0.0, 0.0),
    };
    let read = |r: &[u8]| {
        let c = match (packed, bright) {
            // (the bytes themselves: a fraction made of a colour can be one that a copy changes)
            (Some(c), _) if c.size == 4 => u32::from_le_bytes([r[c.at], r[c.at + 1], r[c.at + 2], 0]),
            (Some(c), _) => of_packed(c.get(r), c.kind),
            (_, Some(b)) => grey(((b.get(r) - low) * one) as f32),
            _ => PLAIN,
        };
        ([x.get(r), y.get(r), z.get(r)], c)
    };
    mesh(rows.points(near, read)?, coloured, None, near)
}

/// LZF: letters as they are, or "again those from so far back".
fn lzf(data: &[u8], size: usize, near: &Near) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(size);
    let mut at = 0;
    let mut said = 0;
    while let Some(&c) = data.get(at) {
        at += 1;
        if out.len() - said > 1 << 24 {
            said = out.len();
            near.go_on()?;
        }
        if c < 32 {
            out.extend_from_slice(data.get(at..at + c as usize + 1).ok_or(Error::Unsupported)?);
            at += c as usize + 1;
        } else {
            let mut long = (c >> 5) as usize;
            let mut byte = || {
                at += 1;
                data.get(at - 1).map(|b| *b as usize).ok_or(Error::Unsupported)
            };
            if long == 7 {
                long += byte()?;
            }
            let back = ((c & 31) as usize) << 8 | byte()?;
            let from = out.len().checked_sub(back + 1).ok_or(Error::Unsupported)?;
            for i in from..from + long + 2 {
                out.push(out[i]);
            }
        }
        if out.len() > size {
            return Err(Error::Unsupported);
        }
    }
    (out.len() == size).then_some(out).ok_or(Error::Unsupported)
}

// ---------------------------------------------------------------------------------------------------------------------
// Lists
// ---------------------------------------------------------------------------------------------------------------------

/// What the columns of a list are, from its first lines. A list of atoms has the same ending, and is none: a letter begins its lines.
struct List {
    /// Where the colour begins.
    colour: Option<usize>,
    bright: Option<(f64, f64)>,
}

impl List {
    fn of(head: &[u8]) -> Option<List> {
        // (the last line may be cut off)
        let end = memchr::memrchr(b'\n', head).unwrap_or(head.len());
        let (mut least, mut n, mut other) = (usize::MAX, 0, 0);
        let (mut bytes, mut fourth) = ([true; 32], Vec::new());
        let mut most = [0.0f64; 32];
        for line in lines(&head[..end]).take(400) {
            let mut row = [0.0; 32];
            let row = numbers(line, &mut row);
            if row.len() < 3 {
                other += !line.trim_ascii().is_empty() as usize;
                continue;
            }
            n += 1;
            least = least.min(row.len());
            for (i, v) in row.iter().enumerate() {
                bytes[i] &= v.fract() == 0.0 && (0.0..=255.0).contains(v);
                most[i] = most[i].max(*v);
            }
            fourth.extend(row.get(3));
        }
        // (first the number of points, or the names of the columns)
        if n == 0 || other > 3 + n / 50 {
            return None;
        }
        // the last three, or those after the place: whole numbers of one byte, not all of them 0 or 1
        let colour = [least - 3, 3].into_iter().find(|at| *at >= 3 && at + 3 <= least && (*at..at + 3).all(|i| bytes[i]) && (*at..at + 3).any(|i| most[i] > 1.0));
        let bright = (colour.is_none() && least == 4).then(|| range(fourth));
        Some(List { colour, bright })
    }
}

pub fn is_list_head(head: &[u8]) -> bool {
    List::of(head).is_some()
}

pub fn list(data: &[u8], near: &Near) -> Result<Mesh, Error> {
    let List { colour, bright } = List::of(&data[..data.len().min(crate::HEAD_LEN)]).ok_or(Error::Empty)?;
    let read = |n: &[f64]| {
        let p = [*n.first()?, *n.get(1)?, *n.get(2)?];
        let c = match (colour, bright) {
            (Some(c), _) => n.get(c..c + 3).map_or(PLAIN, |c| rgb([c[0], c[1], c[2]].map(|v| v as u8))),
            (_, Some((low, one))) => n.get(3).map_or(PLAIN, |v| grey(((v - low) * one) as f32)),
            _ => PLAIN,
        };
        Some((p, c))
    };
    mesh(text(data, near, read)?, colour.is_some() || bright.is_some(), Some(Up::Z), near)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HEAD_LEN;

    fn read(ext: &str, data: &[u8]) -> Mesh {
        assert!(crate::is_mesh(ext, &data[..data.len().min(HEAD_LEN)]), "{ext}");
        Mesh::from_bytes(ext, data).unwrap()
    }

    fn cloud(m: &Mesh) -> &Points {
        let Body::Points(p) = &m.body else { panic!("no cloud") };
        p
    }

    /// Points of a hilly field, far from the origin as on a map.
    fn field() -> Vec<([f64; 3], [u8; 3])> {
        (0..90)
            .flat_map(|i| (0..70).map(move |j| (i, j)))
            .map(|(i, j)| ([500_000.0 + i as f64 * 0.25, 5_400_000.0 + j as f64 * 0.25, 300.0 + ((i + j) as f64 * 0.2).sin()], [(i * 2) as u8, (j * 3) as u8, 90]))
            .collect()
    }

    fn same(m: &Mesh, coloured: bool) {
        let f = field();
        let p = cloud(m);
        assert_eq!((p.dots.len(), m.count), (f.len(), f.len()));
        for (i, ((at, c), (p, own))) in f.iter().zip(&p.dots).enumerate() {
            for k in 0..3 {
                assert!(((at[k] - f[0].0[k]) as f32 - p[k]).abs() < 0.002, "point {i}: {at:?} {p:?}");
            }
            assert!(!coloured || *own == rgb(*c), "point {i}: {c:?} {own:06x}");
        }
        assert!((0.15..0.5).contains(&p.apart), "{}", p.apart);
    }

    fn las_file(format: u8, eight: bool) -> Vec<u8> {
        let row = if format == 2 { 26 } else { 20 };
        let f = field();
        let mut d = vec![0u8; 227];
        d[..4].copy_from_slice(b"LASF");
        (d[24], d[25]) = (1, 2);
        d[96..100].copy_from_slice(&227u32.to_le_bytes());
        d[104] = format;
        d[105..107].copy_from_slice(&(row as u16).to_le_bytes());
        d[107..111].copy_from_slice(&(f.len() as u32).to_le_bytes());
        for (k, from) in [500_000.0f64, 5_400_000.0, 0.0].iter().enumerate() {
            d[131 + k * 8..139 + k * 8].copy_from_slice(&0.001f64.to_le_bytes());
            d[155 + k * 8..163 + k * 8].copy_from_slice(&from.to_le_bytes());
        }
        for (p, c) in &f {
            let mut r = vec![0u8; row];
            for (k, from) in [500_000.0, 5_400_000.0, 0.0].iter().enumerate() {
                r[k * 4..k * 4 + 4].copy_from_slice(&(((p[k] - from) * 1000.0).round() as i32).to_le_bytes());
            }
            if format == 2 {
                (0..3).for_each(|k| r[20 + k * 2..22 + k * 2].copy_from_slice(&(if eight { c[k] as u16 } else { (c[k] as u16) << 8 }).to_le_bytes()));
            }
            d.extend(r);
        }
        d
    }

    #[test]
    fn a_laser_scan() {
        same(&read("las", &las_file(2, false)), true);
        same(&read("las", &las_file(2, true)), true);
        let m = read("las", &las_file(0, false));
        same(&m, false);
        assert_eq!(m.up, Up::Z);
        // packed, cut off, and the log of a borehole
        let mut packed = las_file(0, false);
        packed[104] |= 128;
        assert!(matches!(Mesh::from_bytes("las", &packed), Err(Error::Unsupported)));
        let cut = las_file(2, false);
        assert_eq!(cloud(&read("las", &cut[..227 + 26 * 100 + 7])).dots.len(), 100);
        assert!(Mesh::from_bytes("las", &cut[..150]).is_err());
        assert!(!crate::is_mesh("las", b"~Version information\n"));
    }

    #[test]
    fn a_pcd_in_its_three_ways() {
        let f = field();
        let head = |how: &str| format!("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 8 8 8 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {0}\nHEIGHT 1\nPOINTS {0}\nDATA {how}\n", f.len());
        let mut text = head("ascii");
        let packed = |c: [u8; 3]| rgb(c);
        for (p, c) in &f {
            text += &format!("{} {} {} {}\n", p[0], p[1], p[2], f32::from_bits(packed(*c)));
        }
        same(&read("pcd", text.as_bytes()), true);
        let mut binary = head("binary").into_bytes();
        for (p, c) in &f {
            p.iter().for_each(|v| binary.extend(v.to_le_bytes()));
            binary.extend(packed(*c).to_le_bytes());
        }
        same(&read("pcd", &binary), true);
        // by columns, all letters as they are but for one "again"
        let mut columns: Vec<u8> = (0..3).flat_map(|k| f.iter().flat_map(move |(p, _)| p[k].to_le_bytes())).collect();
        f.iter().for_each(|(_, c)| columns.extend(packed(*c).to_le_bytes()));
        let mut lz = Vec::new();
        columns[..columns.len()].chunks(32).for_each(|c| {
            lz.push(c.len() as u8 - 1);
            lz.extend(c);
        });
        let mut data = head("binary_compressed").into_bytes();
        data.extend((lz.len() as u32).to_le_bytes());
        data.extend((columns.len() as u32).to_le_bytes());
        data.extend(&lz);
        same(&read("pcd", &data), true);
        let go = std::sync::atomic::AtomicBool::new(false);
        let near = Near::new(None, &go, 1 << 20);
        assert_eq!(lzf(&[2, b'a', b'b', b'c', 0x80, 2, 0xe0, 0, 0], 18, &near).unwrap(), b"abcabcabcccccccccc");
        // a colour that is there no times
        let none = b"FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 0\nPOINTS 2\nDATA binary\n\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x80?\0\0\x80?\0\0\x80?";
        assert_eq!(read("pcd", none).count, 2);
        assert!(lzf(&[0x20, 5], 3, &near).is_err() && lzf(&[31, 1], 32, &near).is_err());
    }

    #[test]
    fn lists_of_points_and_of_other_things() {
        let f = field();
        let of = |line: &dyn Fn(&([f64; 3], [u8; 3])) -> String| f.iter().map(line).collect::<String>();
        let coloured = of(&|(p, c)| format!("{} {} {} {} {} {}\n", p[0], p[1], p[2], c[0], c[1], c[2]));
        same(&read("xyz", coloured.as_bytes()), true);
        same(&read("pts", (format!("{}\n", f.len()) + &of(&|(p, c)| format!("{} {} {} -1200 {} {} {}\r\n", p[0], p[1], p[2], c[0], c[1], c[2]))).as_bytes()), true);
        same(&read("xyz", of(&|(p, _)| format!("{},{},{}\n", p[0], p[1], p[2])).as_bytes()), false);
        assert!(!crate::is_mesh("xyz", b"3\nwater\nO 0.0 0.0 0.1\nH 0.7 0.0 -0.4\nH -0.7 0.0 -0.4\n"));
        assert!(!crate::is_mesh("pts", b"hello\nworld\nhow\nare\nyou\n"));
    }

    #[test]
    fn a_large_scan_comes_from_the_disk_in_pieces() {
        let one = las_file(2, false);
        let (head, rows) = one.split_at(227);
        let mut data = head.to_vec();
        (0..9).for_each(|_| data.extend(rows));
        data[107..111].copy_from_slice(&(field().len() as u32 * 9).to_le_bytes());
        let path = std::env::temp_dir().join(format!("rf-mesh-{}.las", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        let go = std::sync::atomic::AtomicBool::new(false);
        let near = Near::new(None, &go, 1 << 30);
        let (a, b) = (from_disk("las", &path, data.len() as u64, &near).unwrap().unwrap(), read("las", &data));
        let whole = crate::load(&path, crate::MAX_FILE, &go).unwrap();
        let rows = Rows::new(Bytes::Disk(&path, data.len() as u64), 227, 26, u64::MAX).unwrap();
        let some = rows.every(7, 0, &near, |i, r| { assert_eq!(r, &data[227 + i * 26..][..26]); i }).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((a.count, whole.count), (field().len() * 9, field().len() * 9));
        assert!(cloud(&a).dots == cloud(&b).dots && cloud(&a).dots == cloud(&whole).dots);
        assert!(some.iter().enumerate().all(|(n, i)| n * 7 == *i) && some.len() == rows.count.div_ceil(7));
    }

    #[test]
    fn dust_far_away_does_not_make_the_cloud_small() {
        let mut text: String = (0..40_000).map(|i| format!("{} {} {}\n", i % 200, i / 200, (i % 7) as f32 * 0.1)).collect();
        text += "90000 5 5\n1 -80000 1\nnan nan nan\n";
        let m = read("xyz", text.as_bytes());
        assert!(m.size()[0] < 300.0 && m.size()[1] < 300.0 && cloud(&m).dots.len() == 40_002, "{:?}", m.size());
        let cam = crate::Camera::framed(&m, 200, 200);
        let p = crate::render(&m, &cam, 200, 200, crate::Quality::Fine);
        assert!(p.data.chunks_exact(4).filter(|p| p[3] > 0).count() > 5000);
    }
}
