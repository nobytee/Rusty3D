//! STL (binary, text) and OBJ to triangles. Files are read in pieces side by side; a damaged part costs its own triangles only.

use std::sync::atomic::{AtomicBool, Ordering};

use memchr::{memchr, memmem};
use rayon::prelude::*;

use crate::Tri;
use crate::space::V;

/// The size a text file is cut into for the threads.
const PIECE: usize = 1 << 20;

// ---------------------------------------------------------------------------------------------------------------------
// What a file is
// ---------------------------------------------------------------------------------------------------------------------

/// An STL model, not a subtitle file (EBU STL has a code page number and then `STL25.01` or `STL30.01` at its beginning).
pub fn is_stl_head(head: &[u8]) -> bool {
    let subtitles = head.len() > 8 && &head[3..6] == b"STL" && head[6..8].iter().all(u8::is_ascii_digit);
    !subtitles && (head.len() >= 84 || trim(head).get(..5).is_some_and(|w| w.eq_ignore_ascii_case(b"solid")))
}

/// An OBJ model, not a compiler's object file: text whose every line begins with a word of the format.
pub fn is_obj_head(head: &[u8]) -> bool {
    const WORDS: &[&[u8]] = &[
        b"v", b"vt", b"vn", b"vp", b"f", b"fo", b"l", b"p", b"o", b"g", b"s", b"mg", b"mtllib", b"usemtl", b"usemap", b"maplib", b"cstype", b"deg",
        b"bmat", b"step", b"curv", b"curv2", b"surf", b"parm", b"trim", b"hole", b"scrv", b"sp", b"end", b"con", b"bevel", b"c_interp",
        b"d_interp", b"lod", b"shadow_obj", b"trace_obj", b"ctech", b"stech",
    ];
    let head = head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(head);
    if memchr(0, head).is_some() {
        return false;
    }
    // (the last line may be cut off by the end of the head)
    let whole = if head.len() >= crate::HEAD_LEN { memchr::memrchr(b'\n', head).map_or(head, |i| &head[..i]) } else { head };
    let mut seen = false;
    let mut goes_on = false;
    for line in whole.split(|&b| b == b'\n').map(trim) {
        let continued = std::mem::replace(&mut goes_on, line.last() == Some(&b'\\'));
        if line.is_empty() || continued {
            continue;
        }
        if line[0] != b'#' {
            let word = line.split(|b| b.is_ascii_whitespace()).next().unwrap_or(line);
            if !WORDS.contains(&word) {
                return false;
            }
        }
        seen = true;
    }
    seen
}

fn trim(s: &[u8]) -> &[u8] {
    s.trim_ascii()
}

// ---------------------------------------------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------------------------------------------

const TEN: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// A plain number up to the quote behind it, and what follows that: what [`number`] gives for it, sooner. `None`: ask that one.
#[inline(always)]
pub(crate) fn quoted(s: &[u8]) -> Option<(f32, &[u8])> {
    let negative = s.first() == Some(&b'-');
    let s = &s[negative as usize..];
    let digits = |from: usize, mut v: u64| {
        let mut i = from;
        while let Some(d) = s.get(i).map(|b| b.wrapping_sub(b'0')).filter(|d| *d < 10) {
            (v, i) = (v.wrapping_mul(10).wrapping_add(d as u64), i + 1);
        }
        (v, i)
    };
    let (mut v, mut i) = digits(0, 0);
    let (mut all, mut behind) = (i, 0);
    if s.get(i) == Some(&b'.') {
        let from = i + 1;
        (v, i) = digits(from, v);
        behind = i - from;
        all += behind;
    }
    if all == 0 || all > 18 || s.get(i) != Some(&b'"') {
        return None;
    }
    let v = v as f64 / TEN[behind];
    Some((if negative { -v } else { v } as f32, &s[i + 1..]))
}

/// A number, and what follows it. Up to 18 digits are taken exactly and scaled once in f64, which is far below an f32's own step;
/// anything else (more digits, a word such as `nan`) goes through the standard library.
pub(crate) fn number(s: &[u8]) -> Option<(f32, &[u8])> {
    let start = s.iter().position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\\' | b'\n'))?;
    let s = &s[start..];
    let end = s.iter().position(|b| b.is_ascii_whitespace() || *b == b'\\').unwrap_or(s.len());
    let (word, rest) = s.split_at(end);
    let slow = || std::str::from_utf8(word).ok()?.parse::<f32>().ok().map(|v| (v, rest));

    let (negative, mut i) = match word.first()? {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let (mut digits, mut mantissa, mut exponent) = (0u32, 0u64, 0i32);
    let mut point = false;
    while let Some(&b) = word.get(i) {
        match b {
            b'0'..=b'9' => {
                mantissa = mantissa.wrapping_mul(10).wrapping_add((b - b'0') as u64);
                digits += 1;
                exponent -= point as i32;
            }
            b'.' if !point => point = true,
            _ => break,
        }
        i += 1;
    }
    if digits == 0 || digits > 18 {
        return slow();
    }
    if let Some(b'e' | b'E') = word.get(i) {
        i += 1;
        let minus = match word.get(i) {
            Some(b'-') => {
                i += 1;
                true
            }
            Some(b'+') => {
                i += 1;
                false
            }
            _ => false,
        };
        let from = i;
        let mut e = 0i32;
        while let Some(b @ b'0'..=b'9') = word.get(i) {
            e = (e * 10 + (b - b'0') as i32).min(10_000);
            i += 1;
        }
        if i == from {
            return None;
        }
        exponent += if minus { -e } else { e };
    }
    if i != word.len() {
        return None;
    }
    let scaled = match exponent {
        0 => mantissa as f64,
        1..=22 => mantissa as f64 * TEN[exponent as usize],
        -22..=-1 => mantissa as f64 / TEN[-exponent as usize],
        _ => return slow(),
    };
    Some((if negative { -scaled } else { scaled } as f32, rest))
}

pub(crate) fn point(s: &[u8]) -> Option<[f32; 3]> {
    let (x, s) = number(s)?;
    let (y, s) = number(s)?;
    let (z, _) = number(s)?;
    Some([x, y, z])
}

pub(crate) fn finite(t: &Tri) -> bool {
    t.iter().flatten().all(|v| v.is_finite())
}

/// Cuts `data` into pieces of about [`PIECE`] bytes, or less when it is short; `next` says where, at or after a place, a piece may begin.
pub(crate) fn pieces(data: &[u8], next: impl Fn(&[u8], usize) -> Option<usize>) -> Vec<&[u8]> {
    // (by the length alone, never by how many threads there are: the same file is always cut in the same places)
    let piece = (data.len() / 32).clamp(PIECE / 16, PIECE);
    let mut out = Vec::with_capacity(data.len() / piece + 1);
    let mut from = 0;
    while data.len() - from > piece {
        let Some(to) = next(data, from + piece).filter(|&to| to < data.len()) else { break };
        out.push(&data[from..to]);
        from = to;
    }
    out.push(&data[from..]);
    out
}

/// A long list of numbers, read in pieces side by side. `ends` says where one may be cut, `read` reads a piece.
pub(crate) fn listed<T: Send>(text: &[u8], ends: impl Fn(u8) -> bool, read: impl Fn(&[u8]) -> Vec<T> + Sync, cancel: &AtomicBool) -> Vec<T> {
    let cut = pieces(text, |d, at| d[at..].iter().position(|b| ends(*b)).map(|i| at + i + 1));
    let mut parts: Vec<Vec<T>> = cut.into_par_iter().map(|p| if cancel.load(Ordering::Relaxed) { Vec::new() } else { read(p) }).collect();
    if parts.len() == 1 {
        return parts.pop().unwrap_or_default();
    }
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    parts.iter_mut().for_each(|p| out.append(p));
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// STL
// ---------------------------------------------------------------------------------------------------------------------

const STL_HEAD: usize = 84;
const STL_RECORD: usize = 50;

/// (`cancel`, here and for the others: once set, the pieces not begun yet are left out. The caller asks for it again and throws the
/// rest away.)
pub fn stl(data: &[u8], cancel: &AtomicBool) -> Vec<Tri> {
    let binary = data.get(STL_HEAD..).unwrap_or_default();
    let said = data.get(80..84).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    // Many programs begin a binary file with the word "solid" too, so the length is asked first.
    let exact = !binary.is_empty() && said.checked_mul(STL_RECORD) == Some(binary.len());
    if !exact && trim(data).get(..5).is_some_and(|w| w.eq_ignore_ascii_case(b"solid")) {
        let tris = stl_text(data, cancel);
        if !tris.is_empty() || cancel.load(Ordering::Relaxed) {
            return tris;
        }
    }
    // A count that cannot be right (0 from a program that never went back to fill it in, or a file still being written): whatever
    // whole records there are.
    let there = binary.len() / STL_RECORD;
    let count = if said == 0 || said > there { there } else { said };
    // (straight into its place: a gigabyte put together from parts is copied twice)
    let mut tris = Vec::new();
    binary[..count * STL_RECORD]
        .par_chunks_exact(STL_RECORD)
        .with_min_len(1 << 13)
        .map(|r| if cancel.load(Ordering::Relaxed) { [[0.0; 3]; 3] } else { stl_record(r) })
        .collect_into_vec(&mut tris);
    if !cancel.load(Ordering::Relaxed) && !tris.par_iter().with_min_len(1 << 13).all(finite) {
        tris.retain(finite);
    }
    tris
}

/// The triangles of whole records of a binary file.
fn stl_record(r: &[u8]) -> Tri {
    // (12 bytes of normal first: it is worked out from the corners instead, as many files leave it 0)
    let at = |i: usize| f32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
    std::array::from_fn(|c| std::array::from_fn(|k| at(12 + c * 12 + k * 4)))
}

/// Squares lying where some thousand triangles from all over a big binary file are, each as large as its share of the surface: what is
/// shown while the rest is read. `open` gives a thread its own way to read a place of the file (one that all share lets them wait for
/// each other). `None` for a file that is not certainly a binary one.
pub fn stl_glimpse<R: FnMut(u64, &mut [u8]) -> Option<()>>(len: u64, open: impl Fn() -> Option<R> + Sync, cancel: &AtomicBool) -> Option<(Vec<Tri>, usize)> {
    const PLACES: u64 = 8 << 10;
    // (neighbours lie in one spot: they only help to guess how large the surface is)
    const EACH: usize = 4;
    let mut head = [0; STL_HEAD];
    open()?(0, &mut head)?;
    let count = u32::from_le_bytes([head[80], head[81], head[82], head[83]]) as u64;
    if count * STL_RECORD as u64 + STL_HEAD as u64 != len || count < 4 * PLACES {
        return None;
    }
    let normal = |t: &Tri| cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let area = |t: &Tri| dot(normal(t), normal(t)).sqrt() / 2.0;
    let some: Vec<(Tri, f32)> = (0..PLACES as u32)
        .into_par_iter()
        .with_min_len(256)
        .map_init(&open, |read, i| {
            // (not when the model is not wanted any more: a slow disk takes its time for each)
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let mut b = [0; EACH * STL_RECORD];
            read.as_mut()?(STL_HEAD as u64 + i as u64 * (count - EACH as u64) / (PLACES - 1) * STL_RECORD as u64, &mut b)?;
            let near = b.chunks_exact(STL_RECORD).map(stl_record).filter(finite);
            let (mut best, mut all, mut n) = (None::<Tri>, 0.0, 0.0);
            for t in near {
                all += area(&t);
                n += 1.0;
                best = best.filter(|b| area(b) >= area(&t)).or(Some(t));
            }
            best.map(|t| (t, all / n))
        })
        .flatten()
        .collect();
    let mean = some.iter().map(|(_, a)| *a as f64).sum::<f64>() / some.len().max(1) as f64;
    // half a side; twice the share across, so that few gaps are left between places that are not evenly apart
    let side = (mean * count as f64 / some.len().max(1) as f64).sqrt() as f32;
    let squares = some.iter().filter_map(|(t, _)| {
        let n = normal(t);
        let len = dot(n, n).sqrt();
        let along = sub(t[1], t[0]);
        let long = dot(along, along).sqrt();
        if !(len > 0.0 && long > 0.0) {
            return None;
        }
        let u = along.map(|v| v / long * side);
        let v = cross(n.map(|v| v / len), u);
        let mid: V = std::array::from_fn(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0);
        let c = |a: f32, b: f32| -> V { std::array::from_fn(|k| mid[k] + a * u[k] + b * v[k]) };
        Some([[c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0)], [c(-1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)]])
    });
    Some((squares.flatten().filter(finite).collect(), count as usize))
}

fn stl_text(data: &[u8], cancel: &AtomicBool) -> Vec<Tri> {
    let word: &[u8] = if memmem::find(&data[..data.len().min(4096)], b"FACET").is_some() { b"ENDFACET" } else { b"endfacet" };
    let end = memmem::Finder::new(word);
    let parts = pieces(data, |d, at| end.find(&d[at..]).map(|i| at + i + word.len()));
    let read: Vec<Vec<Tri>> = parts.into_par_iter().map(|p| if cancel.load(Ordering::Relaxed) { Vec::new() } else { stl_text_piece(p) }).collect();
    joined(read, cancel)
}

fn stl_text_piece(piece: &[u8]) -> Vec<Tri> {
    // (a facet takes about 250 bytes)
    let mut out = Vec::with_capacity(piece.len() / 200);
    let mut corners = [[0.0; 3]; 3];
    let mut n = 0;
    for line in lines(piece) {
        let line = line.trim_ascii_start();
        let Some(first) = line.first() else { continue };
        if first | 0x20 == b'v' && line.len() > 7 && line[..6].eq_ignore_ascii_case(b"vertex") {
            match point(&line[6..]) {
                Some(p) if n < 3 => corners[n] = p,
                // a broken line spoils its own facet
                _ => corners[n.min(2)] = [f32::NAN; 3],
            }
            n += 1;
        } else if line.len() >= 7 && line[..7].eq_ignore_ascii_case(b"endloop") {
            if n == 3 && finite(&corners) {
                out.push(corners);
            }
            n = 0;
        }
    }
    out
}

pub(crate) fn lines(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = data;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (line, next) = match memchr(b'\n', rest) {
            Some(i) => (&rest[..i], &rest[i + 1..]),
            None => (rest, &rest[rest.len()..]),
        };
        rest = next;
        Some(line)
    })
}

/// The parts one after the other, copied by several threads.
pub(crate) fn joined<T: Copy + Default + Send + Sync>(parts: Vec<Vec<T>>, cancel: &AtomicBool) -> Vec<T> {
    if parts.len() == 1 {
        return parts.into_iter().next().unwrap_or_default();
    }
    let mut out = vec![T::default(); parts.iter().map(Vec::len).sum()];
    let mut rest = out.as_mut_slice();
    let places: Vec<(&mut [T], Vec<T>)> = parts
        .into_iter()
        .map(|p| {
            let (this, more) = std::mem::take(&mut rest).split_at_mut(p.len());
            rest = more;
            (this, p)
        })
        .collect();
    places.into_par_iter().filter(|_| !cancel.load(Ordering::Relaxed)).for_each(|(to, from)| to.copy_from_slice(&from));
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// OBJ
// ---------------------------------------------------------------------------------------------------------------------

/// A corner's place in the list of all points. A negative number in the file counts back from the points read so far; a piece
/// knows only its own, so such a corner is kept relative to the piece's first point until all pieces are counted.
///
/// (Both in one number, the lowest bit says which: there are three to a triangle, and they are most of what reading a big file takes.)
#[derive(Clone, Copy)]
struct Corner(i64);

impl Corner {
    fn new(i: i64, in_piece: bool) -> Corner {
        Corner(i << 1 | in_piece as i64)
    }

    fn at(self, first: i64) -> i64 {
        (self.0 >> 1) + if self.0 & 1 == 1 { first } else { 0 }
    }
}

#[derive(Default)]
struct ObjPiece {
    points: Vec<[f32; 3]>,
    corners: Vec<Corner>,
    /// How many corners each face has.
    faces: Vec<u32>,
}

pub fn obj(data: &[u8], cancel: &AtomicBool) -> Vec<Tri> {
    let parts: Vec<ObjPiece> = obj_pieces(data).into_par_iter().map(|p| if cancel.load(Ordering::Relaxed) { ObjPiece::default() } else { obj_piece(p) }).collect();
    let mut first = Vec::with_capacity(parts.len());
    let mut points = Vec::with_capacity(parts.iter().map(|p| p.points.len()).sum());
    for p in parts.iter().take_while(|_| !cancel.load(Ordering::Relaxed)) {
        first.push(points.len() as i64);
        points.extend_from_slice(&p.points);
    }
    // (each piece goes as soon as its triangles are made: together they take more than the model)
    let read: Vec<Vec<Tri>> = parts
        .into_par_iter()
        .zip(first)
        .map(|(piece, first)| {
            if cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(piece.corners.len().saturating_sub(2 * piece.faces.len()));
            let mut face = Vec::with_capacity(8);
            let mut corners = piece.corners.as_slice();
            for &n in &piece.faces {
                let (these, rest) = corners.split_at(n as usize);
                corners = rest;
                face.clear();
                face.extend(these.iter().filter_map(|c| {
                    points.get(usize::try_from(c.at(first)).ok()?).copied()
                }));
                // (a face that names a point that is not there is left out whole)
                if face.len() == n as usize {
                    triangles(&face, &mut out);
                }
            }
            out
        })
        .collect();
    joined(read, cancel)
}

pub(crate) fn obj_pieces(data: &[u8]) -> Vec<&[u8]> {
    pieces(data, |d, mut at| {
        // the next line that does not go on from the one before (a `\` at the end)
        loop {
            at += memchr(b'\n', &d[at..])? + 1;
            if !goes_on(&d[..at - 1]) {
                return Some(at);
            }
        }
    })
}

fn goes_on(line: &[u8]) -> bool {
    line.strip_suffix(b"\r").unwrap_or(line).last() == Some(&b'\\')
}

/// The lines of an OBJ, each with those that continue it.
pub(crate) fn obj_lines(piece: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = piece;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let mut end = 0;
        loop {
            match memchr(b'\n', &rest[end..]) {
                Some(i) => {
                    end += i;
                    if goes_on(&rest[..end]) {
                        end += 1;
                        continue;
                    }
                }
                None => end = rest.len(),
            }
            break;
        }
        let line = rest[..end].trim_ascii_start();
        rest = rest.get(end + 1..).unwrap_or_default();
        Some(line)
    })
}

fn obj_piece(piece: &[u8]) -> ObjPiece {
    let mut out = ObjPiece::default();
    for line in obj_lines(piece) {
        match line {
            // (a point that cannot be read still counts, or every face after it would name the wrong ones)
            [b'v', b' ' | b'\t', at @ ..] => out.points.push(point(at).unwrap_or([f32::NAN; 3])),
            [b'f', b' ' | b'\t', at @ ..] | [b'f', b'o', b' ' | b'\t', at @ ..] => obj_face(at, &mut out),
            _ => {}
        }
    }
    out
}

/// `f 1 2 3`, `f 1/1/1 2/2/2 ...`, `f 1//1 ...`: only the first number of each corner is the point.
fn obj_face(line: &[u8], out: &mut ObjPiece) {
    let from = out.corners.len();
    for word in line.split(|b| b.is_ascii_whitespace() || *b == b'\\').filter(|w| !w.is_empty()) {
        if word[0] == b'#' {
            break;
        }
        let (minus, digits) = match word.strip_prefix(b"-") {
            Some(d) => (true, d),
            None => (false, word),
        };
        let mut n = 0i64;
        let mut len = 0;
        for b in digits.iter().take_while(|b| b.is_ascii_digit()).take(18) {
            n = n * 10 + (b - b'0') as i64;
            len += 1;
        }
        if len == 0 || n == 0 {
            out.corners.truncate(from);
            return;
        }
        out.corners.push(if minus { Corner::new(out.points.len() as i64 - n, true) } else { Corner::new(n - 1, false) });
    }
    let n = out.corners.len() - from;
    if n < 3 {
        out.corners.truncate(from);
    } else {
        out.faces.push(n as u32);
    }
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A face with any number of corners as triangles. A face that bends inwards (an L, a letter) is cut ear by ear: a plain fan would
/// draw across its notch.
pub(crate) fn triangulate(face: &[V], mut push: impl FnMut([usize; 3])) {
    if face.len() == 3 {
        push([0, 1, 2]);
        return;
    }
    // the face's own direction (Newell), whichever corners bend
    let o = face[0];
    let mut normal = [0.0; 3];
    for i in 1..face.len() - 1 {
        let c = cross(sub(face[i], o), sub(face[i + 1], o));
        normal = std::array::from_fn(|k| normal[k] + c[k]);
    }
    let turn = |a: V, b: V, c: V| dot(cross(sub(b, a), sub(c, b)), normal);
    let n = face.len();
    // (cutting ears is quadratic: a face of thousands of corners is drawn as a fan)
    if n > 512 || (0..n).all(|i| turn(face[i], face[(i + 1) % n], face[(i + 2) % n]) >= 0.0) {
        for i in 1..n - 1 {
            push([0, i, i + 1]);
        }
        return;
    }
    let mut left: Vec<usize> = (0..n).collect();
    while left.len() > 3 {
        let m = left.len();
        let ear = (0..m).find(|&i| {
            let (ia, ib, ic) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
            let (a, b, c) = (face[ia], face[ib], face[ic]);
            turn(a, b, c) > 0.0
                && !left.iter().any(|&j| {
                    let p = face[j];
                    j != ia && j != ib && j != ic && p != a && p != b && p != c && turn(a, b, p) >= 0.0 && turn(b, c, p) >= 0.0 && turn(c, a, p) >= 0.0
                })
        });
        // (no ear: a face that crosses itself; any corner goes)
        let i = ear.unwrap_or(1);
        push([left[(i + m - 1) % m], left[i], left[(i + 1) % m]]);
        left.remove(i);
    }
    push([left[0], left[1], left[2]]);
}

fn triangles(face: &[V], out: &mut Vec<Tri>) {
    triangulate(face, |i| {
        let t = i.map(|i| face[i]);
        if finite(&t) {
            out.push(t);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stl(data: &[u8]) -> Vec<Tri> {
        super::stl(data, &AtomicBool::new(false))
    }

    fn obj(data: &[u8]) -> Vec<Tri> {
        super::obj(data, &AtomicBool::new(false))
    }

    const T: Tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.5, -3.0]];

    fn binary(head: &[u8], said: u32, tris: &[Tri]) -> Vec<u8> {
        let mut d = head.to_vec();
        d.resize(80, 0);
        d.extend(said.to_le_bytes());
        for t in tris {
            d.extend([0; 12]);
            t.iter().flatten().for_each(|v| d.extend(v.to_le_bytes()));
            d.extend([0; 2]);
        }
        d
    }

    fn text(tris: &[Tri]) -> String {
        let mut s = String::from("solid part\n");
        for t in tris {
            s += "  facet normal 0 0 0\n    outer loop\n";
            t.iter().for_each(|p| s += &format!("      vertex {:e} {} {}\n", p[0], p[1], p[2]));
            s += "    endloop\n  endfacet\n";
        }
        s + "endsolid part\n"
    }

    #[test]
    fn numbers_are_read_as_the_standard_library_reads_them() {
        for s in ["0", "-0.0", "1", "-1.5", "+2.25", "1e3", "1.5E-3", "123456.789", "-.5", "5.", "3.4028235e38", "1e-40", "0.30000001192092896", "9999999999999999999999"] {
            let want: f32 = s.parse().unwrap();
            assert_eq!(number(s.as_bytes()).map(|n| n.0.to_bits()), Some(want.to_bits()), "{s}");
        }
        for s in ["0", "-0.0", "1", "-1.5", "123456.789", "-.5", "5.", "0.30000001192092896", "-98.7654321098765432"] {
            assert_eq!(quoted(format!("{s}\" y").as_bytes()).map(|n| (n.0.to_bits(), n.1)), number(s.as_bytes()).map(|n| (n.0.to_bits(), &b" y"[..])), "{s}");
        }
        for s in ["", "-", "abc", "1.2.3", "1e", "12x"] {
            assert!(number(s.as_bytes()).is_none(), "{s}");
            assert!(quoted(format!("{s}\"").as_bytes()).is_none(), "{s}");
        }
    }

    #[test]
    fn a_binary_stl_whatever_its_head_says() {
        assert_eq!(stl(&binary(b"made by a test", 2, &[T, T])), vec![T, T]);
        // the word of a text file at the start of a binary one
        assert_eq!(stl(&binary(b"solid cube", 2, &[T, T])), vec![T, T]);
        // a count never filled in, and one of a file cut off while it was copied
        assert_eq!(stl(&binary(b"", 0, &[T, T])), vec![T, T]);
        let mut cut = binary(b"", 3, &[T, T, T]);
        cut.truncate(cut.len() - 10);
        assert_eq!(stl(&cut), vec![T, T]);
        // numbers that are none cost their own triangle
        assert_eq!(stl(&binary(b"", 2, &[[[f32::NAN; 3]; 3], T])), vec![T]);
        assert!(stl(b"").is_empty() && stl(&[0; 84]).is_empty());
    }

    #[test]
    fn a_text_stl_in_any_case_and_with_a_broken_facet() {
        let s = text(&[T, T]);
        assert_eq!(stl(s.as_bytes()), vec![T, T]);
        assert_eq!(stl(s.to_uppercase().as_bytes()), vec![T, T]);
        assert_eq!(stl(s.replace('\n', "\r\n").as_bytes()), vec![T, T]);
        assert_eq!(stl(s.replacen("vertex 1e0", "vertex oops", 1).as_bytes()), vec![T]);
    }

    /// The pieces a big file is cut into meet without a triangle lost or read twice.
    #[test]
    fn a_text_file_of_many_pieces_keeps_every_triangle_in_order() {
        let many: Vec<Tri> = (0..20_000).map(|i| [[i as f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).collect();
        let s = text(&many);
        assert!(s.len() > 2 * PIECE);
        assert_eq!(stl(s.as_bytes()), many);
        let mut o = String::new();
        for t in &many {
            t.iter().for_each(|p| o += &format!("v {} {} {}\n", p[0], p[1], p[2]));
            // counted back from here, so a piece has to know how many points came before it
            o += "f -3 -2 \\\r\n -1\n# a line so that the pieces are cut in many different places\n";
        }
        assert!(o.len() > PIECE);
        assert_eq!(obj(o.as_bytes()), many);
    }

    #[test]
    fn an_obj_with_every_way_to_name_a_corner() {
        let v = "o x\nv 0 0 0\nv 1 0 0 1.0\nv\t0 2.5 -3 0.5 0.5 0.5\nvt 0 0\nvn 0 0 1\n";
        for f in ["f 1 2 3", "f 1/1 2/1 3/1", "f 1/1/1 2/1/1 3/1/1", "f 1//1 2//1 3//1 # note", "f -3 -2 -1", "fo 1 2 3"] {
            assert_eq!(obj(format!("{v}{f}\n").as_bytes()), vec![T], "{f}");
        }
        for f in ["f 1 2", "f 1 2 9", "f 1 2 x", "f 0 1 2", "f -9 1 2", "l 1 2 3"] {
            assert!(obj(format!("{v}{f}\n").as_bytes()).is_empty(), "{f}");
        }
        // faces before their points, and no line break at the end
        assert_eq!(obj(b"f 1 2 3\nv 0 0 0\nv 1 0 0\nv 0 2.5 -3"), vec![T]);
    }

    /// The area of an L is that of its triangles together; a fan from a bad corner covers the notch as well.
    #[test]
    fn a_face_that_bends_inwards_is_not_drawn_across_its_notch() {
        let l = [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [1., 1., 0.], [1., 2., 0.], [0., 2., 0.]];
        for start in 0..l.len() {
            for reversed in [false, true] {
                let mut face = l.to_vec();
                face.rotate_left(start);
                if reversed {
                    face.reverse();
                }
                let mut out = Vec::new();
                triangles(&face, &mut out);
                assert_eq!(out.len(), 4);
                let area: f32 = out.iter().map(|t| cross(sub(t[1], t[0]), sub(t[2], t[0]))[2].abs() / 2.0).sum();
                assert!((area - 3.0).abs() < 1e-5, "from corner {start}: {area}");
            }
        }
    }

    #[test]
    fn a_compilers_object_file_and_subtitles_are_no_models() {
        // COFF for x64: the machine, the number of sections, a time
        assert!(!is_obj_head(b"\x64\x86\x03\x00\x12\x34\x56\x78\x00\x00"));
        assert!(!is_obj_head(b"") && !is_obj_head(b"int main() {}\n"));
        assert!(is_obj_head(b"# Blender 4.2\r\nmtllib a.mtl\r\no Cube\r\nv 1 1 1\r\n"));
        assert!(is_obj_head(b"\xEF\xBB\xBFv 1 1 1\n") && is_obj_head(b"f 1 2 \\\n 3 4\nv 0 0 0\n"));
        // cut in the middle of a word by the end of the head
        let mut long = b"v 1.0 2.0 3.0\n".repeat(crate::HEAD_LEN / 14 + 1);
        long.truncate(crate::HEAD_LEN - 3);
        long.extend(b"\nus");
        assert!(is_obj_head(&long));
        let mut ebu = b"850STL25.01".to_vec();
        ebu.resize(1024, b' ');
        assert!(!is_stl_head(&ebu));
        assert!(is_stl_head(&binary(b"", 1, &[T])) && is_stl_head(b"solid x\nendsolid"));
        assert!(!is_stl_head(b"notes"));
    }

    /// Whatever bytes come, reading ends without a panic.
    #[test]
    fn any_bytes_at_all() {
        let mut seed = 1u32;
        for len in 0..600 {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    const BYTES: &[u8] = b"vf solidvertex endloop\n\\\r-/.0123456789e#\0\xff";
                    BYTES[(seed >> 16) as usize % BYTES.len()]
                })
                .collect();
            let _ = (stl(&data), obj(&data), is_stl_head(&data), is_obj_head(&data));
            let _ = stl(&[b"solid ".as_slice(), &data].concat());
        }
    }
}
