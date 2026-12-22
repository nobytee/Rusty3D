//! STL (binary, text) and OBJ to triangles. Files are read in pieces side by side; a damaged part costs its own triangles only.

use memchr::{memchr, memmem};
use rayon::prelude::*;

use crate::Tri;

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

/// A number, and what follows it. Up to 18 digits are taken exactly and scaled once in f64, which is far below an f32's own step;
/// anything else (more digits, a word such as `nan`) goes through the standard library.
fn number(s: &[u8]) -> Option<(f32, &[u8])> {
    const TEN: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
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

fn point(s: &[u8]) -> Option<[f32; 3]> {
    let (x, s) = number(s)?;
    let (y, s) = number(s)?;
    let (z, _) = number(s)?;
    Some([x, y, z])
}

fn finite(t: &Tri) -> bool {
    t.iter().flatten().all(|v| v.is_finite())
}

/// Cuts `data` into pieces of about [`PIECE`] bytes; `next` says where, at or after a place, a piece may begin.
fn pieces(data: &[u8], next: impl Fn(&[u8], usize) -> Option<usize>) -> Vec<&[u8]> {
    let mut out = Vec::with_capacity(data.len() / PIECE + 1);
    let mut from = 0;
    while data.len() - from > PIECE {
        let Some(to) = next(data, from + PIECE).filter(|&to| to < data.len()) else { break };
        out.push(&data[from..to]);
        from = to;
    }
    out.push(&data[from..]);
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// STL
// ---------------------------------------------------------------------------------------------------------------------

const STL_HEAD: usize = 84;
const STL_RECORD: usize = 50;

pub fn stl(data: &[u8]) -> Vec<Tri> {
    let binary = data.get(STL_HEAD..).unwrap_or_default();
    let said = data.get(80..84).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    // Many programs begin a binary file with the word "solid" too, so the length is asked first.
    let exact = !binary.is_empty() && said.checked_mul(STL_RECORD) == Some(binary.len());
    if !exact && trim(data).get(..5).is_some_and(|w| w.eq_ignore_ascii_case(b"solid")) {
        let tris = stl_text(data);
        if !tris.is_empty() {
            return tris;
        }
    }
    // A count that cannot be right (0 from a program that never went back to fill it in, or a file still being written): whatever
    // whole records there are.
    let there = binary.len() / STL_RECORD;
    let count = if said == 0 || said > there { there } else { said };
    binary[..count * STL_RECORD]
        .par_chunks_exact(STL_RECORD)
        .with_min_len(1 << 13)
        .map(|r| {
            // (12 bytes of normal first: it is worked out from the corners instead, as many files leave it 0)
            let at = |i: usize| f32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
            std::array::from_fn(|c| std::array::from_fn(|k| at(12 + c * 12 + k * 4)))
        })
        .filter(finite)
        .collect()
}

fn stl_text(data: &[u8]) -> Vec<Tri> {
    let word: &[u8] = if memmem::find(&data[..data.len().min(4096)], b"FACET").is_some() { b"ENDFACET" } else { b"endfacet" };
    let end = memmem::Finder::new(word);
    let parts = pieces(data, |d, at| end.find(&d[at..]).map(|i| at + i + word.len()));
    let read: Vec<Vec<Tri>> = parts.into_par_iter().map(stl_text_piece).collect();
    joined(read)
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

fn lines(data: &[u8]) -> impl Iterator<Item = &[u8]> {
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

fn joined(parts: Vec<Vec<Tri>>) -> Vec<Tri> {
    if parts.len() == 1 {
        return parts.into_iter().next().unwrap_or_default();
    }
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for p in parts {
        out.extend_from_slice(&p);
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// OBJ
// ---------------------------------------------------------------------------------------------------------------------

/// A corner's place in the list of all points. A negative number in the file counts back from the points read so far; a piece
/// knows only its own, so such a corner is kept relative to the piece's first point until all pieces are counted.
#[derive(Clone, Copy)]
enum Corner {
    Whole(i64),
    InPiece(i64),
}

#[derive(Default)]
struct ObjPiece {
    points: Vec<[f32; 3]>,
    corners: Vec<Corner>,
    /// How many corners each face has.
    faces: Vec<u32>,
}

pub fn obj(data: &[u8]) -> Vec<Tri> {
    let parts = pieces(data, |d, mut at| {
        // the next line that does not go on from the one before (a `\` at the end)
        loop {
            at += memchr(b'\n', &d[at..])? + 1;
            if !goes_on(&d[..at - 1]) {
                return Some(at);
            }
        }
    });
    let parts: Vec<ObjPiece> = parts.into_par_iter().map(obj_piece).collect();
    let mut first = Vec::with_capacity(parts.len());
    let mut points = Vec::with_capacity(parts.iter().map(|p| p.points.len()).sum());
    for p in &parts {
        first.push(points.len() as i64);
        points.extend_from_slice(&p.points);
    }
    let read: Vec<Vec<Tri>> = parts
        .par_iter()
        .zip(first)
        .map(|(piece, first)| {
            let mut out = Vec::with_capacity(piece.corners.len().saturating_sub(2 * piece.faces.len()));
            let mut face = Vec::with_capacity(8);
            let mut corners = piece.corners.as_slice();
            for &n in &piece.faces {
                let (these, rest) = corners.split_at(n as usize);
                corners = rest;
                face.clear();
                face.extend(these.iter().filter_map(|c| {
                    let i = match *c {
                        Corner::Whole(i) => i,
                        Corner::InPiece(i) => first + i,
                    };
                    points.get(usize::try_from(i).ok()?).copied()
                }));
                // (a face that names a point that is not there is left out whole)
                if face.len() == n as usize {
                    triangles(&face, &mut out);
                }
            }
            out
        })
        .collect();
    joined(read)
}

fn goes_on(line: &[u8]) -> bool {
    line.strip_suffix(b"\r").unwrap_or(line).last() == Some(&b'\\')
}

fn obj_piece(piece: &[u8]) -> ObjPiece {
    let mut out = ObjPiece::default();
    let mut rest = piece;
    while !rest.is_empty() {
        // one line, with those that continue it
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
        out.corners.push(if minus { Corner::InPiece(out.points.len() as i64 - n) } else { Corner::Whole(n - 1) });
    }
    let n = out.corners.len() - from;
    if n < 3 {
        out.corners.truncate(from);
    } else {
        out.faces.push(n as u32);
    }
}

type V = [f32; 3];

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
fn triangles(face: &[V], out: &mut Vec<Tri>) {
    let mut push = |t: Tri| {
        if finite(&t) {
            out.push(t);
        }
    };
    if let [a, b, c] = *face {
        push([a, b, c]);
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
            push([o, face[i], face[i + 1]]);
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
        push([face[left[(i + m - 1) % m]], face[left[i]], face[left[(i + 1) % m]]]);
        left.remove(i);
    }
    push([face[left[0]], face[left[1]], face[left[2]]]);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for s in ["", "-", "abc", "1.2.3", "1e", "12x"] {
            assert!(number(s.as_bytes()).is_none(), "{s}");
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
