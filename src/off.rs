//! OFF to triangles: a list of points and one of faces, as text. What teaching and research like to use.

use crate::near::Near;
use crate::paint::{Canvas, Found, Skin, rgb_of};
use crate::parse::{lines, number};
use crate::{Error, PLAIN};

/// What the first word says a point has beside its place.
#[derive(Clone, Copy, Default)]
struct Has {
    picture: bool,
    colour: bool,
    normal: bool,
    four: bool,
}

/// `OFF`, or `STCN4OFF` with any of the letters before it left out.
fn first_word(word: &[u8]) -> Option<Has> {
    let mut w = word.strip_suffix(b"OFF")?;
    let mut take = |s: &[u8]| w.strip_prefix(s).inspect(|rest| w = rest).is_some();
    let has = Has { picture: take(b"ST"), colour: take(b"C"), normal: take(b"N"), four: take(b"4") };
    w.is_empty().then_some(has)
}

/// The lines with something in them.
fn said(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    lines(data).map(|l| memchr::memchr(b'#', l).map_or(l, |i| &l[..i]).trim_ascii()).filter(|l| !l.is_empty())
}

pub fn is_off_head(head: &[u8]) -> bool {
    said(head).next().and_then(|l| l.split(u8::is_ascii_whitespace).next()).and_then(first_word).is_some()
}

/// Red, green and blue: whole numbers up to 255, or parts of 1. (A single number is a place in a table that is not in the file.)
fn colour(line: &[u8]) -> Option<u32> {
    let mut rest = line;
    let c: [f32; 3] = [next(&mut rest)?, next(&mut rest)?, next(&mut rest)?];
    let whole = !line.contains(&b'.') && !(c.iter().all(|v| *v <= 1.0) && c.iter().any(|v| *v == 1.0));
    Some(rgb_of(if whole { c.map(|v| v / 255.0) } else { c }))
}

fn next(rest: &mut &[u8]) -> Option<f32> {
    let v;
    (v, *rest) = number(rest)?;
    Some(v)
}

fn whole(rest: &mut &[u8]) -> Option<usize> {
    let s = rest.trim_ascii_start();
    let (word, after) = s.split_at(s.iter().position(u8::is_ascii_whitespace).unwrap_or(s.len()));
    *rest = after;
    std::str::from_utf8(word).ok()?.parse().ok()
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let mut lines = said(data).peekable();
    let first = lines.next().ok_or(Error::Empty)?;
    let (word, rest) = first.split_at(first.iter().position(u8::is_ascii_whitespace).unwrap_or(first.len()));
    let has = first_word(word).ok_or(Error::Empty)?;
    if rest.trim_ascii() == b"BINARY" {
        return Err(Error::Unsupported);
    }
    // (some write the numbers behind the word, on its own line)
    let mut counts = if rest.trim_ascii().is_empty() { lines.next().ok_or(Error::Empty)? } else { rest };
    let (n, faces) = whole(&mut counts).zip(whole(&mut counts)).ok_or(Error::Empty)?;
    let (mut points, mut colours) = (Vec::new(), Vec::new());
    for (i, line) in lines.by_ref().take(n).enumerate() {
        if i % 4096 == 0 {
            near.go_on()?;
        }
        let mut rest = line;
        let mut p = [f32::NAN; 3];
        p.iter_mut().for_each(|v| *v = next(&mut rest).unwrap_or(f32::NAN));
        if has.four {
            let w = next(&mut rest).unwrap_or(1.0);
            p = p.map(|v| v / w);
        }
        if has.normal {
            (0..3).for_each(|_| _ = next(&mut rest));
        }
        points.push(p);
        // (many write colours without saying so in the first word)
        if has.colour || !has.normal && !has.picture {
            colours.push(colour(rest).unwrap_or(PLAIN));
        }
    }
    let coloured = colours.len() == points.len() && colours.iter().any(|c| *c != PLAIN);
    let mut canvas = Canvas::new(max, near.cancel);
    let (mut at, mut corners) = (Vec::new(), Vec::new());
    for line in lines.take(faces) {
        let mut rest = line;
        let Some(n) = whole(&mut rest) else { continue };
        (at.clear(), corners.clear());
        for _ in 0..n {
            let Some((p, i)) = whole(&mut rest).and_then(|i| Some((*points.get(i)?, i))) else { break };
            at.push(p);
            if coloured {
                corners.push(colours[i]);
            }
        }
        if at.len() != n {
            near.go_on()?;
            continue;
        }
        let skin = match colour(rest) {
            Some(c) => Skin::plain(c),
            None => Skin { corners: coloured.then_some(&corners), ..Skin::plain(PLAIN) },
        };
        canvas.face(&at, skin)?;
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn off(text: &str) -> Result<Found, Error> {
        read(text.as_bytes(), &Near::new(None, &AtomicBool::new(false), u64::MAX), u64::MAX)
    }

    #[test]
    fn faces_and_colours() {
        let f = off("# a square\nOFF\n4 3 0\n\n0 0 0\n1 0 0 # here\n1 1 0\n0 1 0\n4 0 1 2 3 255 0 0\n3 0 1 2 0.0 1.0 0.0 1.0\n3 0 1 9\n").unwrap();
        assert_eq!((f.1.as_slice(), f.2), ([0xFF0000, 0xFF0000, 0x00FF00].as_slice(), 3));
        // the numbers beside the word; colours of the points
        for word in ["COFF", "OFF"] {
            let f = off(&format!("{word} 3 1 0\n0 0 0 0 0 255 255\n1 0 0 0 0 255 255\n1 1 0 0 0 255 255\n3 0 1 2\n")).unwrap();
            assert_eq!(f.1, [0x0000FF]);
        }
        // a normal is not a colour
        let f = off("NOFF\n3 1 0\n0 0 0 0 0 1\n1 0 0 0 0 1\n1 1 0 0 0 1\n3 0 1 2\n").unwrap();
        assert!(f.1.is_empty() && f.2 == 1);
        assert!(is_off_head(b"STCN4OFF\n1") && !is_off_head(b"TURN OFF\n") && !is_off_head(b"") && !is_off_head(b"XOFF"));
        assert!(off("OFF\n99999999999999999999 1 0\n").is_err() && off("OFF\n4000000000 4000000000 0\n0 0 0\n").unwrap().2 == 0);
    }
}
