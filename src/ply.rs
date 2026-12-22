//! PLY to triangles: what 3D scanners and Blender write. Its head says what is in it and how it is written, value by value.

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, rgb_of};
use crate::parse::{lines, number};
use crate::{Error, PLAIN};

pub fn is_ply_head(head: &[u8]) -> bool {
    matches!(head, [b'p', b'l', b'y', b'\r' | b'\n', ..])
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn of(word: &[u8]) -> Option<Kind> {
        Some(match word {
            b"char" | b"int8" => Kind::I8,
            b"uchar" | b"uint8" => Kind::U8,
            b"short" | b"int16" => Kind::I16,
            b"ushort" | b"uint16" => Kind::U16,
            b"int" | b"int32" => Kind::I32,
            b"uint" | b"uint32" => Kind::U32,
            b"float" | b"float32" => Kind::F32,
            b"double" | b"float64" => Kind::F64,
            _ => return None,
        })
    }

    /// The value that stands for a full colour.
    fn full(self) -> f64 {
        match self {
            Kind::F32 | Kind::F64 => 1.0,
            Kind::I16 | Kind::U16 => 65535.0,
            _ => 255.0,
        }
    }
}

struct Prop<'a> {
    name: &'a [u8],
    /// For a list: how its length is written.
    list: Option<Kind>,
    kind: Kind,
}

struct Element<'a> {
    name: &'a [u8],
    count: u64,
    props: Vec<Prop<'a>>,
}

#[derive(Clone, Copy, PartialEq)]
enum How {
    Text,
    Little,
    Big,
}

struct Values<'a> {
    rest: &'a [u8],
    how: How,
}

impl Values<'_> {
    /// (an f64 holds every value of every kind exactly)
    fn next(&mut self, kind: Kind) -> Option<f64> {
        if self.how == How::Text {
            let from = self.rest.iter().position(|b| !b.is_ascii_whitespace())?;
            let s = &self.rest[from..];
            // whole numbers by themselves: the place of a point in a list of many millions does not fit into the f32 of `number`
            let digits = s.iter().take(16).take_while(|b| b.is_ascii_digit()).count();
            if digits > 0 && s.get(digits).is_none_or(u8::is_ascii_whitespace) {
                self.rest = &s[digits..];
                return Some(s[..digits].iter().fold(0u64, |n, b| n * 10 + (b - b'0') as u64) as f64);
            }
            let (v, rest) = number(s)?;
            self.rest = rest;
            return Some(v as f64);
        }
        let big = self.how == How::Big;
        macro_rules! read {
            ($t:ty) => {{
                let (b, rest) = self.rest.split_first_chunk()?;
                self.rest = rest;
                (if big { <$t>::from_be_bytes(*b) } else { <$t>::from_le_bytes(*b) }) as f64
            }};
        }
        Some(match kind {
            Kind::I8 => read!(i8),
            Kind::U8 => read!(u8),
            Kind::I16 => read!(i16),
            Kind::U16 => read!(u16),
            Kind::I32 => read!(i32),
            Kind::U32 => read!(u32),
            Kind::F32 => read!(f32),
            Kind::F64 => read!(f64),
        })
    }
}

struct Head<'a> {
    how: How,
    elements: Vec<Element<'a>>,
    pictures: Vec<String>,
    data: &'a [u8],
}

fn head(data: &[u8]) -> Option<Head<'_>> {
    let (mut how, mut elements, mut pictures) = (None, Vec::<Element>::new(), Vec::new());
    let mut at = 0;
    for line in lines(data) {
        at += line.len() + 1;
        let mut words = line.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty());
        let word = |w: Option<&[u8]>| std::str::from_utf8(w?).ok()?.parse::<u64>().ok();
        match words.next() {
            Some(b"format") => {
                how = Some(match words.next()? {
                    b"ascii" => How::Text,
                    b"binary_little_endian" => How::Little,
                    b"binary_big_endian" => How::Big,
                    _ => return None,
                });
            }
            Some(b"comment") if words.next() == Some(b"TextureFile") => {
                let name = line.trim_ascii().splitn(3, |b| *b == b' ').nth(2)?;
                pictures.push(String::from_utf8_lossy(name).into_owned());
            }
            Some(b"element") => elements.push(Element { name: words.next()?, count: word(words.next())?, props: Vec::new() }),
            Some(b"property") => {
                let mut kind = words.next()?;
                let mut list = None;
                if kind == b"list" {
                    list = Some(Kind::of(words.next()?)?);
                    kind = words.next()?;
                }
                elements.last_mut()?.props.push(Prop { name: words.next()?, list, kind: Kind::of(kind)? });
            }
            Some(b"end_header") => return Some(Head { how: how?, elements, pictures, data: data.get(at..)? }),
            _ => {}
        }
    }
    None
}

/// Which part of a colour a value is.
fn part(name: &[u8]) -> Option<usize> {
    match name {
        b"red" | b"diffuse_red" | b"r" => Some(0),
        b"green" | b"diffuse_green" | b"g" => Some(1),
        b"blue" | b"diffuse_blue" | b"b" => Some(2),
        _ => None,
    }
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let h = head(data).ok_or(Error::Empty)?;
    let mut canvas = Canvas::new(max, near.cancel);
    let mut v = Values { rest: h.data, how: h.how };
    let (mut points, mut colours, mut on_picture) = (Vec::new(), Vec::new(), Vec::new());
    // (a file that ends too soon shows what is there)
    'all: for e in h.elements.iter().filter(|e| !e.props.is_empty()) {
        if e.name == b"vertex" {
            // where each value goes: the place, the colour, the place on the picture
            let slot = |p: &Prop| match p.name {
                b"x" => 0,
                b"y" => 1,
                b"z" => 2,
                b"s" | b"u" | b"texture_u" | b"texture_s" => 6,
                b"t" | b"v" | b"texture_v" | b"texture_t" => 7,
                n => part(n).map_or(8, |k| 3 + k),
            };
            let slots: Vec<(usize, f64)> = e.props.iter().map(|p| (slot(p), if part(p.name).is_some() { p.kind.full() } else { 1.0 })).collect();
            let has = |s: usize| slots.iter().any(|(x, _)| *x == s);
            let (coloured, placed) = (has(3) && has(4) && has(5), has(6) && has(7) && !h.pictures.is_empty());
            for i in 0..e.count {
                if i % 4096 == 0 {
                    near.go_on()?;
                }
                let mut row = [0.0f32; 9];
                for (p, (slot, full)) in e.props.iter().zip(&slots) {
                    if let Some(count) = p.list {
                        let Some(n) = v.next(count) else { break 'all };
                        for _ in 0..n as u64 {
                            if v.next(p.kind).is_none() {
                                break 'all;
                            }
                        }
                        continue;
                    }
                    let Some(x) = v.next(p.kind) else { break 'all };
                    row[*slot] = (x / full) as f32;
                }
                points.push([row[0], row[1], row[2]]);
                if coloured {
                    colours.push(rgb_of([row[3], row[4], row[5]]));
                }
                if placed {
                    on_picture.push([row[6], row[7]]);
                }
            }
            continue;
        }
        let (mut face, mut uv, mut at, mut corner_colours, mut corner_uv) = (Vec::<f64>::new(), Vec::<f64>::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..e.count {
            if i % 4096 == 0 {
                near.go_on()?;
            }
            (face.clear(), uv.clear());
            let (mut own, mut has_own, mut picture) = ([0.0f32; 3], false, 0);
            for p in &e.props {
                let Some(first) = v.next(p.list.unwrap_or(p.kind)) else { break 'all };
                if p.list.is_none() {
                    if let Some(k) = part(p.name) {
                        own[k] = (first / p.kind.full()) as f32;
                        has_own = true;
                    } else if p.name == b"texnumber" {
                        picture = first as usize;
                    }
                    continue;
                }
                let mut ignored = Vec::new();
                let list = match p.name {
                    b"vertex_indices" | b"vertex_index" => &mut face,
                    b"texcoord" => &mut uv,
                    _ => &mut ignored,
                };
                for i in 0..first as u64 {
                    // (the length of a list is the file's word: one of billions must stop too)
                    if i % (1 << 20) == 1 << 19 {
                        near.go_on()?;
                    }
                    let Some(x) = v.next(p.kind) else { break 'all };
                    list.push(x);
                }
            }
            let mut put = |face: &[f64], uv: &[f64]| -> Result<(), Error> {
                (at.clear(), corner_colours.clear(), corner_uv.clear());
                at.extend(face.iter().filter_map(|&i| points.get(i as usize).copied()));
                // (one that names a point that is not there is left out whole)
                if at.len() < 3 || at.len() != face.len() || face.iter().any(|i| *i < 0.0) {
                    return Ok(());
                }
                let mut skin = Skin::plain(if has_own { rgb_of(own) } else { PLAIN });
                if !has_own && !colours.is_empty() {
                    corner_colours.extend(face.iter().map(|&i| colours[i as usize]));
                    skin.corners = Some(&corner_colours);
                }
                if uv.len() == 2 * face.len() {
                    corner_uv.extend(uv.chunks_exact(2).map(|c| [c[0] as f32, c[1] as f32]));
                } else if !on_picture.is_empty() {
                    corner_uv.extend(face.iter().map(|&i| on_picture[i as usize]));
                }
                let shown = if corner_uv.is_empty() { None } else { h.pictures.get(picture).and_then(|n| near.picture(n)) };
                let shown = shown.map(|image| Picture { image, tile: [Tile::Wrap; 2], holes: false });
                if let Some(p) = &shown {
                    skin = Skin { picture: Some((p, &corner_uv)), ..Skin::plain(PLAIN) };
                }
                canvas.face(&at, skin)
            };
            if e.name == b"face" {
                put(&face, &uv)?;
            } else if e.name == b"tristrips" {
                for strip in face.split(|i| *i < 0.0) {
                    for (i, t) in strip.windows(3).enumerate() {
                        let t = if i % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] };
                        // (a strip turns a corner by naming a point twice)
                        if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                            put(&t, &[])?;
                        }
                    }
                }
            }
        }
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn ply(data: &[u8]) -> Result<Found, Error> {
        read(data, &Near::new(None, &AtomicBool::new(false), u64::MAX), u64::MAX)
    }

    #[test]
    fn text_and_both_binary_kinds_are_read_alike() {
        let head = |how: &str| format!("ply\r\nformat {how} 1.0\r\ncomment made by hand\r\nelement vertex 4\r\nproperty float x\r\nproperty double y\r\nproperty float z\r\nproperty uchar red\r\nproperty uchar green\r\nproperty uchar blue\r\nelement face 1\r\nproperty int quality\r\nproperty list uchar int vertex_indices\r\nelement edge 1\r\nproperty int vertex1\r\nend_header\r\n");
        let want = |f: Found| {
            assert_eq!(f.0, [[[0.0; 3], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0]], [[0.0; 3], [2.0, 3.0, 0.0], [0.0, 3.0, 0.5]]]);
            assert_eq!((f.1, f.2), (vec![0xFF8000; 2], 2));
        };
        let points = [[0.0f64, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.5]];
        let mut text = head("ascii").into_bytes();
        points.iter().for_each(|p| text.extend(format!("{} {} {} 255 128 0\n", p[0], p[1], p[2]).bytes()));
        text.extend(b"-7 4 0 1 2 3\n5\n");
        want(ply(&text).unwrap());
        for big in [false, true] {
            let mut b = head(if big { "binary_big_endian" } else { "binary_little_endian" }).into_bytes();
            let mut put = |v: &[u8]| if big { b.extend(v.iter().rev()) } else { b.extend(v) };
            for p in points {
                put(&(p[0] as f32).to_le_bytes());
                put(&p[1].to_le_bytes());
                put(&(p[2] as f32).to_le_bytes());
                [255, 128, 0].iter().for_each(|c| put(&[*c]));
            }
            put(&(-7i32).to_le_bytes());
            put(&[4]);
            (0..4i32).for_each(|i| put(&i.to_le_bytes()));
            put(&5i32.to_le_bytes());
            want(ply(&b).unwrap());
            // cut off in the middle of the last face, and a count nothing stands behind
            assert_eq!(ply(&b[..b.len() - 8]).unwrap().2, 0);
        }
    }

    #[test]
    fn strips_colours_of_faces_and_broken_ones() {
        let strip = b"ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\nelement tristrips 1\nproperty list int int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n2 2 0\n8 0 1 2 3 -1 2 3 4\n";
        assert_eq!(ply(strip).unwrap().2, 3);
        let faces = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 3\nproperty list uchar int vertex_index\nproperty float red\nproperty float green\nproperty float blue\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2 1 0 0\n3 0 1 9 0 1 0\n3 0 1 -1 0 1 0\n";
        let f = ply(faces).unwrap();
        assert_eq!((f.1.as_slice(), f.2), ([0xFF0000].as_slice(), 1));
        assert!(matches!(ply(b"ply\nformat ascii 1.0\nelement vertex 3\n"), Err(Error::Empty)));
        let stopped = AtomicBool::new(true);
        assert!(matches!(read(strip, &Near::new(None, &stopped, 1), u64::MAX), Err(Error::Cancelled)));
        assert!(matches!(read(strip, &Near::new(None, &AtomicBool::new(false), 1), 36), Err(Error::TooBig)));
    }
}
