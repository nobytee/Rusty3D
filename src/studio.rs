//! 3DS (the old 3D Studio for DOS) to triangles: pieces inside pieces, each with a number that says what it is, and its length.

use std::collections::HashMap;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, rgb, rgb_of};
use crate::space::V;
use crate::{Error, PLAIN};

/// (`.3ds` is also what the games of a console are kept in; they do not begin like this)
pub fn is_3ds_head(head: &[u8]) -> bool {
    head.starts_with(b"MM") && head.len() > 12 && size(head).is_some_and(|n| n >= 12) && matches!(word(&head[6..]), Some(0x0002 | 0x3D3D | 0x0010 | 0x0011 | 0xAFFF | 0x4000 | 0xB000))
}

fn word(b: &[u8]) -> Option<u16> {
    b.first_chunk().map(|b| u16::from_le_bytes(*b))
}

fn size(b: &[u8]) -> Option<usize> {
    b.get(2..)?.first_chunk().map(|b| u32::from_le_bytes(*b) as usize)
}

fn floats<const N: usize>(b: &[u8]) -> impl Iterator<Item = [f32; N]> + '_ {
    b.chunks_exact(4 * N).map(|r| std::array::from_fn(|k| f32::from_le_bytes([r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3]])))
}

/// The pieces in a piece: number and content. One that says it is longer than what it stands in is cut off there.
fn chunks(data: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let (id, n) = (word(rest)?, size(rest)?);
        if n < 6 {
            return None;
        }
        let (this, after) = rest.split_at(n.min(rest.len()));
        rest = after;
        Some((id, &this[6..]))
    })
}

fn text(b: &[u8]) -> (&[u8], &[u8]) {
    let end = memchr::memchr(0, b).unwrap_or(b.len());
    (&b[..end], b.get(end + 1..).unwrap_or_default())
}

/// A list that begins with how many there are.
fn counted(b: &[u8], each: usize) -> Option<(&[u8], &[u8])> {
    b.get(2..)?.split_at_checked(word(b)? as usize * each)
}

struct Material {
    colour: u32,
    picture: Option<Picture>,
    scale: [f32; 2],
    offset: [f32; 2],
}

fn material(data: &[u8], near: &Near) -> (Vec<u8>, Material) {
    let mut name = Vec::new();
    let mut m = Material { colour: PLAIN, picture: None, scale: [1.0; 2], offset: [0.0; 2] };
    for (id, d) in chunks(data) {
        match id {
            0xA000 => name = text(d).0.to_vec(),
            0xA020 => {
                m.colour = chunks(d)
                    .find_map(|(id, c)| match id {
                        0x0010 | 0x0013 => floats::<3>(c).next().map(rgb_of),
                        0x0011 | 0x0012 => c.first_chunk().map(|c| rgb(*c)),
                        _ => None,
                    })
                    .unwrap_or(PLAIN);
            }
            0xA200 => {
                let mut tile = [Tile::Wrap; 2];
                let mut file = None;
                for (id, c) in chunks(d) {
                    let v = floats::<1>(c).next().map_or(0.0, |v| v[0]);
                    match id {
                        0xA300 => file = Some(String::from_utf8_lossy(text(c).0).into_owned()),
                        0xA351 if word(c).is_some_and(|f| f & 0x10 != 0) => tile = [Tile::Clamp; 2],
                        0xA351 if word(c).is_some_and(|f| f & 0x2 != 0) => tile = [Tile::Mirror; 2],
                        0xA354 => m.scale[1] = v,
                        0xA356 => m.scale[0] = v,
                        0xA358 => m.offset[0] = v,
                        0xA35A => m.offset[1] = v,
                        _ => {}
                    }
                }
                m.picture = file.and_then(|f| near.picture(&f)).map(|image| Picture { image, tile, holes: false });
            }
            _ => {}
        }
    }
    (name, m)
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let mut canvas = Canvas::new(max, near.cancel);
    let main = chunks(data).find(|(id, _)| *id == 0x4D4D).ok_or(Error::Empty)?.1;
    let editor = || chunks(main).filter(|(id, _)| *id == 0x3D3D).flat_map(|(_, d)| chunks(d));
    let mut materials = HashMap::new();
    for (_, d) in editor().filter(|(id, _)| *id == 0xAFFF) {
        near.go_on()?;
        let (name, m) = material(d, near);
        materials.insert(name, m);
    }
    for (_, d) in editor().filter(|(id, _)| *id == 0x4000) {
        for (_, mesh) in chunks(text(d).1).filter(|(id, _)| *id == 0x4100) {
            near.go_on()?;
            let (mut points, mut uv, mut faces, mut of): (Vec<V>, Vec<[f32; 2]>, _, HashMap<u16, &Material>) = (Vec::new(), Vec::new(), Default::default(), HashMap::new());
            for (id, d) in chunks(mesh) {
                match id {
                    // (the points already stand where the object does; its place, in a piece of its own, only says how it was turned)
                    0x4110 => points = counted(d, 12).map_or(Vec::new(), |(d, _)| floats(d).collect()),
                    0x4140 => uv = counted(d, 8).map_or(Vec::new(), |(d, _)| floats(d).collect()),
                    0x4120 => {
                        let Some((list, more)) = counted(d, 8) else { continue };
                        faces = list;
                        for (_, d) in chunks(more).filter(|(id, _)| *id == 0x4130) {
                            let (name, d) = text(d);
                            if let (Some(m), Some((list, _))) = (materials.get(name), counted(d, 2)) {
                                of.extend(list.chunks_exact(2).filter_map(word).map(|i| (i, m)));
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (i, f) in faces.chunks_exact(8).enumerate() {
                let c: [usize; 3] = std::array::from_fn(|k| u16::from_le_bytes([f[2 * k], f[2 * k + 1]]) as usize);
                let [Some(a), Some(b), Some(d)] = c.map(|i| points.get(i)) else { continue };
                let m = of.get(&(i as u16));
                let mut skin = Skin::plain(m.map_or(PLAIN, |m| m.colour));
                let on: [[f32; 2]; 3];
                if let Some(m) = m
                    && let Some(p) = &m.picture
                    && let [Some(a), Some(b), Some(c)] = c.map(|i| uv.get(i))
                {
                    on = [a, b, c].map(|v| std::array::from_fn(|k| v[k] * m.scale[k] + m.offset[k]));
                    skin = Skin { picture: Some((p, &on)), ..Skin::plain(PLAIN) };
                }
                canvas.face(&[*a, *b, *d], skin)?;
            }
        }
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn chunk(id: u16, parts: &[&[u8]]) -> Vec<u8> {
        let d = parts.concat();
        [&id.to_le_bytes()[..], &(d.len() as u32 + 6).to_le_bytes(), &d].concat()
    }

    #[test]
    fn faces_with_their_materials() {
        let points: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let face = [0u8, 0, 1, 0, 2, 0, 0, 0];
        let material = chunk(0xAFFF, &[&chunk(0xA000, &[b"red\0"]), &chunk(0xA020, &[&chunk(0x0011, &[&[255, 0, 0]])])]);
        let faces = chunk(0x4120, &[&[3, 0], &face, &face, &[0, 0, 1, 0, 9, 0, 0, 0], &chunk(0x4130, &[b"red\0", &[1, 0, 1, 0]])]);
        let object = chunk(0x4000, &[b"box\0", &chunk(0x4100, &[&chunk(0x4110, &[&[3, 0], &points]), &faces])]);
        let file = chunk(0x4D4D, &[&chunk(0x0002, &[&[3, 0, 0, 0]]), &chunk(0x3D3D, &[&material, &object])]);
        assert!(is_3ds_head(&file) && !is_3ds_head(b"MM\0*\0\0\0\x08\0\0\0\0\0\0"));
        let go = AtomicBool::new(false);
        let read = |d: &[u8]| read(d, &Near::new(None, &go, u64::MAX), u64::MAX);
        let f = read(&file).unwrap();
        assert_eq!((f.1.as_slice(), f.2), ([PLAIN, 0xFF0000].as_slice(), 2));
        // cut off anywhere it is no more than fewer triangles
        (0..file.len()).for_each(|n| _ = read(&file[..n]));
    }
}
