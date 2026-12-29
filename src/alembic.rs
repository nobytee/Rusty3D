//! Alembic, what films keep their moving bodies in: the first moment of it, as triangles. A tree of numbered blocks (Ogawa); the older
//! files in HDF5 are another format with the same ending.

use rayon::prelude::*;

use crate::cage::{Cage, Look, Per, Spread, seen};
use crate::near::Near;
use crate::paint::{Canvas, Found};
use crate::space::{HERE, Place, both, moved, scaled, turned_around};
use crate::Error;

pub fn is_abc_head(head: &[u8]) -> bool {
    head.starts_with(b"Ogawa\xff")
}

/// A block: how many others it has, and where the list of them is.
#[derive(Clone, Copy)]
struct Group {
    at: usize,
    count: usize,
}

struct File<'a> {
    data: &'a [u8],
    near: &'a Near<'a>,
    /// The notes many objects have in common.
    notes: Vec<&'a [u8]>,
}

/// One entry of the lists that tell what a compound has.
struct Property<'a> {
    name: &'a [u8],
    notes: &'a [u8],
    /// 0: others in it; 1: one value; more: a list.
    what: u32,
    pod: u32,
    /// Numbers in one value.
    each: usize,
    group: Group,
}

/// Reads numbers one after the other.
struct Words<'a>(&'a [u8]);

impl<'a> Words<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }

    /// `hint`: 0 one byte, 1 two, 2 four.
    fn number(&mut self, hint: u32) -> Option<usize> {
        let b = self.take(1 << hint.min(2))?;
        Some(b.iter().rev().fold(0, |v, b| v << 8 | *b as usize))
    }
}

const LIST: u64 = 1 << 63;

impl<'a> File<'a> {
    fn long(&self, at: usize) -> Option<u64> {
        self.data.get(at..at.checked_add(8)?).map(|b| u64::from_le_bytes(b.try_into().unwrap_or_default()))
    }

    fn group(&self, at: u64) -> Option<Group> {
        if at & LIST != 0 {
            return None;
        }
        if at == 0 {
            return Some(Group { at: 0, count: 0 });
        }
        let at = usize::try_from(at).ok()?;
        let count = usize::try_from(self.long(at)?).ok()?;
        (count <= (self.data.len() - at) / 8).then_some(Group { at: at + 8, count })
    }

    fn child(&self, g: Group, i: usize) -> Option<u64> {
        if i < g.count { self.long(g.at + i * 8) } else { None }
    }

    fn inner(&self, g: Group, i: usize) -> Option<Group> {
        self.group(self.child(g, i)?)
    }

    /// The bytes of one that is no group.
    fn bytes(&self, g: Group, i: usize) -> Option<&'a [u8]> {
        let at = self.child(g, i)?;
        if at & LIST == 0 {
            return None;
        }
        let at = usize::try_from(at & !LIST).ok()?;
        if at == 0 {
            return Some(&[]);
        }
        let n = usize::try_from(self.long(at)?).ok()?;
        self.data.get(at + 8..(at + 8).checked_add(n)?)
    }

    fn note(&self, w: &mut Words<'a>, which: usize, hint: u32) -> Option<&'a [u8]> {
        if which == 0xff {
            let n = w.number(hint)?;
            return w.take(n);
        }
        Some(self.notes.get(which).copied().unwrap_or_default())
    }

    /// The objects below one: name, notes, block.
    fn objects(&self, g: Group) -> Vec<(&'a [u8], Group)> {
        let mut out = Vec::new();
        let Some(list) = g.count.checked_sub(1).and_then(|last| self.bytes(g, last)) else { return out };
        // (behind the list stand two check sums)
        let mut w = Words(&list[..list.len().saturating_sub(32)]);
        let mut one = |i: usize| {
            let n = w.number(2)?;
            w.take(n)?;
            let which = w.number(0)?;
            let notes = self.note(&mut w, which, 2)?;
            out.push((notes, self.inner(g, i)?));
            Some(())
        };
        let mut i = 1;
        while one(i).is_some() {
            i += 1;
        }
        out
    }

    fn properties(&self, g: Group) -> Vec<Property<'a>> {
        let mut out = Vec::new();
        let Some(list) = g.count.checked_sub(1).and_then(|last| self.bytes(g, last)) else { return out };
        let mut w = Words(list);
        let mut one = |i: usize| {
            let info = w.number(2)? as u32;
            let (what, hint) = (info & 3, info >> 2 & 3);
            if what != 0 {
                w.number(hint)?;
                if info & 0x200 != 0 {
                    w.number(hint)?;
                    w.number(hint)?;
                }
                if info & 0x100 != 0 {
                    w.number(hint)?;
                }
            }
            let n = w.number(hint)?;
            let name = w.take(n)?;
            let notes = self.note(&mut w, (info >> 20 & 0xff) as usize, hint)?;
            out.push(Property { name, notes, what, pod: info >> 4 & 15, each: (info >> 12 & 0xff) as usize, group: self.inner(g, i)? });
            Some(())
        };
        let mut i = 0;
        while one(i).is_some() {
            i += 1;
        }
        out
    }

    /// The first value of a property, without the check sum in front of it.
    fn first(&self, p: &Property) -> Option<&'a [u8]> {
        // (a list has the numbers of its rows beside each value)
        let b = self.bytes(p.group, 0)?;
        if p.what == 0 { None } else if b.is_empty() { Some(b) } else { b.get(16..) }
    }

    fn floats(&self, p: &Property) -> Option<Vec<f32>> {
        let b = self.first(p)?;
        Some(match p.pod {
            10 => b.par_chunks_exact(4).with_min_len(1 << 14).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            11 => b.par_chunks_exact(8).with_min_len(1 << 14).map(|b| f64::from_le_bytes(b.try_into().unwrap_or_default()) as f32).collect(),
            9 => b.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect(),
            1 => b.iter().map(|b| *b as f32 / 255.0).collect(),
            _ => return None,
        })
    }

    fn whole(&self, p: &Property) -> Option<Vec<i32>> {
        let b = self.first(p).filter(|_| matches!(p.pod, 5 | 6))?;
        Some(b.par_chunks_exact(4).with_min_len(1 << 14).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// Where an object stands, from what is above it; and whether what is above it counts.
    fn place(&self, xform: Group) -> (Place, bool) {
        let all = self.properties(xform);
        let find = |n: &[u8]| all.iter().find(|p| p.name == n);
        let inherits = find(b".inherits").and_then(|p| self.first(p)).is_none_or(|b| b.first() != Some(&0));
        let (Some(ops), Some(values)) = (find(b".ops").and_then(|p| self.first(p)), find(b".vals").and_then(|p| self.floats(p))) else { return (HERE, inherits) };
        let mut left = &values[..];
        let mut place = HERE;
        for op in ops {
            let n = match op >> 4 {
                0 | 1 => 3,
                2 => 4,
                3 => 16,
                _ => 1,
            };
            let Some((v, rest)) = left.split_at_checked(n) else { break };
            left = rest;
            let own = match op >> 4 {
                0 => scaled([v[0], v[1], v[2]]),
                1 => moved([v[0], v[1], v[2]]),
                2 => turned_around([v[0], v[1], v[2]], v[3]),
                3 => std::array::from_fn(|r| std::array::from_fn(|k| v[r * 4 + k])),
                4 => turned_around([1.0, 0.0, 0.0], v[0]),
                5 => turned_around([0.0, 1.0, 0.0], v[0]),
                6 => turned_around([0.0, 0.0, 1.0], v[0]),
                _ => HERE,
            };
            // (the last one is done first)
            place = both(&own, &place);
        }
        (place, inherits)
    }

    /// Colours or picture places: a list of them, or one with a list beside it that says which each corner has.
    fn spread(&self, p: &Property, points: usize, faces: usize, corners: usize) -> Option<(Vec<f32>, Vec<i32>, usize, Per)> {
        let of = |notes: &[u8]| {
            let scope = notes.split(|b| *b == b';').find_map(|n| n.strip_prefix(b"geoScope="))?;
            Some(match scope {
                b"con" => Per::Body,
                b"uni" => Per::Face,
                b"vtx" | b"var" => Per::Point,
                _ => Per::Corner,
            })
        };
        let (all, order, each) = if p.what == 0 {
            let inside = self.properties(p.group);
            let values = inside.iter().find(|p| p.name == b".vals")?;
            (self.floats(values)?, inside.iter().find(|p| p.name == b".indices").and_then(|p| self.whole(p)).unwrap_or_default(), values.each)
        } else {
            (self.floats(p)?, Vec::new(), p.each)
        };
        // (when it is not said, by how many there are)
        let n = if order.is_empty() { all.len() / each.max(1) } else { order.len() };
        let guess = if n == corners { Per::Corner } else if n == points { Per::Point } else if n == faces { Per::Face } else { Per::Body };
        Some((all, order, each, of(p.notes).unwrap_or(guess)))
    }

    fn mesh(&self, geom: Group, place: &Place, canvas: &mut Canvas) -> Result<(), Error> {
        let all = self.properties(geom);
        let find = |n: &[u8]| all.iter().find(|p| p.name == n);
        let (Some(points), Some(counts), Some(corners)) = (find(b"P"), find(b".faceCounts"), find(b".faceIndices")) else { return Ok(()) };
        let points = self.first(points).filter(|_| points.pod == 10 && points.each == 3).map(points_of);
        let (Some(points), Some(counts), Some(corners)) = (points, self.whole(counts), self.whole(corners)) else { return Ok(()) };
        let mut colours = None;
        if let Some(more) = find(b".arbGeomParams") {
            for p in self.properties(more.group) {
                let light = p.notes.windows(18).any(|w| w.starts_with(b"interpretation=rgb"));
                if light && let Some((v, order, each @ (3 | 4), per)) = self.spread(&p, points.len(), counts.len(), corners.len()) {
                    // (some programs write these as they are seen, others by the amount of light: Alembic says the latter)
                    colours = Some(Spread { all: v.chunks_exact(each).map(|c| seen([c[0], c[1], c[2]])).collect(), order, per });
                    break;
                }
            }
        }
        Cage { points: &points, counts: &counts, corners: &corners, looks: &[Look::NONE], which: &[], colours, uv: None }.lay(place, canvas, self.near)
    }
}

fn points_of(b: &[u8]) -> Vec<[f32; 3]> {
    b.par_chunks_exact(12).with_min_len(1 << 14).map(|b| std::array::from_fn(|k| f32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]))).collect()
}

/// A number of sixteen bits with a point in it.
pub fn half(v: u16) -> f32 {
    let (sign, up, part) = ((v as u32 >> 15) << 31, v >> 10 & 31, v as u32 & 1023);
    match up {
        0 => f32::from_bits(sign | (part as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | part << 13),
        _ => f32::from_bits(sign | (up as u32 + 112) << 23 | part << 13),
    }
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    if !is_abc_head(data) {
        return Err(Error::Unsupported);
    }
    let mut file = File { data, near, notes: vec![&[]] };
    let root = file.long(8).and_then(|at| file.group(at)).ok_or(Error::Empty)?;
    if let Some(list) = file.bytes(root, 5) {
        let mut w = Words(list);
        while let Some(note) = w.number(0).and_then(|n| w.take(n)) {
            file.notes.push(note);
        }
    }
    let top = file.inner(root, 2).ok_or(Error::Empty)?;
    let mut canvas = Canvas::new(max, near.cancel);
    let mut to_do: Vec<(Group, Place)> = file.objects(top).into_iter().rev().map(|(notes, g)| walk(&file, notes, g, &HERE, &mut canvas).map(|p| (g, p))).collect::<Result<_, _>>()?;
    // (a file whose objects have each other ends too)
    let mut left = data.len() / 16;
    while let Some((g, above)) = to_do.pop() {
        for (notes, inner) in file.objects(g).into_iter().rev() {
            left = left.checked_sub(1).ok_or(Error::Unsupported)?;
            let place = walk(&file, notes, inner, &above, &mut canvas)?;
            to_do.push((inner, place));
        }
    }
    canvas.finish()
}

/// Draws one object; where it stands is where those below it begin.
fn walk(file: &File, notes: &[u8], g: Group, above: &Place, canvas: &mut Canvas) -> Result<Place, Error> {
    file.near.go_on()?;
    let schema = notes.split(|b| *b == b';').find_map(|n| n.strip_prefix(b"schema=")).unwrap_or_default();
    let Some(own) = file.inner(g, 0) else { return Ok(*above) };
    let inside = |name: &[u8]| file.properties(own).iter().find(|p| p.name == name && p.what == 0).map(|p| p.group);
    if schema.starts_with(b"AbcGeom_Xform") {
        let (place, inherits) = inside(b".xform").map_or((HERE, true), |x| file.place(x));
        return Ok(if inherits { both(&place, above) } else { place });
    }
    if (schema.starts_with(b"AbcGeom_PolyMesh") || schema.starts_with(b"AbcGeom_SubD"))
        && let Some(geom) = inside(b".geom")
    {
        file.mesh(geom, above, canvas)?;
    }
    Ok(*above)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mesh, Up};

    const TWO: &[u8] = include_bytes!("../tests/files/two.abc");

    #[test]
    fn bodies_stand_where_those_above_them_say() {
        assert!(crate::is_mesh("abc", &TWO[..64]) && !crate::is_mesh("abc", b"X:1\nT:A tune\nK:C\n"));
        let m = Mesh::from_bytes("abc", TWO).unwrap();
        // a box of 2 at (5, 0, 1) and on it, turned up, a square of 1 at (0, 0, 3) from there (Blender writes its z as y, its y as -z)
        assert_eq!((m.tris.len(), m.up), (14, Up::Y));
        let has = |p: [f32; 3]| m.tris.iter().flatten().any(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-4));
        for p in [[4.0, 0.0, -1.0], [6.0, 2.0, 1.0], [4.5, 3.5, 0.0], [5.5, 4.5, 0.0]] {
            assert!(has(p), "{p:?}: {:?}", m.tris);
        }
    }

    #[test]
    fn broken_files_are_no_crash() {
        assert!(matches!(Mesh::from_bytes("abc", b"\x89HDF\r\n\x1a\n"), Err(Error::Unsupported)));
        for i in 0..TWO.len() {
            let _ = Mesh::from_bytes("abc", &TWO[..i]);
            let mut other = TWO.to_vec();
            other[i] ^= 0x55;
            let _ = Mesh::from_bytes("abc", &other);
        }
    }

    #[test]
    fn small_numbers_with_a_point() {
        for (bits, v) in [(0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x8000, 0.0), (0x7bff, 65504.0)] {
            assert_eq!(half(bits), v);
        }
        assert!(half(0x7c01).is_nan() && half(0xfc00) == f32::NEG_INFINITY);
    }
}
