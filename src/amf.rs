//! AMF to triangles: the format that was meant to follow STL in 3D printing. XML with the numbers as text between the tags, plain or
//! in a zip.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};

use memchr::memmem;

use crate::near::Near;
use crate::paint::{Canvas, Found, Skin, rgb_of};
use crate::parse::number;
use crate::space::{Place, V, both, moved, put, turned_around};
use crate::three_mf::{Tag, broken, tags};
use crate::{Error, PLAIN};

const MAX_PLACED: usize = 200_000;
const MAX_DEPTH: usize = 32;

pub fn is_amf_head(head: &[u8]) -> bool {
    head.starts_with(b"PK\x03\x04") || memmem::find(head, b"<amf").is_some()
}

/// Of a colour's four parts those that are plain numbers. (The format also allows a formula of the place: that part is left out.)
#[derive(Clone, Copy, Default)]
struct Colour([Option<f32>; 3]);

impl Colour {
    fn take(&mut self, t: &Tag) {
        let k = match t.name {
            b"r" => 0,
            b"g" => 1,
            b"b" => 2,
            _ => return,
        };
        self.0[k] = value(t);
    }

    fn rgb(self) -> u32 {
        match self.0 {
            [Some(r), Some(g), Some(b)] => rgb_of([r, g, b]),
            _ => PLAIN,
        }
    }
}

fn value(t: &Tag) -> Option<f32> {
    number(t.text()).map(|(v, _)| v)
}

fn whole(t: &Tag) -> u32 {
    std::str::from_utf8(t.text().trim_ascii()).ok().and_then(|s| s.parse().ok()).unwrap_or(u32::MAX)
}

#[derive(Default)]
struct Object {
    points: Vec<V>,
    /// Each point's colour, or [`PLAIN`].
    colours: Vec<u32>,
    /// The corners, and the triangle's own colour.
    tris: Vec<([u32; 3], u32)>,
    /// The colour of what has none.
    colour: u32,
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    if !data.starts_with(b"PK\x03\x04") {
        return build(data, near, max);
    }
    let mut zip = zip::ZipArchive::new(Cursor::new(data)).map_err(broken)?;
    let at = (0..zip.len()).find(|&i| zip.name_for_index(i).is_some_and(|n| n.is_ok_and(|n| n.to_ascii_lowercase().ends_with(".amf"))));
    let mut file = zip.by_index(at.unwrap_or(0)).map_err(broken)?;
    let mut out = Vec::new();
    loop {
        // (what the zip says of the size is not believed: the bytes are counted as they come)
        let n = (&mut file).take(1 << 20).read_to_end(&mut out)?;
        near.take(n)?;
        if n == 0 {
            return build(&out, near, max);
        }
    }
}

/// The materials' colours. They usually stand behind the objects that use them, so they are looked for first.
fn materials(data: &[u8]) -> HashMap<&[u8], u32> {
    let mut out = HashMap::new();
    for at in memmem::find_iter(data, b"<material") {
        let mut id = None;
        let mut colour = Colour::default();
        for t in tags(&data[at..]) {
            match t.name {
                b"material" if t.closes => break,
                b"material" if id.is_some() => break,
                b"material" => id = t.get(b"id"),
                // (a mix of others has their colours in it, not its own)
                b"object" | b"constellation" | b"composite" => break,
                _ if !t.closes => colour.take(&t),
                _ => {}
            }
        }
        if let Some(id) = id {
            out.insert(id, colour.rgb());
        }
    }
    out
}

/// What one group puts where.
type Group<'a> = Vec<(&'a [u8], Place)>;

fn build(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let materials = materials(data);
    let mut objects: HashMap<&[u8], Object> = HashMap::new();
    let mut order: Vec<&[u8]> = Vec::new();
    let mut groups: HashMap<&[u8], Group> = HashMap::new();
    let mut object = Object { colour: PLAIN, ..Object::default() };
    let (mut id, mut group): (&[u8], Option<(&[u8], Group)>) = (b"", None);
    let (mut point, mut corners) = ([f32::NAN; 3], [u32::MAX; 3]);
    // the colour that is open, and what the things around it have: the volume, the triangle, the point
    let mut colour = Colour::default();
    let (mut volume, mut own, mut in_volume, mut in_triangle, mut in_point) = (PLAIN, PLAIN, false, false, false);
    let mut instance: (&[u8], V, V) = (b"", [0.0; 3], [0.0; 3]);
    for (i, t) in tags(data).enumerate() {
        if i % 4096 == 0 {
            near.go_on()?;
        }
        match (t.name, t.closes) {
            (b"object", false) => {
                id = t.get(b"id").unwrap_or_default();
                object = Object { colour: PLAIN, ..Object::default() };
            }
            (b"object", true) => {
                order.push(id);
                objects.insert(id, std::mem::take(&mut object));
            }
            (b"vertex", false) => (point, own, in_point) = ([f32::NAN; 3], PLAIN, true),
            (b"vertex", true) => {
                object.points.push(point);
                object.colours.push(own);
                in_point = false;
            }
            (b"x", false) if in_point => point[0] = value(&t).unwrap_or(f32::NAN),
            (b"y", false) if in_point => point[1] = value(&t).unwrap_or(f32::NAN),
            (b"z", false) if in_point => point[2] = value(&t).unwrap_or(f32::NAN),
            (b"volume", false) => {
                volume = t.get(b"materialid").and_then(|m| materials.get(m)).copied().unwrap_or(PLAIN);
                in_volume = true;
            }
            (b"volume", true) => in_volume = false,
            (b"triangle", false) => (corners, own, in_triangle) = ([u32::MAX; 3], PLAIN, true),
            (b"triangle", true) => {
                object.tris.push((corners, if own == PLAIN { volume } else { own }));
                in_triangle = false;
            }
            (b"v1", false) if in_triangle => corners[0] = whole(&t),
            (b"v2", false) if in_triangle => corners[1] = whole(&t),
            (b"v3", false) if in_triangle => corners[2] = whole(&t),
            (b"color", false) => colour = Colour::default(),
            (b"color", true) => {
                let c = colour.rgb();
                match (in_triangle || in_point, in_volume) {
                    (true, _) => own = c,
                    (_, true) => volume = c,
                    _ => object.colour = c,
                }
            }
            (b"constellation", false) => group = Some((t.get(b"id").unwrap_or_default(), Vec::new())),
            (b"constellation", true) => {
                if let Some((id, g)) = group.take() {
                    groups.insert(id, g);
                }
            }
            (b"instance", false) => instance = (t.get(b"objectid").unwrap_or_default(), [0.0; 3], [0.0; 3]),
            (b"instance", true) => {
                let (of, by, turn) = instance;
                let turned = both(&both(&turned_around([1.0, 0.0, 0.0], turn[0]), &turned_around([0.0, 1.0, 0.0], turn[1])), &turned_around([0.0, 0.0, 1.0], turn[2]));
                if let Some((_, g)) = &mut group {
                    g.push((of, both(&turned, &moved(by))));
                }
            }
            (b"deltax", false) => instance.1[0] = value(&t).unwrap_or(0.0),
            (b"deltay", false) => instance.1[1] = value(&t).unwrap_or(0.0),
            (b"deltaz", false) => instance.1[2] = value(&t).unwrap_or(0.0),
            (b"rx", false) => instance.2[0] = value(&t).unwrap_or(0.0),
            (b"ry", false) => instance.2[1] = value(&t).unwrap_or(0.0),
            (b"rz", false) => instance.2[2] = value(&t).unwrap_or(0.0),
            (_, false) => colour.take(&t),
            _ => {}
        }
    }
    // what no group places stands where it is
    let placed: HashSet<&[u8]> = groups.values().flatten().map(|(of, _)| *of).collect();
    let free = |id: &&[u8]| !placed.contains(id);
    let mut to_do: Vec<(&[u8], Place, usize)> = order.into_iter().chain(groups.keys().copied()).filter(free).map(|id| (id, crate::space::HERE, 0)).collect();
    let mut canvas = Canvas::new(max, near.cancel);
    let mut done = 0;
    while let Some((id, place, deep)) = to_do.pop() {
        done += 1;
        if done > MAX_PLACED || deep > MAX_DEPTH {
            return Err(Error::TooBig);
        }
        if let Some(g) = groups.get(id) {
            to_do.extend(g.iter().map(|(of, p)| (*of, both(p, &place), deep + 1)));
            continue;
        }
        let Some(o) = objects.get(id) else { continue };
        for (corners, own) in &o.tris {
            near.go_on()?;
            let [Some(a), Some(b), Some(c)] = corners.map(|i| o.points.get(i as usize)) else { continue };
            let mut corner_colours = corners.map(|i| o.colours[i as usize]);
            // (the triangle's own colour comes before those of its points, and they before the object's)
            let several = *own == PLAIN && corner_colours.iter().any(|c| *c != PLAIN);
            corner_colours.iter_mut().filter(|c| **c == PLAIN).for_each(|c| *c = o.colour);
            let skin = Skin { corners: several.then_some(&corner_colours), ..Skin::plain(if several { PLAIN } else if *own == PLAIN { o.colour } else { *own }) };
            canvas.face(&[*a, *b, *c].map(|p| put(&place, p)), skin)?;
        }
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicBool;

    fn amf(data: &[u8]) -> Result<Found, Error> {
        read(data, &Near::new(None, &AtomicBool::new(false), 1 << 20), u64::MAX)
    }

    const POINTS: &str = "<vertices><vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex><vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex><vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex></vertices>";
    const TRI: &str = "<triangle><v1>0</v1><v2>1</v2><v3>2</v3></triangle>";

    #[test]
    fn colours_from_the_triangle_the_volume_and_the_object() {
        let own = "<triangle><color><r>0</r><g>1</g><b>0</b></color><v1>0</v1><v2>1</v2><v3>2</v3></triangle>";
        let text = format!(
            "<?xml version=\"1.0\"?><amf unit=\"millimeter\"><object id=\"1\"><color><r>1</r><g>1</g><b>0</b></color><mesh>{POINTS}<volume materialid=\"7\">{TRI}{own}</volume><volume>{TRI}</volume></mesh></object><material id=\"7\"><metadata type=\"Name\">red</metadata><color><r>1</r><g>0</g><b>0</b><a>1</a></color></material></amf>"
        );
        assert_eq!(amf(text.as_bytes()).unwrap().1, [0xFF0000, 0x00FF00, 0xFFFF00]);
        // the same in a zip
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("a.amf", zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(text.as_bytes()).unwrap();
        assert_eq!(amf(&zip.finish().unwrap().into_inner()).unwrap().2, 3);
    }

    #[test]
    fn a_group_turns_and_moves_and_one_in_itself_ends() {
        let object = format!("<object id=\"1\"><mesh>{POINTS}<volume>{TRI}</volume></mesh></object>");
        let f = amf(format!("<amf>{object}<constellation id=\"2\"><instance objectid=\"1\"><deltax>10</deltax><rz>90</rz></instance><instance objectid=\"1\"/></constellation></amf>").as_bytes()).unwrap();
        // (`<instance/>` with nothing in it does not close, and places nothing)
        assert_eq!(f.2, 1);
        assert!((f.0[0][1][0] - 10.0).abs() < 1e-5 && (f.0[0][1][1] - 1.0).abs() < 1e-5, "{:?}", f.0);
        let looped = "<constellation id=\"2\"><instance objectid=\"3\"></instance></constellation><constellation id=\"3\"><instance objectid=\"3\"></instance></constellation><constellation id=\"4\"><instance objectid=\"3\"></instance></constellation>";
        assert!(matches!(amf(format!("<amf>{object}{looped}</amf>").as_bytes()), Err(Error::TooBig)));
    }
}
