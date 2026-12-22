//! OBJ files with colours: materials in a file of their own (MTL) with pictures, or a colour behind each point as scanners write it.
//! (One without either goes through [`crate::parse::obj`], which keeps less and is faster.)

use std::collections::HashMap;

use memchr::memmem;
use rayon::prelude::*;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, rgb_of};
use crate::parse::{lines, number, obj_lines, obj_pieces, point};
use crate::space::{V, numbers};
use crate::{Error, PLAIN};

#[derive(Default)]
struct Material {
    colour: Option<[f32; 3]>,
    picture: Option<String>,
    /// Another picture says where one can see through.
    holes: bool,
    tile: Option<Tile>,
    scale: Option<[f32; 2]>,
    offset: [f32; 2],
}

/// The rest of a line behind its first word, if that is `word`.
fn after<'a>(line: &'a [u8], word: &[u8]) -> Option<&'a [u8]> {
    let rest = line.trim_ascii_start();
    let (first, rest) = rest.split_at_checked(word.len())?;
    (first.eq_ignore_ascii_case(word) && rest.first().is_none_or(u8::is_ascii_whitespace)).then(|| rest.trim_ascii())
}

fn read_materials(data: &[u8], out: &mut HashMap<Vec<u8>, Material>) {
    let mut open: Option<(Vec<u8>, Material)> = None;
    for line in lines(data) {
        if let Some(name) = after(line, b"newmtl") {
            out.extend(open.replace((name.to_vec(), Material::default())));
            continue;
        }
        let Some((_, m)) = &mut open else { continue };
        if let Some(v) = after(line, b"Kd") {
            m.colour = numbers(v).get(..3).map(|c| [c[0], c[1], c[2]]);
        } else if after(line, b"map_d").is_some() {
            m.holes = true;
        } else if let Some(v) = after(line, b"map_Kd") {
            m.read_picture(v);
        }
    }
    out.extend(open);
}

impl Material {
    /// `[-option values]... name`, where the name may have spaces in it.
    fn read_picture(&mut self, line: &[u8]) {
        let mut rest = line;
        while rest.first() == Some(&b'-') {
            let (option, mut more) = rest.split_at(rest.iter().position(u8::is_ascii_whitespace).unwrap_or(rest.len()));
            let mut take = |most: usize| {
                let mut out = Vec::new();
                while let Some((v, r)) = number(more).filter(|_| out.len() < most) {
                    out.push(v);
                    more = r;
                }
                out
            };
            match option {
                b"-s" => self.scale = take(3).get(..2).map(|v| [v[0], v[1]]),
                b"-o" => self.offset = take(3).get(..2).map_or([0.0; 2], |v| [v[0], v[1]]),
                b"-t" => _ = take(3),
                b"-mm" => _ = take(2),
                b"-bm" | b"-boost" | b"-texres" => _ = take(1),
                // the others have one word: on, off, a channel
                _ => {
                    let word = more.trim_ascii_start();
                    let end = word.iter().position(u8::is_ascii_whitespace).unwrap_or(word.len());
                    if option == b"-clamp" && &word[..end] == b"on" {
                        self.tile = Some(Tile::Clamp);
                    }
                    more = &word[end..];
                }
            }
            rest = more.trim_ascii_start();
        }
        self.picture = (!rest.is_empty()).then(|| String::from_utf8_lossy(rest).into_owned());
    }
}

/// A corner's point and place on the picture. A negative number counts back from those read so far; a piece knows only its own, so it
/// is kept relative to the piece's first (`true`) until all are counted.
type Corner = [(i64, bool); 2];
const NONE: (i64, bool) = (-1, false);

#[derive(Default)]
struct Piece<'a> {
    points: Vec<V>,
    colours: Vec<u32>,
    uv: Vec<[f32; 2]>,
    corners: Vec<Corner>,
    /// How many corners each face has.
    faces: Vec<u32>,
    /// From which face on another material is used.
    materials: Vec<(usize, &'a [u8])>,
}

fn piece<'a>(data: &'a [u8], coloured: bool) -> Piece<'a> {
    let mut out = Piece::default();
    for line in obj_lines(data) {
        match line {
            [b'v', b' ' | b'\t', at @ ..] => {
                out.points.push(point(at).unwrap_or([f32::NAN; 3]));
                if coloured {
                    // x y z r g b, or x y z w r g b
                    let v = numbers(at);
                    let c = v.len().checked_sub(3).filter(|n| *n >= 3).map(|n| [v[n], v[n + 1], v[n + 2]]);
                    out.colours.push(c.map_or(PLAIN, |c| rgb_of(if c.iter().any(|v| *v > 1.0) { c.map(|v| v / 255.0) } else { c })));
                }
            }
            [b'v', b't', b' ' | b'\t', at @ ..] => {
                let u = number(at);
                out.uv.push([u.map_or(0.0, |u| u.0), u.and_then(|u| number(u.1)).map_or(0.0, |v| v.0)]);
            }
            [b'f', b' ' | b'\t', at @ ..] | [b'f', b'o', b' ' | b'\t', at @ ..] => face(at, &mut out),
            [b'u', b's', b'e', b'm', b't', b'l', at @ ..] => out.materials.push((out.faces.len(), at.trim_ascii())),
            _ => {}
        }
    }
    out
}

fn face(line: &[u8], out: &mut Piece) {
    let from = out.corners.len();
    for word in line.split(|b| b.is_ascii_whitespace() || *b == b'\\').filter(|w| !w.is_empty()) {
        if word[0] == b'#' {
            break;
        }
        let mut parts = word.split(|b| *b == b'/').map(|p| std::str::from_utf8(p).ok()?.parse::<i64>().ok().filter(|n| *n != 0));
        let place = |n: Option<i64>, so_far: usize| n.map(|n| if n < 0 { (so_far as i64 + n, true) } else { (n - 1, false) });
        let Some(p) = place(parts.next().flatten(), out.points.len()) else {
            out.corners.truncate(from);
            return;
        };
        out.corners.push([p, place(parts.next().flatten(), out.uv.len()).unwrap_or(NONE)]);
    }
    let n = out.corners.len() - from;
    if n < 3 {
        out.corners.truncate(from);
    } else {
        out.faces.push(n as u32);
    }
}

/// `None` when the file has no colours.
pub fn read(data: &[u8], near: &Near, max: u64) -> Option<Result<Found, Error>> {
    let coloured = obj_lines(data).find_map(|l| after(l, b"v")).is_some_and(|v| numbers(v).len() >= 6);
    let mut materials = HashMap::new();
    // (it stands before the first face that uses it; a file has one, or a few)
    let named = memmem::find(data, b"usemtl").map_or(&[][..], |to| &data[..to]);
    for at in memmem::find_iter(named, b"mtllib").take(64) {
        let Some(line) = lines(&named[at..]).next().and_then(|l| after(l, b"mtllib")) else { continue };
        // one name with spaces in it, or several names
        let whole = String::from_utf8_lossy(line);
        let mut read = |name: &str| near.read(name).map(|d| read_materials(&d, &mut materials)).is_some();
        if !read(&whole) && whole.contains(char::is_whitespace) {
            whole.split_whitespace().for_each(|n| _ = read(n));
        }
    }
    (coloured || !materials.is_empty()).then(|| build(data, near, max, coloured, &materials))
}

fn build(data: &[u8], near: &Near, max: u64, coloured: bool, materials: &HashMap<Vec<u8>, Material>) -> Result<Found, Error> {
    let cancel = near.cancel;
    let parts: Vec<Piece> = obj_pieces(data).into_par_iter().map(|p| if crate::going(cancel).is_err() { Piece::default() } else { piece(p, coloured) }).collect();
    near.go_on()?;
    let (mut points, mut colours, mut uv, mut first) = (Vec::new(), Vec::new(), Vec::new(), Vec::with_capacity(parts.len()));
    for p in &parts {
        near.go_on()?;
        first.push([points.len() as i64, uv.len() as i64]);
        points.extend_from_slice(&p.points);
        colours.extend_from_slice(&p.colours);
        uv.extend_from_slice(&p.uv);
    }
    let mut canvas = Canvas::new(max, cancel);
    let mut skins: HashMap<&[u8], (u32, Option<Picture>, [f32; 2], [f32; 2])> = HashMap::new();
    let mut skin_of = |name| -> (u32, Option<Picture>, [f32; 2], [f32; 2]) {
        let make = || {
            let Some(m) = materials.get(name) else { return (PLAIN, None, [1.0; 2], [0.0; 2]) };
            let image = m.picture.as_deref().and_then(|n: &str| near.picture(&n.replace('\\', "/")));
            let tile = [m.tile.unwrap_or(Tile::Wrap); 2];
            let picture = image.map(|image| Picture { image, tile, holes: m.holes });
            (m.colour.map_or(PLAIN, rgb_of), picture, m.scale.unwrap_or([1.0; 2]), m.offset)
        };
        skins.entry(name).or_insert_with(make).clone()
    };
    let mut now = (PLAIN, None, [1.0; 2], [0.0; 2]);
    let (mut at, mut corner_colours, mut corner_uv) = (Vec::new(), Vec::new(), Vec::new());
    for (p, first) in parts.into_iter().zip(first) {
        let mut corners = p.corners.as_slice();
        let mut changes = p.materials.iter().peekable();
        for (i, &n) in p.faces.iter().enumerate() {
            while let Some((_, name)) = changes.next_if(|(from, _)| *from <= i) {
                now = skin_of(name);
            }
            let (these, rest) = corners.split_at(n as usize);
            corners = rest;
            let place = |c: &Corner, k: usize| usize::try_from(c[k].0 + if c[k].1 { first[k] } else { 0 }).ok();
            (at.clear(), corner_colours.clear(), corner_uv.clear());
            at.extend(these.iter().filter_map(|c| points.get(place(c, 0)?).copied()));
            if at.len() != these.len() {
                continue;
            }
            let mut skin = Skin::plain(now.0);
            if let Some(picture) = &now.1 {
                corner_uv.extend(these.iter().filter_map(|c| uv.get(place(c, 1)?)).map(|v| -> [f32; 2] { std::array::from_fn(|k| v[k] * now.2[k] + now.3[k]) }));
                if corner_uv.len() == these.len() {
                    // (the colour beside a picture is black in as many files as it is white: the picture alone is what was meant)
                    skin = Skin { picture: Some((picture, &corner_uv)), ..Skin::plain(PLAIN) };
                }
            } else if coloured {
                corner_colours.extend(these.iter().filter_map(|c| colours.get(place(c, 0)?).copied()));
                skin = Skin { corners: Some(&corner_colours), ..Skin::plain(PLAIN) };
            }
            canvas.face(&at, skin)?;
        }
        // (one that begins behind the piece's last face is for the next piece)
        if let Some((_, name)) = changes.last() {
            now = skin_of(name);
        }
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_in(dir: Option<&std::path::Path>, text: &str) -> Option<Found> {
        read(text.as_bytes(), &Near::new(dir, &std::sync::atomic::AtomicBool::new(false), u64::MAX), u64::MAX).map(|f| f.unwrap())
    }

    #[test]
    fn materials_and_colours_of_points() {
        let dir = std::env::temp_dir().join(format!("rf-mesh-obj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("two of them.mtl"), "newmtl red\nKd 1 0 0\nnewmtl half blue\r\n\tKd 0 0 0.5\r\nmap_Kd -s 2 2 1 -clamp on not there.png\n").unwrap();
        let text = "mtllib two of them.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nusemtl red\nf 1/1 2/2 3/3\nusemtl half blue\nf -3 -2 -1\nusemtl none\nf 1 2 3\n";
        let f = read_in(Some(&dir), text).unwrap();
        assert_eq!((f.1.as_slice(), f.2), ([PLAIN, 0xFF0000, 0x000080, PLAIN].as_slice(), 4));
        // no materials beside it, no colours
        assert!(read_in(None, text).is_none());
        let points = "v 0 0 0 0 1 0\nv 1 0 0 0 1 0\nv 0 1 0 0 1 0\nf 1 2 3\nf 1 2 7\n";
        assert_eq!(read_in(None, points).unwrap().1, [0x00FF00]);
        // a file of several pieces: what counts back, and the material, go over the seams
        let mut long = "mtllib two of them.mtl\nusemtl red\n".to_string();
        (0..60_000).for_each(|i| long += &format!("v {i} 0 0\nv {i} 1 0\nv {i} 0 1\nf -3 -2 -1\n"));
        let f = read_in(Some(&dir), &long).unwrap();
        assert!(f.2 == 60_000 && f.1.iter().all(|c| *c == 0xFF0000) && f.0.iter().enumerate().all(|(i, t)| t[0] == [i as f32, 0.0, 0.0] && t[2][2] == 1.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_options_before_a_pictures_name() {
        let mut m = Material::default();
        m.read_picture(b"-blendu on -s 2 3 -o 0.5 -mm 0 1 maps/old wood.png");
        assert_eq!((m.picture.as_deref(), m.scale), (Some("maps/old wood.png"), Some([2.0, 3.0])));
        m.read_picture(b"-clamp on");
        assert!(m.picture.is_none() && m.tile == Some(Tile::Clamp));
    }
}
