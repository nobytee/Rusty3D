//! COLLADA (DAE) to triangles: XML in which everything has a name and points at other things by it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use roxmltree::{Document, Node};

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, rgb_of};
use crate::parse::listed;
use crate::raster::Up;
use crate::space::{HERE, Place, both, moved, numbers, put, scaled, turned_around};
use crate::three_mf::broken;
use crate::{Error, PLAIN};

const MAX_PLACED: usize = 200_000;
const MAX_DEPTH: usize = 64;

pub fn is_dae_head(head: &[u8]) -> bool {
    memchr::memmem::find(head, b"<COLLADA").is_some()
}

type N<'a> = Node<'a, 'a>;

fn child<'a>(n: N<'a>, name: &str) -> Option<N<'a>> {
    n.children().find(|c| c.tag_name().name() == name)
}

fn children<'a>(n: N<'a>, name: &'static str) -> impl Iterator<Item = N<'a>> {
    n.children().filter(move |c| c.tag_name().name() == name)
}

/// Down through several names.
fn path<'a>(n: N<'a>, names: &[&str]) -> Option<N<'a>> {
    names.iter().try_fold(n, |n, name| child(n, name))
}

fn floats(n: N) -> Vec<f32> {
    numbers(n.text().unwrap_or_default().as_bytes())
}

fn whole(n: Option<N>, near: &Near) -> Result<Vec<usize>, Error> {
    let words = |t: &[u8]| t.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty()).map(|w| std::str::from_utf8(w).ok().and_then(|w| w.parse().ok()).unwrap_or(usize::MAX)).collect();
    let all = listed(n.and_then(|n| n.text()).unwrap_or_default().as_bytes(), |b| b.is_ascii_whitespace(), words, near.cancel);
    near.go_on().map(|_| all)
}

/// A list of numbers and how many belong together.
struct Source {
    each: usize,
    all: Vec<f32>,
}

impl Source {
    fn at<const K: usize>(&self, i: usize) -> Option<[f32; K]> {
        self.all.get(i.checked_mul(self.each)?..)?.first_chunk().filter(|_| K <= self.each).copied()
    }
}

struct Material {
    colour: u32,
    picture: Option<Picture>,
}

struct Doc<'a> {
    ids: HashMap<&'a str, N<'a>>,
    near: &'a Near<'a>,
    sources: RefCell<HashMap<&'a str, Option<Rc<Source>>>>,
    materials: RefCell<HashMap<&'a str, Rc<Material>>>,
}

impl<'a> Doc<'a> {
    fn named(&self, n: N<'a>, attribute: &str) -> Option<N<'a>> {
        self.ids.get(n.attribute(attribute)?.trim_start_matches('#')).copied()
    }

    fn source(&self, input: N<'a>) -> Result<Option<Rc<Source>>, Error> {
        let Some(id) = input.attribute("source").map(|s| s.trim_start_matches('#')) else { return Ok(None) };
        if let Some(s) = self.sources.borrow().get(id) {
            return Ok(s.clone());
        }
        let read = || {
            let n = *self.ids.get(id)?;
            let accessor = path(n, &["technique_common", "accessor"]);
            let each = accessor.and_then(|a| a.attribute("stride")?.parse().ok()).unwrap_or(if accessor.is_some() { 1 } else { 3 });
            let from = accessor.and_then(|a| a.attribute("offset")?.parse().ok()).unwrap_or(0);
            let text = child(n, "float_array")?.text().unwrap_or_default();
            let mut all: Vec<f32> = listed(text.as_bytes(), |b| b.is_ascii_whitespace(), numbers, self.near.cancel);
            if from > 0 {
                all.drain(..from.min(all.len()));
            }
            Some(Rc::new(Source { each, all }))
        };
        let s = read();
        self.near.take(s.as_ref().map_or(0, |s| s.all.len() * 4))?;
        self.sources.borrow_mut().insert(id, s.clone());
        Ok(s)
    }

    fn material(&self, id: &'a str) -> Rc<Material> {
        if let Some(m) = self.materials.borrow().get(id) {
            return m.clone();
        }
        let m = Rc::new(self.read_material(id).unwrap_or(Material { colour: PLAIN, picture: None }));
        self.materials.borrow_mut().insert(id, m.clone());
        m
    }

    fn read_material(&self, id: &str) -> Option<Material> {
        let effect = self.named(child(*self.ids.get(id)?, "instance_effect")?, "url")?;
        let profile = child(effect, "profile_COMMON")?;
        let shade = child(profile, "technique")?.children().find(|c| matches!(c.tag_name().name(), "phong" | "lambert" | "blinn" | "constant"))?;
        let colour = |of: &str| path(shade, &[of, "color"]).map(floats).filter(|c| c.len() >= 3).map(|c| rgb_of([c[0], c[1], c[2]]));
        let texture = path(shade, &["diffuse", "texture"]).or_else(|| path(shade, &["emission", "texture"]));
        let picture = texture.and_then(|t| {
            let name = t.attribute("texture")?;
            // the picture is named through a sampler and a surface, or (by some programs) at once
            let param = |sid: &str| children(profile, "newparam").chain(children(effect, "newparam")).find(|p| p.attribute("sid") == Some(sid));
            let sampler = param(name).and_then(|p| child(p, "sampler2D"));
            let surface = sampler.and_then(|s| child(s, "source")).and_then(|s| param(s.text()?.trim())).and_then(|p| path(p, &["surface", "init_from"]));
            let direct = sampler.and_then(|s| child(s, "instance_image")).and_then(|i| self.named(i, "url"));
            let image = direct.or_else(|| self.ids.get(surface.and_then(|s| s.text()).map_or(name, str::trim)).copied())?;
            let from = child(image, "init_from")?;
            let file = child(from, "ref").unwrap_or(from).text()?;
            let tile = ["wrap_s", "wrap_t"].map(|w| match sampler.and_then(|s| child(s, w)?.text()) {
                Some("CLAMP" | "BORDER") => Tile::Clamp,
                Some("MIRROR") => Tile::Mirror,
                _ => Tile::Wrap,
            });
            Some(Picture { image: self.near.picture(file.trim())?, tile, holes: path(shade, &["transparent", "texture"]).is_some() })
        });
        // (what only shines by itself has its colour there)
        let own = colour("diffuse").filter(|c| *c != 0).or_else(|| colour("emission").filter(|c| *c != 0)).or_else(|| colour("diffuse"));
        Some(Material { colour: own.unwrap_or(PLAIN), picture })
    }

    fn geometry(&self, geometry: N<'a>, instance: N<'a>, place: &Place, canvas: &mut Canvas) -> Result<(), Error> {
        let Some(mesh) = child(geometry, "mesh") else { return Ok(()) };
        let bound: HashMap<&str, &str> = path(instance, &["bind_material", "technique_common"])
            .into_iter()
            .flat_map(|t| children(t, "instance_material"))
            .filter_map(|m| Some((m.attribute("symbol")?, m.attribute("target")?.trim_start_matches('#'))))
            .collect();
        for part in mesh.children().filter(|c| c.is_element()) {
            let kind = part.tag_name().name();
            if !matches!(kind, "triangles" | "polylist" | "polygons" | "tristrips" | "trifans") {
                continue;
            }
            self.near.go_on()?;
            let (mut step, mut points, mut on, mut colours) = (1, None, None, None);
            for input in children(part, "input") {
                let offset: usize = input.attribute("offset").and_then(|o| o.parse().ok()).unwrap_or(0).min(64);
                step = step.max(offset + 1);
                match input.attribute("semantic").unwrap_or_default() {
                    "VERTEX" => {
                        let Some(vertices) = self.named(input, "source") else { continue };
                        for i in children(vertices, "input") {
                            match i.attribute("semantic") {
                                Some("POSITION") => points = self.source(i)?.map(|s| (offset, s)),
                                Some("TEXCOORD") if on.is_none() => on = self.source(i)?.map(|s| (offset, s)),
                                Some("COLOR") => colours = self.source(i)?.map(|s| (offset, s)),
                                _ => {}
                            }
                        }
                    }
                    "TEXCOORD" if on.is_none() => on = self.source(input)?.map(|s| (offset, s)),
                    "COLOR" => colours = self.source(input)?.map(|s| (offset, s)),
                    _ => {}
                }
            }
            let Some((at_points, points)) = points else { continue };
            // (a name that is bound to nothing is taken for the material itself)
            let symbol = part.attribute("material");
            let material = symbol.map(|s| self.material(bound.get(s).copied().unwrap_or(s)));
            let (colour, picture) = material.as_ref().map_or((PLAIN, None), |m| (m.colour, m.picture.as_ref()));
            let (mut at, mut uv, mut own) = (Vec::new(), Vec::new(), Vec::new());
            let mut face = |corners: &mut dyn Iterator<Item = &[usize]>| -> Result<(), Error> {
                (at.clear(), uv.clear(), own.clear());
                for c in corners {
                    let Some(p) = points.at::<3>(c[at_points]) else { return Ok(()) };
                    at.push(put(place, p));
                    if let Some((k, on)) = &on
                        && picture.is_some()
                    {
                        uv.push(on.at::<2>(c[*k]).unwrap_or([0.0; 2]));
                    } else if let Some((k, colours)) = &colours {
                        own.push(colours.at::<3>(c[*k]).map_or(PLAIN, rgb_of));
                    }
                }
                let mut skin = Skin::plain(colour);
                if !uv.is_empty() {
                    skin = Skin { picture: picture.map(|p| (p, uv.as_slice())), ..Skin::plain(PLAIN) };
                } else if own.iter().any(|c| *c != PLAIN) {
                    skin = Skin { corners: Some(&own), ..Skin::plain(PLAIN) };
                }
                canvas.face(&at, skin)
            };
            match kind {
                // (most parts of a big file have one colour)
                "triangles" if colours.is_none() && (picture.is_none() || on.is_none()) => {
                    let points = &*points;
                    for p in children(part, "p") {
                        let list = whole(Some(p), self.near)?;
                        canvas.many(list.len() / (3 * step), colour, |t| {
                            let c = |k: usize| points.at::<3>(list[(3 * t + k) * step + at_points]).map(|p| put(place, p));
                            Some([c(0)?, c(1)?, c(2)?])
                        })?;
                    }
                }
                "triangles" => {
                    for p in children(part, "p") {
                        for t in whole(Some(p), self.near)?.chunks_exact(3 * step) {
                            face(&mut t.chunks_exact(step))?;
                        }
                    }
                }
                "polylist" => {
                    let list = whole(child(part, "p"), self.near)?;
                    let mut rest = list.as_slice();
                    for n in whole(child(part, "vcount"), self.near)? {
                        let Some((these, more)) = n.checked_mul(step).and_then(|n| rest.split_at_checked(n)) else { break };
                        rest = more;
                        face(&mut these.chunks_exact(step))?;
                    }
                }
                "polygons" => {
                    for p in children(part, "p").chain(children(part, "ph").filter_map(|h| child(h, "p"))) {
                        face(&mut whole(Some(p), self.near)?.chunks_exact(step))?;
                    }
                }
                _ => {
                    for p in children(part, "p") {
                        let list = whole(Some(p), self.near)?;
                        let corners: Vec<&[usize]> = list.chunks_exact(step).collect();
                        for i in 2..corners.len() {
                            let (a, b) = if kind == "trifans" { (0, i - 1) } else if i % 2 == 0 { (i - 2, i - 1) } else { (i - 1, i - 2) };
                            face(&mut [corners[a], corners[b], corners[i]].into_iter())?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// What a node does to all in it. Its steps are written from the outside in: the last one comes first.
fn own_place(n: N) -> Place {
    let mut out = HERE;
    for step in n.children().filter(|c| c.is_element()) {
        let kind = step.tag_name().name();
        if !matches!(kind, "matrix" | "translate" | "rotate" | "scale") {
            continue;
        }
        let one = match (kind, floats(step).as_slice()) {
            ("matrix", m @ [_, _, _, _, _, _, _, _, _, _, _, _, ..]) => std::array::from_fn(|r| std::array::from_fn(|k| m[4 * k + r])),
            ("translate", [x, y, z]) => moved([*x, *y, *z]),
            ("rotate", [x, y, z, a]) => turned_around([*x, *y, *z], *a),
            ("scale", [x, y, z]) => scaled([*x, *y, *z]),
            _ => HERE,
        };
        out = both(&one, &out);
    }
    out
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<(Found, Up), Error> {
    let text = String::from_utf8_lossy(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data));
    let xml = Document::parse(&text).map_err(broken)?;
    near.go_on()?;
    let root = xml.root_element();
    let doc = Doc {
        ids: root.descendants().filter_map(|n| Some((n.attribute("id")?, n))).collect(),
        near,
        sources: RefCell::default(),
        materials: RefCell::default(),
    };
    let (up, first) = match path(root, &["asset", "up_axis"]).and_then(|u| u.text()).map(str::trim) {
        Some("Z_UP") => (Up::Z, HERE),
        // (the drawing knows two ways up: one that lies is stood on its end)
        Some("X_UP") => (Up::Y, turned_around([0.0, 0.0, 1.0], 90.0)),
        _ => (Up::Y, HERE),
    };
    let mut canvas = Canvas::new(max, near.cancel);
    let scene = path(root, &["scene", "instance_visual_scene"]).and_then(|s| doc.named(s, "url")).or_else(|| path(root, &["library_visual_scenes", "visual_scene"]));
    let mut to_do: Vec<(N, Place, usize)> = scene.into_iter().flat_map(|s| children(s, "node")).map(|n| (n, first, 0)).collect();
    to_do.reverse();
    let mut done = 0;
    while let Some((n, above, deep)) = to_do.pop() {
        near.go_on()?;
        done += 1;
        if done > MAX_PLACED || deep > MAX_DEPTH {
            return Err(Error::TooBig);
        }
        let place = both(&own_place(n), &above);
        for c in n.children() {
            match c.tag_name().name() {
                "node" => to_do.push((c, place, deep + 1)),
                "instance_node" => to_do.extend(doc.named(c, "url").map(|n| (n, place, deep + 1))),
                "instance_geometry" => {
                    if let Some(g) = doc.named(c, "url") {
                        doc.geometry(g, c, &place, &mut canvas)?;
                    }
                }
                // a body with bones, in the pose it was made in
                "instance_controller" => {
                    let Some(skin) = doc.named(c, "url").and_then(|c| child(c, "skin")) else { continue };
                    let Some(g) = doc.named(skin, "source").filter(|g| g.tag_name().name() == "geometry") else { continue };
                    let bind = child(skin, "bind_shape_matrix").map(floats).filter(|m| m.len() >= 12);
                    let bind = bind.map_or(HERE, |m| std::array::from_fn(|r| std::array::from_fn(|k| m[4 * k + r])));
                    doc.geometry(g, c, &both(&bind, &place), &mut canvas)?;
                }
                _ => {}
            }
        }
    }
    Ok((canvas.finish()?, up))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn dae(nodes: &str, up: &str) -> Result<(Found, Up), Error> {
        let text = format!(
            r##"<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1"><asset><up_axis>{up}</up_axis></asset>
<library_effects><effect id="e"><profile_COMMON><technique sid="c"><phong><diffuse><color>1 0 0 1</color></diffuse></phong></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="m"><instance_effect url="#e"/></material></library_materials>
<library_geometries><geometry id="g"><mesh><source id="p"><float_array id="pa" count="12">0 0 0 1 0 0 1 1 0 0 1 0</float_array><technique_common><accessor source="#pa" count="4" stride="3"/></technique_common></source><vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<polylist count="2" material="s"><input semantic="VERTEX" source="#v" offset="1"/><input semantic="NORMAL" source="#none" offset="0"/><vcount>4 3</vcount><p>9 0 9 1 9 2 9 3 9 0 9 1 9 7</p></polylist>
<triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles></mesh></geometry></library_geometries>
<library_nodes><node id="self"><instance_node url="#self"/></node></library_nodes>
<library_visual_scenes><visual_scene id="s"><node>{nodes}</node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>"##
        );
        read(text.as_bytes(), &Near::new(None, &AtomicBool::new(false), u64::MAX), u64::MAX)
    }

    #[test]
    fn a_geometry_in_its_place_with_its_materials() {
        let bound = r##"<translate>5 0 0</translate><rotate>0 0 1 90</rotate><scale>2 2 2</scale><instance_geometry url="#g"><bind_material><technique_common><instance_material symbol="s" target="#m"/></technique_common></bind_material></instance_geometry>"##;
        let (f, up) = dae(bound, "Z_UP").unwrap();
        assert!(up == Up::Z && f.2 == 3 && f.1 == [0xFF0000, 0xFF0000, PLAIN]);
        // first bigger, then turned, then moved
        let p = f.0[0][1];
        assert!((p[0] - 5.0).abs() < 1e-5 && (p[1] - 2.0).abs() < 1e-5, "{p:?}");
        let (f, up) = dae(r##"<matrix>1 0 0 7 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#g"/>"##, "Y_UP").unwrap();
        assert!(up == Up::Y && f.0[0][0] == [7.0, 0.0, 0.0] && f.1.is_empty());
        assert!(matches!(dae(r##"<instance_node url="#self"/>"##, "Y_UP"), Err(Error::TooBig)));
        assert_eq!(dae(r##"<instance_geometry url="#nothing"/>"##, "Y_UP").unwrap().0.2, 0);
    }
}
