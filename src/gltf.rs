//! glTF and GLB to triangles: a tree of nodes as JSON, with the numbers and pictures in binary beside it, in it, or behind it.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use rayon::prelude::*;
use serde_json::Value;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, decode, rgb_of};
use crate::space::{HERE, Place, V, both, moved, put, scaled, turned};
use crate::three_mf::broken;
use crate::{Error, PLAIN};

pub fn is_glb_head(head: &[u8]) -> bool {
    head.starts_with(b"glTF")
}

pub fn is_gltf_head(head: &[u8]) -> bool {
    head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(head).trim_ascii_start().starts_with(b"{")
}

fn word(b: &[u8]) -> Option<usize> {
    b.first_chunk().map(|b| u32::from_le_bytes(*b) as usize)
}

struct Doc<'a> {
    json: Value,
    buffers: Vec<Option<Cow<'a, [u8]>>>,
    near: &'a Near<'a>,
    /// Lists of numbers that were read: many files have one list of points for a hundred parts.
    lists: RefCell<HashMap<usize, Option<Rc<List>>>>,
}

/// Numbers that belong together in threes, fours, ...
struct List {
    each: usize,
    all: Vec<f32>,
}

/// The same as they stand in the file.
struct Groups<'a> {
    kind: u64,
    each: usize,
    data: &'a [u8],
    stride: usize,
    /// How many bytes a group has.
    len: usize,
    count: usize,
}

impl Groups<'_> {
    fn at(&self, i: usize) -> &[u8] {
        &self.data[i * self.stride..i * self.stride + self.len]
    }

    /// The first number of a group, a whole one.
    fn index(&self, i: usize) -> usize {
        let b = self.at(i);
        match self.kind {
            5121 => b[0] as usize,
            5123 => u16::from_le_bytes([b[0], b[1]]) as usize,
            _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize,
        }
    }
}

impl List {
    fn at<const N: usize>(&self, i: usize) -> Option<[f32; N]> {
        self.all.get(i.checked_mul(self.each)?..)?.first_chunk().filter(|_| N <= self.each).copied()
    }
}

fn index(v: &Value, name: &str) -> Option<usize> {
    v.get(name)?.as_u64().and_then(|n| usize::try_from(n).ok())
}

fn list<'v>(v: &'v Value, name: &str) -> &'v [Value] {
    v.get(name).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn floats<const N: usize>(v: Option<&Value>) -> Option<[f32; N]> {
    let v = v?.as_array().filter(|v| v.len() >= N)?;
    let mut out = [0.0; N];
    for (o, v) in out.iter_mut().zip(v) {
        *o = v.as_f64()? as f32;
    }
    Some(out)
}

/// `data:...;base64,...`
fn data_uri(uri: &str) -> Option<Vec<u8>> {
    let (head, text) = uri.strip_prefix("data:")?.split_once(',')?;
    head.ends_with(";base64").then(|| base64(text.as_bytes()))
}

pub fn base64(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut n) = (0u32, 0);
    for b in text {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => continue,
        };
        bits = bits << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    out
}

/// glTF keeps colours by the amount of light, a screen by how bright they look.
fn seen(c: [f32; 3]) -> u32 {
    rgb_of(c.map(|v| if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }))
}

/// Where a picture is laid: its place in the list of picture places, and how it is moved there.
#[derive(Clone)]
struct Laid {
    picture: Picture,
    set: usize,
    place: Place,
}

#[derive(Clone)]
struct Material {
    colour: u32,
    laid: Option<Laid>,
}

impl<'a> Doc<'a> {
    fn item(&self, list: &str, i: usize) -> Option<&Value> {
        self.json.get(list)?.get(i)
    }

    fn view(&self, i: usize) -> Option<(&[u8], Option<usize>)> {
        let v = self.item("bufferViews", i)?;
        let from = index(v, "byteOffset").unwrap_or(0);
        let data = self.buffers.get(index(v, "buffer")?)?.as_deref()?;
        Some((data.get(from..from.checked_add(index(v, "byteLength")?)?)?, index(v, "byteStride")))
    }

    /// The bytes of a list of numbers.
    fn groups(&self, accessor: &Value) -> Option<Groups<'_>> {
        let kind = accessor.get("componentType")?.as_u64()?;
        let size = match kind {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return None,
        };
        let each = match accessor.get("type")?.as_str()? {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => return None,
        };
        let count = index(accessor, "count")?;
        let (data, stride) = self.view(index(accessor, "bufferView")?)?;
        let data = data.get(index(accessor, "byteOffset").unwrap_or(0)..)?;
        let len = size * each;
        let stride = stride.unwrap_or(len).max(len);
        if count == 0 || (count - 1).checked_mul(stride)?.checked_add(len)? > data.len() {
            return None;
        }
        Some(Groups { kind, each, data, stride, len, count })
    }

    fn list(&self, i: usize) -> Result<Option<Rc<List>>, Error> {
        if let Some(l) = self.lists.borrow().get(&i) {
            return Ok(l.clone());
        }
        let read = || {
            let accessor = self.item("accessors", i)?;
            let whole = accessor.get("normalized").and_then(Value::as_bool).unwrap_or(false);
            let g = self.groups(accessor)?;
            let part = |v: f32, full: f32| if whole { (v / full).max(-1.0) } else { v };
            let number = |b: &[u8]| match g.kind {
                5120 => part(b[0] as i8 as f32, 127.0),
                5121 => part(b[0] as f32, 255.0),
                5122 => part(i16::from_le_bytes([b[0], b[1]]) as f32, 32767.0),
                5123 => part(u16::from_le_bytes([b[0], b[1]]) as f32, 65535.0),
                5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            };
            let (each, size) = (g.each, g.len / g.each);
            let mut all = vec![0.0; g.count * each];
            all.par_chunks_mut(each).with_min_len(1 << 12).enumerate().for_each(|(i, to)| to.iter_mut().zip(g.at(i).chunks_exact(size)).for_each(|(to, b)| *to = number(b)));
            Some(Rc::new(List { each, all }))
        };
        let l = read();
        // (kept for all parts, so it counts against what the file may take)
        self.near.take(l.as_ref().map_or(0, |l| l.all.len() * 4))?;
        self.lists.borrow_mut().insert(i, l.clone());
        Ok(l)
    }

    /// Which corners the triangles have. (Apart from the other lists: an f32 does not hold every number of them. They are read where
    /// they stand, as each is asked for once.)
    fn indices(&self, i: usize) -> Option<Groups<'_>> {
        self.groups(self.item("accessors", i)?).filter(|g| matches!(g.kind, 5121 | 5123 | 5125))
    }

    fn material(&self, i: usize) -> Option<Material> {
        let m = self.item("materials", i)?;
        // (the older way to say it has other names for the same two things)
        let old = m.get("extensions").and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"));
        let metal = m.get("pbrMetallicRoughness");
        let factor = old.map_or_else(|| metal.and_then(|p| p.get("baseColorFactor")), |o| o.get("diffuseFactor"));
        let texture = old.map_or_else(|| metal.and_then(|p| p.get("baseColorTexture")), |o| o.get("diffuseTexture"));
        let colour = floats::<3>(factor).map(|c| if c == [1.0; 3] { PLAIN } else { seen(c) });
        let holes = m.get("alphaMode").and_then(Value::as_str).is_some_and(|a| a != "OPAQUE");
        Some(Material { colour: colour.unwrap_or(PLAIN), laid: texture.and_then(|t| self.laid(t, holes)) })
    }

    fn laid(&self, info: &Value, holes: bool) -> Option<Laid> {
        let texture = self.item("textures", index(info, "index")?)?;
        let webp = texture.get("extensions").and_then(|e| e.get("EXT_texture_webp"));
        let source = index(texture, "source").or_else(|| index(webp?, "source"))?;
        let image = self.near.kept(&format!("#{source}"), || {
            let image = self.item("images", source)?;
            match (image.get("uri").and_then(Value::as_str), index(image, "bufferView")) {
                (Some(uri), _) if uri.starts_with("data:") => decode(&data_uri(uri)?, ""),
                (Some(uri), _) => decode(&self.near.read(uri)?, uri),
                (_, Some(view)) => decode(self.view(view)?.0, ""),
                _ => None,
            }
        })?;
        let sampler = index(texture, "sampler").and_then(|s| self.item("samplers", s));
        let tile = ["wrapS", "wrapT"].map(|w| match sampler.and_then(|s| index(s, w)) {
            Some(33071) => Tile::Clamp,
            Some(33648) => Tile::Mirror,
            _ => Tile::Wrap,
        });
        let mut set = index(info, "texCoord").unwrap_or(0);
        let mut place = HERE;
        if let Some(t) = info.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
            let [sx, sy] = floats(t.get("scale")).unwrap_or([1.0; 2]);
            let [x, y] = floats(t.get("offset")).unwrap_or([0.0; 2]);
            let (s, c) = (t.get("rotation").and_then(Value::as_f64).unwrap_or(0.0) as f32).sin_cos();
            place = [[sx * c, -sx * s, 0.0], [sy * s, sy * c, 0.0], [0.0; 3], [x, y, 0.0]];
            set = index(t, "texCoord").unwrap_or(set);
        }
        Some(Laid { picture: Picture { image, tile, holes }, set, place })
    }

    /// Every node's place in the model, by going down from those nobody has. (Each is met once: a file whose nodes have each other
    /// ends too.)
    fn places(&self) -> Vec<Option<Place>> {
        let nodes = list(&self.json, "nodes");
        let mut out = vec![None; nodes.len()];
        let scene = self.item("scenes", index(&self.json, "scene").unwrap_or(0));
        let as_index = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
        let mut to_do: Vec<(usize, Place)> = match scene {
            Some(s) => list(s, "nodes").iter().filter_map(as_index).map(|i| (i, HERE)).collect(),
            None => {
                let mut child = vec![false; nodes.len()];
                nodes.iter().flat_map(|n| list(n, "children")).filter_map(as_index).for_each(|i| _ = child.get_mut(i).map(|c| *c = true));
                (0..nodes.len()).filter(|i| !child[*i]).map(|i| (i, HERE)).collect()
            }
        };
        while let Some((i, above)) = to_do.pop() {
            let Some(place @ None) = out.get_mut(i) else { continue };
            let n = &nodes[i];
            let own = match floats::<16>(n.get("matrix")) {
                Some(m) => std::array::from_fn(|r| std::array::from_fn(|k| m[4 * r + k])),
                None => {
                    let turn = turned(floats(n.get("rotation")).unwrap_or([0.0, 0.0, 0.0, 1.0]));
                    let size = scaled(floats(n.get("scale")).unwrap_or([1.0; 3]));
                    both(&both(&size, &turn), &moved(floats(n.get("translation")).unwrap_or([0.0; 3])))
                }
            };
            let own = both(&own, &above);
            *place = Some(own);
            to_do.extend(list(n, "children").iter().filter_map(as_index).map(|c| (c, own)));
        }
        out
    }
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let (json, mut behind) = (data, None);
    let mut json = json.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(json);
    if is_glb_head(data) {
        if data.get(4..).and_then(word) != Some(2) {
            return Err(Error::Unsupported);
        }
        let len = data.get(12..).and_then(word).ok_or(Error::Empty)?;
        let (first, more) = data.get(20..).and_then(|d| d.split_at_checked(len)).ok_or(Error::Empty)?;
        json = first;
        behind = word(more).and_then(|n| more.get(8..)?.get(..n));
    }
    let json: Value = serde_json::from_slice(json).map_err(broken)?;
    let version = json.get("asset").and_then(|a| a.get("version")).and_then(Value::as_str).ok_or(Error::Empty)?;
    let needs = |what: &str| list(&json, "extensionsRequired").iter().any(|e| e.as_str() == Some(what));
    // (points packed by one of these are another format inside this one)
    if version.starts_with('1') || needs("KHR_draco_mesh_compression") || needs("EXT_meshopt_compression") || needs("KHR_meshopt_compression") {
        return Err(Error::Unsupported);
    }
    let mut buffers = Vec::new();
    for (i, b) in list(&json, "buffers").iter().enumerate() {
        near.go_on()?;
        buffers.push(match b.get("uri").and_then(Value::as_str) {
            Some(uri) if uri.starts_with("data:") => data_uri(uri).map(Cow::Owned),
            Some(uri) => near.read(uri).map(Cow::Owned),
            None if i == 0 => behind.map(Cow::Borrowed),
            None => None,
        });
    }
    let doc = Doc { json, buffers, near, lists: RefCell::default() };
    let places = doc.places();
    let mut canvas = Canvas::new(max, near.cancel);
    let mut materials: HashMap<usize, Material> = HashMap::new();
    for (node, place) in list(&doc.json, "nodes").iter().zip(&places) {
        let (Some(place), Some(mesh)) = (place, index(node, "mesh").and_then(|m| doc.item("meshes", m))) else { continue };
        // a body with bones stands where the bones are, not where its node is
        let bones: Vec<Place> = match index(node, "skin").and_then(|s| doc.item("skins", s)) {
            None => Vec::new(),
            Some(skin) => {
                let back = index(skin, "inverseBindMatrices").map(|i| doc.list(i)).transpose()?.flatten();
                let joint = |(i, j): (usize, &Value)| {
                    let at = j.as_u64().and_then(|j| *places.get(j as usize)?).unwrap_or(HERE);
                    match back.as_ref().and_then(|b| b.at::<16>(i)) {
                        Some(m) => both(&std::array::from_fn(|r| std::array::from_fn(|k| m[4 * r + k])), &at),
                        None => at,
                    }
                };
                list(skin, "joints").iter().enumerate().map(joint).collect()
            }
        };
        for part in list(mesh, "primitives") {
            near.go_on()?;
            let mode = index(part, "mode").unwrap_or(4);
            let Some(attributes) = part.get("attributes").filter(|_| (4..=6).contains(&mode)) else { continue };
            let numbers = |name: &str| index(attributes, name).map_or(Ok(None), |i| doc.list(i));
            let Some(points) = numbers("POSITION")?.filter(|p| p.each == 3) else { continue };
            let material = match index(part, "material") {
                Some(i) => materials.entry(i).or_insert_with(|| doc.material(i).unwrap_or(Material { colour: PLAIN, laid: None })).clone(),
                None => Material { colour: PLAIN, laid: None },
            };
            let on = match &material.laid {
                Some(l) => numbers(&format!("TEXCOORD_{}", l.set))?,
                None => None,
            };
            let colours = numbers("COLOR_0")?;
            let (joints, weights) = if bones.is_empty() { (None, None) } else { (numbers("JOINTS_0")?, numbers("WEIGHTS_0")?) };
            // (plain references: the closure goes to several threads)
            let (points, joints, weights) = (&*points, joints.as_deref(), weights.as_deref());
            let point = |i: usize| -> Option<V> {
                let p = points.at::<3>(i)?;
                let Some((j, w)) = joints.zip(weights) else { return Some(put(place, p)) };
                let (j, w) = (j.at::<4>(i)?, w.at::<4>(i)?);
                let (mut out, mut all) = ([0.0; 3], 0.0);
                for (j, w) in j.iter().zip(w).filter(|(_, w)| *w > 0.0) {
                    let at = put(bones.get(*j as usize)?, p);
                    (0..3).for_each(|k| out[k] += at[k] * w);
                    all += w;
                }
                Some(if all > 0.0 { out.map(|v| v / all) } else { put(place, p) })
            };
            let order = index(part, "indices").map(|i| doc.indices(i));
            if matches!(order, Some(None)) {
                continue;
            }
            let order = order.flatten();
            let n = order.as_ref().map_or(points.all.len() / 3, |o| o.count);
            let corner = |i: usize| order.as_ref().map_or(i, |o| o.index(i));
            let count = if mode == 4 { n / 3 } else { n.saturating_sub(2) };
            let corners = |t: usize| {
                match mode {
                    4 => [3 * t, 3 * t + 1, 3 * t + 2],
                    5 if t % 2 == 1 => [t + 1, t, t + 2],
                    5 => [t, t + 1, t + 2],
                    _ => [0, t + 1, t + 2],
                }
                .map(corner)
            };
            // (most parts of a big file have one colour)
            if colours.is_none() && (material.laid.is_none() || on.is_none()) {
                // (a point is mostly the corner of six triangles: put in its place once)
                let all = points.all.len() / 3;
                if n > all {
                    let placed: Vec<Option<V>> = (0..all).into_par_iter().with_min_len(1 << 12).map(point).collect();
                    canvas.many(count, material.colour, |t| {
                        let [a, b, c] = corners(t).map(|i| placed.get(i).copied().flatten());
                        Some([a?, b?, c?])
                    })?;
                    continue;
                }
                canvas.many(count, material.colour, |t| {
                    let [a, b, c] = corners(t).map(point);
                    Some([a?, b?, c?])
                })?;
                continue;
            }
            for t in 0..count {
                let c = corners(t);
                let [Some(a), Some(b), Some(d)] = c.map(point) else {
                    if t % 4096 == 0 {
                        near.go_on()?;
                    }
                    continue;
                };
                let mut skin = Skin::plain(material.colour);
                let (uv, own): ([[f32; 2]; 3], [u32; 3]);
                if let (Some(l), Some(on)) = (&material.laid, &on) {
                    uv = c.map(|i| {
                        let [u, v] = on.at(i).unwrap_or([0.0; 2]);
                        let [u, v, _] = put(&l.place, [u, v, 0.0]);
                        // (glTF counts a picture's rows from the top)
                        [u, 1.0 - v]
                    });
                    skin.picture = Some((&l.picture, &uv));
                } else if let Some(colours) = &colours {
                    own = c.map(|i| colours.at(i).map_or(PLAIN, seen));
                    skin.corners = Some(&own);
                }
                canvas.face(&[a, b, d], skin)?;
            }
        }
    }
    canvas.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn gltf(text: &str) -> Result<Found, Error> {
        read(text.as_bytes(), &Near::new(None, &AtomicBool::new(false), 1 << 20), u64::MAX)
    }

    /// Three points, then three indices as bytes.
    const DATA: &str = "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAEC";

    fn file(nodes: &str, more: &str) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"nodes":[{nodes}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[1,0,0.2158605,1]}}}}],"buffers":[{{"byteLength":39,"uri":"data:application/octet-stream;base64,{DATA}"}}],"bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":3}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5121,"count":3,"type":"SCALAR"}}]{more}}}"#
        )
    }

    #[test]
    fn nodes_place_a_mesh_and_a_material_colours_it() {
        let f = gltf(&file(r#"{"children":[1,0],"translation":[5,0,0]},{"mesh":0,"scale":[2,2,2],"rotation":[0,0,0.70710677,0.70710677]}"#, "")).unwrap();
        let near = |a: V, b: V| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?}");
        near(f.0[0][0], [5.0, 0.0, 0.0]);
        near(f.0[0][1], [5.0, 2.0, 0.0]);
        near(f.0[0][2], [3.0, 0.0, 0.0]);
        assert_eq!((f.1.as_slice(), f.2), ([0xFF0080].as_slice(), 1));
        // the bones say where the body is, not its node
        let bones = file(r#"{"children":[1,2]},{"mesh":0,"translation":[9,9,9],"skin":0},{"translation":[0,0,3]}"#, r#","skins":[{"joints":[2]}]"#);
        near(gltf(&bones).unwrap().0[0][0], [9.0; 3]);
    }

    #[test]
    fn what_cannot_be_read_is_said_and_wrong_numbers_are_no_crash() {
        assert!(matches!(gltf(&file(r#"{"mesh":0}"#, r#","extensionsRequired":["KHR_draco_mesh_compression"]"#)), Err(Error::Unsupported)));
        assert!(matches!(gltf("{}"), Err(Error::Empty)) && matches!(gltf("{"), Err(Error::Io(_))));
        let f = file(r#"{"mesh":0}"#, "");
        assert_eq!(gltf(&f).unwrap().2, 1);
        for (a, b) in [("\"count\":3,\"type\":\"VEC3\"", "\"count\":18446744073709551615,\"type\":\"VEC3\""), ("\"byteOffset\":36", "\"byteOffset\":18446744073709551615"), ("\"POSITION\":0", "\"POSITION\":7"), ("5121", "5126")] {
            assert!(f.contains(a));
            assert_eq!(gltf(&f.replace(a, b)).unwrap().2, 0, "{b}");
        }
        assert_eq!(base64(b"SGk/IA=="), b"Hi? ");
    }
}
