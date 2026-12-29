//! USD to triangles: the scene of films, phones and Omniverse, as text (`usda.rs`), binary (`usdc.rs`), or either in a zip with its
//! pictures (USDZ). A file may take parts from others and say something else about them; that is put together here first.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;

use crate::cage::{Cage, HOLE, Look, Per, Spread, seen, threes};
use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Tile, decode};
use crate::parse::{listed, number};
use crate::space::{HERE, Place, V, both, moved, scaled, turned, turned_around, undone};
use crate::three_mf::broken;
use crate::{Error, PLAIN, Up, usda, usdc};

/// Where a value stands in its file.
#[derive(Clone)]
pub enum Value {
    Text(Range<usize>),
    /// See `usdc.rs`.
    Packed(u64),
}

#[derive(Clone, Default)]
pub struct Property {
    pub value: Option<Value>,
    /// What it is connected to, or what a relation points at.
    pub paths: Vec<String>,
    /// What there is one value for: `vertex`, `faceVarying`...
    pub per: String,
    /// Whose file the value is in.
    layer: usize,
}

#[derive(Clone, Default)]
pub struct Reference {
    /// Empty: this one.
    pub file: String,
    /// Empty: the one the file calls its first.
    pub prim: String,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub enum Drawn {
    Yes,
    /// Only says something about one that is somewhere else.
    #[default]
    Unsaid,
    /// A pattern for others.
    Never,
}

/// A thing in the scene: a body, a material, a folder.
#[derive(Clone, Default)]
pub struct Prim {
    pub name: String,
    pub kind: String,
    pub drawn: Drawn,
    pub active: Option<bool>,
    pub properties: BTreeMap<String, Property>,
    pub children: Vec<Prim>,
    pub references: Vec<Reference>,
    pub inherits: Vec<String>,
    /// Which set of several, and what there is when this one is chosen.
    pub variants: Vec<(String, Prim)>,
    pub chosen: Vec<(String, String)>,
}

/// A file.
#[derive(Default)]
pub struct Tree {
    pub root: Prim,
    pub z_up: bool,
    pub first: String,
    /// Files that say something too, unless this one says something else.
    pub below: Vec<String>,
}

struct Layer<'a> {
    data: Cow<'a, [u8]>,
    /// Of a binary one.
    tables: Option<usdc::Tables>,
    tree: Tree,
    /// The folder it is in, from the first one's, with its `/`.
    folder: String,
}

pub fn is_usd_head(head: &[u8]) -> bool {
    head.starts_with(b"#usda") || head.starts_with(usdc::MAGIC) || is_usdz_head(head)
}

fn is_usdz_head(head: &[u8]) -> bool {
    head.starts_with(b"PK\x03\x04")
}

fn inside<'p>(root: &'p Prim, path: &str) -> Option<&'p Prim> {
    path.split('/').filter(|n| !n.is_empty()).try_fold(root, |p, n| p.children.iter().find(|c| c.name == n))
}

impl Prim {
    /// Says what `other` says wherever this one says nothing.
    fn filled(&mut self, other: Prim) {
        if self.kind.is_empty() {
            self.kind = other.kind;
        }
        if self.drawn == Drawn::Unsaid {
            self.drawn = other.drawn;
        }
        self.active = self.active.or(other.active);
        for (name, p) in other.properties {
            match self.properties.get_mut(&name) {
                None => _ = self.properties.insert(name, p),
                Some(own) => {
                    if own.per.is_empty() {
                        own.per = p.per;
                    }
                    if own.value.is_none() && own.paths.is_empty() {
                        (own.value, own.paths, own.layer) = (p.value, p.paths, p.layer);
                    }
                }
            }
        }
        for c in other.children {
            match self.children.iter_mut().find(|own| own.name == c.name) {
                Some(own) => own.filled(c),
                None => self.children.push(c),
            }
        }
        self.references.extend(other.references);
        self.inherits.extend(other.inherits);
        self.variants.extend(other.variants);
        self.chosen.extend(other.chosen);
    }

    /// Every path that begins with one goes to another: what a part says of itself is true where it was taken to.
    fn led(&mut self, from: &str, to: &str) {
        for p in self.properties.values_mut().flat_map(|p| &mut p.paths) {
            if let Some(rest) = p.strip_prefix(from).filter(|r| r.is_empty() || r.starts_with(['/', '.'])) {
                *p = format!("{to}{rest}");
            }
        }
        self.children.iter_mut().chain(self.variants.iter_mut().map(|v| &mut v.1)).for_each(|c| c.led(from, to));
    }

    fn of(&mut self, layer: usize) {
        self.properties.values_mut().for_each(|p| p.layer = layer);
        self.children.iter_mut().chain(self.variants.iter_mut().map(|v| &mut v.1)).for_each(|c| c.of(layer));
    }
}

struct Stage<'a> {
    layers: Vec<Arc<Layer<'a>>>,
    by_name: HashMap<String, Option<usize>>,
    near: &'a Near<'a>,
    /// How many things may still be made: a small file can have a thousand of what has a thousand.
    left: usize,
    /// What is being put together just now, by its file and path: what takes itself, over whatever way, is left out.
    taking: Vec<(usize, String)>,
}

/// References in each other, no deeper than this.
const DEEP: usize = 48;

impl<'a> Stage<'a> {
    fn add(&mut self, data: Cow<'a, [u8]>, folder: String) -> Result<usize, Error> {
        let (mut tree, tables) = if data.starts_with(usdc::MAGIC) { usdc::read(&data, self.near).map(|(t, b)| (t, Some(b)))? } else { (usda::read(&data)?, None) };
        let i = self.layers.len();
        tree.root.of(i);
        self.layers.push(Arc::new(Layer { data, tables, tree, folder }));
        Ok(i)
    }

    /// Another file, by the name one of them has for it.
    fn open(&mut self, name: &str, from: usize) -> Option<usize> {
        let name = beside(&self.layers[from].folder, name);
        if let Some(known) = self.by_name.get(&name) {
            return *known;
        }
        // (while it is read it is not there: files that have each other end)
        self.by_name.insert(name.clone(), None);
        let folder = name.rfind('/').map_or("", |i| &name[..=i]).to_string();
        let made = self.near.read(&name).and_then(|d| self.add(Cow::Owned(d), folder).ok());
        if let Some(i) = made {
            self.with_those_below(i, 0);
        }
        self.by_name.insert(name, made);
        made
    }

    fn with_those_below(&mut self, i: usize, deep: usize) {
        let names = self.layers[i].tree.below.clone();
        for name in names.iter().filter(|_| deep < DEEP) {
            if let Some(below) = self.open(name, i) {
                let other = self.layers[below].clone();
                if let Some(own) = Arc::get_mut(&mut self.layers[i]) {
                    own.tree.root.filled(other.tree.root.clone());
                    own.tree.z_up |= other.tree.z_up;
                    if own.tree.first.is_empty() {
                        own.tree.first = other.tree.first.clone();
                    }
                }
            }
        }
    }

    /// A thing with everything it takes from elsewhere. `here`: its place in the whole; `own`: in its file.
    fn whole(&mut self, mut p: Prim, layer: usize, here: &str, own: &str, deep: usize) -> Result<Prim, Error> {
        self.left = self.left.checked_sub(1).ok_or(Error::TooBig)?;
        self.near.go_on()?;
        if p.active == Some(false) || p.drawn == Drawn::Never && deep == 0 {
            p.children.clear();
            return Ok(p);
        }
        if deep < DEEP {
            // what is chosen says more than what is taken from others
            let mut sets: Vec<String> = Vec::new();
            for (set, _) in &p.variants {
                if !sets.contains(set) {
                    sets.push(set.clone());
                }
            }
            for set in sets {
                let name = p.chosen.iter().find(|c| c.0 == set).map(|c| c.1.clone());
                let one = p.variants.iter().find(|v| v.0 == set && name.as_ref().is_none_or(|n| v.1.name == *n));
                if let Some((_, one)) = one.cloned() {
                    p.filled(Prim { variants: Vec::new(), ..one });
                }
            }
            p.variants.clear();
            for path in std::mem::take(&mut p.inherits) {
                let from = self.layers[layer].clone();
                if let Some(other) = inside(&from.tree.root, &path).filter(|_| path != own) {
                    let Some(mut other) = self.taken(Prim { drawn: Drawn::Unsaid, ..other.clone() }, layer, &path, deep)? else { continue };
                    other.led(&path, here);
                    p.filled(other);
                }
            }
            for r in std::mem::take(&mut p.references) {
                let from = if r.file.is_empty() { Some(layer) } else { self.open(&r.file, layer) };
                let Some(from) = from else { continue };
                let file = self.layers[from].clone();
                let path = if !r.prim.is_empty() {
                    r.prim
                } else if !file.tree.first.is_empty() {
                    format!("/{}", file.tree.first.trim_start_matches('/'))
                } else {
                    file.tree.root.children.first().map(|c| format!("/{}", c.name)).unwrap_or_default()
                };
                if from == layer && (path == own || own.starts_with(&format!("{path}/"))) {
                    continue;
                }
                if let Some(other) = inside(&file.tree.root, &path) {
                    let Some(mut other) = self.taken(other.clone(), from, &path, deep)? else { continue };
                    other.led(&path, here);
                    p.filled(other);
                }
            }
        }
        for c in std::mem::take(&mut p.children) {
            let (here, own) = (format!("{here}/{}", c.name), format!("{own}/{}", c.name));
            // (what came from a reference has all of its own already: its lists are empty)
            let c = self.whole(c, layer, &here, &own, deep)?;
            p.children.push(c);
        }
        Ok(p)
    }

    /// The same for a thing that another one takes; `None` when that is a part of itself.
    fn taken(&mut self, p: Prim, layer: usize, path: &str, deep: usize) -> Result<Option<Prim>, Error> {
        if self.taking.iter().any(|(l, p)| *l == layer && p == path) {
            return Ok(None);
        }
        self.taking.push((layer, path.to_string()));
        let made = self.whole(p, layer, path, path, deep + 1);
        self.taking.pop();
        made.map(Some)
    }

    fn floats(&self, p: &Property) -> Option<Vec<f32>> {
        let layer = &self.layers[p.layer];
        match p.value.as_ref()? {
            Value::Packed(r) => layer.tables.as_ref()?.floats(&layer.data, *r, self.near),
            Value::Text(at) => {
                let text = &layer.data[at.clone()];
                self.near.take(text.len() / 2).ok()?;
                Some(listed(text, |b| b == b',', |t| numbers(t, |v| v), self.near.cancel))
            }
        }
    }

    fn whole_numbers(&self, p: &Property) -> Option<Vec<i32>> {
        let layer = &self.layers[p.layer];
        match p.value.as_ref()? {
            Value::Packed(r) => layer.tables.as_ref()?.whole(&layer.data, *r, self.near),
            Value::Text(at) => {
                let text = &layer.data[at.clone()];
                self.near.take(text.len()).ok()?;
                Some(listed(text, |b| b == b',', whole, self.near.cancel))
            }
        }
    }

    fn texts(&self, p: &Property) -> Vec<String> {
        let layer = &self.layers[p.layer];
        match &p.value {
            Some(Value::Packed(r)) => layer.tables.as_ref().and_then(|t| t.texts(&layer.data, *r)).unwrap_or_default(),
            Some(Value::Text(at)) => usda::assets(&layer.data[at.clone()]),
            None => Vec::new(),
        }
    }

    fn get<const N: usize>(&self, p: &Prim, name: &str) -> Option<[f32; N]> {
        self.floats(p.properties.get(name)?)?.first_chunk().copied()
    }

    fn text(&self, p: &Prim, name: &str) -> Option<String> {
        self.texts(p.properties.get(name)?).into_iter().next()
    }
}

/// A name as one file has it for another, from the first file's folder.
fn beside(folder: &str, name: &str) -> String {
    if name.starts_with('/') || name.contains(':') {
        return name.to_string();
    }
    let mut parts: Vec<&str> = folder.split('/').filter(|p| !p.is_empty()).collect();
    for p in name.split(['/', '\\']) {
        match p {
            "" | "." => {}
            ".." if parts.last().is_some_and(|l| *l != "..") => _ = parts.pop(),
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// The numbers of a text with brackets and commas between them.
fn numbers<T>(mut t: &[u8], make: impl Fn(f32) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(t.len() / 8);
    let part = |b: &u8| !matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'a'..=b'z' | b'A'..=b'Z');
    while let Some(from) = t.iter().position(|b| !part(b)) {
        t = &t[from..];
        let end = t.iter().position(part).unwrap_or(t.len());
        let v = match &t[..end] {
            b"true" => 1.0,
            b"false" => 0.0,
            w => number(w).map_or(f32::NAN, |n| n.0),
        };
        out.push(make(v));
        t = &t[end..];
    }
    out
}

fn whole(t: &[u8]) -> Vec<i32> {
    let mut out = Vec::with_capacity(t.len() / 6);
    let (mut v, mut negative, mut some) = (0i32, false, false);
    for b in t.iter().chain(b",") {
        match b {
            b'0'..=b'9' => {
                v = v.wrapping_mul(10).wrapping_add((b - b'0') as i32);
                some = true;
            }
            b'-' => negative = true,
            _ => {
                if some {
                    out.push(if negative { -v } else { v });
                }
                (v, negative, some) = (0, false, false);
            }
        }
    }
    out
}

/// The matrix a thing says it is placed by, and whether what is above it counts.
fn placed(stage: &Stage, p: &Prim) -> (Place, bool) {
    let mut m = HERE;
    let mut above = true;
    let Some(order) = p.properties.get("xformOpOrder") else { return (m, above) };
    for op in stage.texts(order) {
        if op == "!resetXformStack!" {
            (m, above) = (HERE, false);
            continue;
        }
        let (name, back) = op.strip_prefix("!invert!").map_or((&op[..], false), |n| (n, true));
        let Some(v) = p.properties.get(name).and_then(|p| stage.floats(p)) else { continue };
        let binary = matches!(p.properties[name].value, Some(Value::Packed(_)));
        let own = match (name.split(':').nth(1).unwrap_or_default(), &v[..]) {
            ("translate", [x, y, z, ..]) => moved([*x, *y, *z]),
            ("scale", [x, y, z, ..]) => scaled([*x, *y, *z]),
            ("rotateX", [a, ..]) => turned_around([1.0, 0.0, 0.0], *a),
            ("rotateY", [a, ..]) => turned_around([0.0, 1.0, 0.0], *a),
            ("rotateZ", [a, ..]) => turned_around([0.0, 0.0, 1.0], *a),
            // (a text has the real part first, the binary form has it last)
            ("orient", [a, b, c, d, ..]) => turned(if binary { [*a, *b, *c, *d] } else { [*b, *c, *d, *a] }),
            ("transform", v) if v.len() >= 16 => std::array::from_fn(|r| std::array::from_fn(|k| v[r * 4 + k])),
            (turn, [x, y, z, ..]) if turn.starts_with("rotate") => turn[6..].chars().fold(HERE, |m, axis| {
                both(&m, &match axis {
                    'X' => turned_around([1.0, 0.0, 0.0], *x),
                    'Y' => turned_around([0.0, 1.0, 0.0], *y),
                    _ => turned_around([0.0, 0.0, 1.0], *z),
                })
            }),
            _ => continue,
        };
        let own = if back { undone(&own).unwrap_or(HERE) } else { own };
        // (the last one is done first)
        m = both(&own, &m);
    }
    (m, above)
}

/// What a material says of the light that comes back: a colour, or a picture and the name of the list that lays it on.
#[derive(Clone)]
struct Material {
    look: Look,
    uv: String,
}

/// What a thing hands down to those in it.
#[derive(Clone)]
struct Given {
    place: Place,
    material: Option<String>,
}

struct Drawing<'s, 'a> {
    stage: &'s Stage<'a>,
    root: &'s Prim,
    materials: RefCell<HashMap<String, Option<Material>>>,
    canvas: Canvas<'s>,
    left: usize,
    /// How many instancers are around what is drawn just now.
    within: usize,
}

impl Drawing<'_, '_> {
    /// The thing and the property a path leads to.
    fn at(&self, path: &str) -> Option<(&Prim, String)> {
        let (prim, name) = path.rsplit_once('.').unwrap_or((path, ""));
        Some((inside(self.root, prim)?, name.to_string()))
    }

    fn material(&self, path: &str) -> Option<Material> {
        if let Some(m) = self.materials.borrow().get(path) {
            return m.clone();
        }
        let m = self.read_material(path);
        self.materials.borrow_mut().insert(path.to_string(), m.clone());
        m
    }

    /// Follows a connection to where the value is made: through the names a material hands on.
    fn source(&self, p: &Property) -> Option<(&Prim, String)> {
        let mut path = p.paths.first()?.clone();
        for _ in 0..16 {
            let (prim, name) = self.at(&path)?;
            match prim.properties.get(&name).and_then(|p| p.paths.first()) {
                Some(next) if prim.kind != "Shader" => path = next.clone(),
                _ => return Some((prim, name)),
            }
        }
        None
    }

    fn read_material(&self, path: &str) -> Option<Material> {
        let m = inside(self.root, path)?;
        let out = ["outputs:surface", "outputs:mdl:surface", "outputs:mtlx:surface"].iter().find_map(|n| self.source(m.properties.get(*n)?));
        let shader = out.map(|s| s.0).or_else(|| m.children.iter().find(|c| c.kind == "Shader"))?;
        // (the preview's own name first, then those of the shaders of Omniverse, Arnold, MaterialX)
        for name in ["diffuseColor", "diffuse_texture", "base_color_texture", "base_color", "baseColor", "diffuse_color_constant", "diffuse_reflection_color", "color"] {
            let Some(p) = shader.properties.get(&format!("inputs:{name}")) else { continue };
            if name.ends_with("texture") {
                if let Some(look) = self.stage.texts(p).first().and_then(|f| self.pictured(f, p.layer, [Tile::Wrap; 2], false)) {
                    return Some(Material { look, uv: "st".into() });
                }
                continue;
            }
            let made = self.source(p);
            if let Some((t, _)) = made
                && let Some(file) = t.properties.get("inputs:file")
            {
                let holes = shader.properties.get("inputs:opacity").is_some_and(|o| self.source(o).is_some_and(|(o, _)| std::ptr::eq(o, t)));
                let tile = ["inputs:wrapS", "inputs:wrapT"].map(|n| match self.stage.text(t, n).as_deref() {
                    Some("clamp" | "black") => Tile::Clamp,
                    Some("mirror") => Tile::Mirror,
                    _ => Tile::Wrap,
                });
                let mut uv = "st".to_string();
                // (between the picture and the list of places there may be one that turns them)
                let mut from = t.properties.get("inputs:st").and_then(|p| self.source(p));
                for _ in 0..4 {
                    let Some((reader, _)) = from else { break };
                    if let Some(name) = reader.properties.get("inputs:varname").and_then(|p| self.stage.texts(p).into_iter().next().or_else(|| self.source(p).and_then(|(q, n)| self.stage.text(q, &n)))) {
                        uv = name;
                        break;
                    }
                    from = reader.properties.get("inputs:in").and_then(|p| self.source(p));
                }
                let files = self.stage.texts(file);
                if let Some(look) = files.first().and_then(|f| self.pictured(f, file.layer, tile, holes)) {
                    return Some(Material { look, uv });
                }
                if let Some(c) = self.stage.get::<3>(t, "inputs:fallback") {
                    return Some(Material { look: Look { colour: seen(c), picture: None }, uv: String::new() });
                }
                continue;
            }
            // the value itself, or that of the name it is connected to
            let there = made.and_then(|(q, n)| q.properties.get(&n)).filter(|q| q.value.is_some()).unwrap_or(p);
            if let Some([r, g, b, ..]) = self.stage.floats(there).as_deref() {
                return Some(Material { look: Look { colour: seen([*r, *g, *b]), picture: None }, uv: String::new() });
            }
        }
        None
    }

    fn pictured(&self, file: &str, layer: usize, tile: [Tile; 2], holes: bool) -> Option<Look> {
        // (one of many numbered ones: the first)
        let name = beside(&self.stage.layers[layer].folder, &file.replace("<UDIM>", "1001"));
        let image = self.stage.near.kept(&name, || decode(&self.stage.near.read(&name)?, &name))?;
        Some(Look { colour: PLAIN, picture: Some(Picture { image, tile, holes }) })
    }

    fn draw(&mut self, p: &Prim, given: &Given) -> Result<(), Error> {
        self.left = self.left.checked_sub(1).ok_or(Error::TooBig)?;
        self.stage.near.go_on()?;
        let hidden = |p: &Prim| {
            let is = |name: &str, what: &[&str]| self.stage.text(p, name).is_some_and(|t| what.contains(&&t[..]));
            p.active == Some(false) || p.drawn == Drawn::Never || is("visibility", &["invisible"]) || is("purpose", &["guide", "proxy"])
        };
        // (one that nobody made, and that only says something, has no kind either)
        if hidden(p) || p.drawn == Drawn::Unsaid && p.kind.is_empty() {
            return Ok(());
        }
        let mut own = given.clone();
        let (place, above) = placed(self.stage, p);
        own.place = if above { both(&place, &given.place) } else { place };
        if let Some(m) = bound(p) {
            own.material = Some(m);
        }
        match &p.kind[..] {
            "Mesh" => self.mesh(p, &own)?,
            "Cube" | "Sphere" | "Cylinder" | "Cone" | "Capsule" | "Plane" => self.solid(p, &own)?,
            "PointInstancer" => return self.many(p, &own),
            "Material" | "Shader" | "NodeGraph" | "Camera" => return Ok(()),
            _ => {}
        }
        for c in &p.children {
            self.draw(c, &own)?;
        }
        Ok(())
    }

    /// A list that belongs to the surface: a value for the body, each face, each point or each corner.
    fn spread<const N: usize, T: Send>(&self, p: &Prim, name: &str, sizes: [usize; 3], make: impl Fn([f32; N]) -> T + Sync) -> Option<Spread<T>> {
        let own = p.properties.get(&format!("primvars:{name}"))?;
        let v = self.stage.floats(own)?;
        let all: Vec<T> = v.par_chunks_exact(N).with_min_len(1 << 12).filter_map(|c| c.first_chunk().map(|c| make(*c))).collect();
        let order = p.properties.get(&format!("primvars:{name}:indices")).and_then(|p| self.stage.whole_numbers(p)).unwrap_or_default();
        let n = if order.is_empty() { all.len() } else { order.len() };
        let [points, faces, corners] = sizes;
        let per = match &own.per[..] {
            "uniform" => Per::Face,
            "vertex" | "varying" => Per::Point,
            "faceVarying" => Per::Corner,
            _ if n == corners => Per::Corner,
            _ if n == points => Per::Point,
            _ if n == faces => Per::Face,
            _ => Per::Body,
        };
        (!all.is_empty()).then_some(Spread { all, order, per })
    }

    fn mesh(&mut self, p: &Prim, given: &Given) -> Result<(), Error> {
        let get = |n: &str| p.properties.get(n);
        let (Some(points), Some(counts), Some(corners)) = (get("points"), get("faceVertexCounts"), get("faceVertexIndices")) else { return Ok(()) };
        let points = self.stage.floats(points);
        let (Some(points), Some(counts), Some(corners)) = (points, self.stage.whole_numbers(counts), self.stage.whole_numbers(corners)) else { return self.stage.near.go_on() };
        let points = threes(&points);
        let sizes = [points.len(), counts.len(), corners.len()];
        let mut uv = String::new();
        let mut look = |path: Option<&String>| match path.and_then(|m| self.material(m)) {
            Some(m) => {
                if m.look.picture.is_some() {
                    uv = m.uv;
                }
                m.look
            }
            None => Look::NONE,
        };
        let mut looks = vec![look(given.material.as_ref())];
        let mut which = Vec::new();
        for part in p.children.iter().filter(|c| c.kind == "GeomSubset") {
            let Some(m) = bound(part) else { continue };
            let faces = part.properties.get("indices").and_then(|p| self.stage.whole_numbers(p)).unwrap_or_default();
            which.resize(counts.len(), 0);
            let own = looks.len().min(HOLE as usize - 1) as u16;
            for f in faces.iter().filter_map(|f| usize::try_from(*f).ok()) {
                if let Some(w) = which.get_mut(f) {
                    *w = own;
                }
            }
            looks.push(look(Some(&m)));
        }
        for f in get("holeIndices").and_then(|p| self.stage.whole_numbers(p)).unwrap_or_default() {
            which.resize(counts.len(), 0);
            if let Some(w) = usize::try_from(f).ok().and_then(|f| which.get_mut(f)) {
                *w = HOLE;
            }
        }
        // (the colours of the body itself are seen where no material says another)
        let bare = looks.iter().all(|l| l.colour == PLAIN && l.picture.is_none());
        let colours = if bare { self.spread(p, "displayColor", sizes, seen) } else { None };
        let uv = if uv.is_empty() {
            None
        } else {
            // (when the name leads nowhere: the first that has a usual one)
            let names = [&uv[..], "st", "UVMap", "map1", "st0", "st_0"];
            names.iter().find_map(|n| self.spread::<2, [f32; 2]>(p, n, sizes, |v| v))
        };
        Cage { points: &points, counts: &counts, corners: &corners, looks: &looks, which: &which, colours, uv }.lay(&given.place, &mut self.canvas, self.stage.near)
    }

    /// A shape that is only named and measured.
    fn solid(&mut self, p: &Prim, given: &Given) -> Result<(), Error> {
        use std::f32::consts::PI;
        const ROUND: usize = 48;
        let one = |n: &str, usual: f32| self.stage.get::<1>(p, n).map_or(usual, |v| v[0]);
        let mut points: Vec<V> = Vec::new();
        let (mut counts, mut corners) = (Vec::new(), Vec::new());
        // a line from the lower end to the upper one, turned around the middle
        let around: Vec<[f32; 2]> = match &p.kind[..] {
            "Cube" => {
                let s = one("size", 2.0) * 0.5;
                points.extend((0..8).map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 1 { s } else { -s })));
                counts = vec![4; 6];
                corners = vec![0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5];
                Vec::new()
            }
            "Plane" => {
                let (w, l) = (one("width", 2.0) * 0.5, one("length", 2.0) * 0.5);
                points.extend([[-w, -l, 0.0], [w, -l, 0.0], [w, l, 0.0], [-w, l, 0.0]]);
                (counts, corners) = (vec![4], vec![0, 1, 2, 3]);
                Vec::new()
            }
            "Sphere" => {
                let r = one("radius", 1.0);
                (0..=ROUND / 2).map(|i| (i as f32 / (ROUND / 2) as f32 * PI).sin_cos()).map(|(s, c)| [s * r, -c * r]).collect()
            }
            "Capsule" => {
                let (r, h) = (one("radius", 0.5), one("height", 1.0) * 0.5);
                (0..=ROUND / 2 + 1).map(|i| (i, ((i - (i > ROUND / 4) as usize) as f32 / (ROUND / 2) as f32 * PI).sin_cos())).map(|(i, (s, c))| [s * r, -c * r + if i > ROUND / 4 { h } else { -h }]).collect()
            }
            kind => {
                let (r, h) = (one("radius", 1.0), one("height", 2.0) * 0.5);
                vec![[0.0, -h], [r, -h], [if kind == "Cone" { 0.0 } else { r }, h], [0.0, h]]
            }
        };
        for (i, [r, up]) in around.iter().enumerate() {
            points.extend((0..ROUND).map(|k| (k as f32 / ROUND as f32 * 2.0 * PI).sin_cos()).map(|(s, c)| [c * r, s * r, *up]));
            for k in (0..ROUND).filter(|_| i > 0) {
                let at = |i: usize, k: usize| (i * ROUND + k % ROUND) as i32;
                counts.push(4);
                corners.extend([at(i - 1, k), at(i - 1, k + 1), at(i, k + 1), at(i, k)]);
            }
        }
        // (it is made around Z)
        let axis = self.stage.text(p, "axis").unwrap_or("Z".into());
        for q in points.iter_mut().filter(|_| p.kind != "Cube" && p.kind != "Sphere") {
            *q = match &axis[..] {
                "X" => [q[2], q[0], q[1]],
                "Y" => [q[1], q[2], q[0]],
                _ => *q,
            };
        }
        let look = given.material.as_ref().and_then(|m| self.material(m)).map_or(Look::NONE, |m| Look { picture: None, ..m.look });
        let sizes = [points.len(), counts.len(), corners.len()];
        let colours = if look.colour == PLAIN { self.spread(p, "displayColor", sizes, seen).filter(|c| c.per == Per::Body) } else { None };
        Cage { points: &points, counts: &counts, corners: &corners, looks: &[look], which: &[], colours, uv: None }.lay(&given.place, &mut self.canvas, self.stage.near)
    }

    /// The same few things in many places.
    fn many(&mut self, p: &Prim, given: &Given) -> Result<(), Error> {
        // (many of what is many again is allowed, but not of itself)
        if self.within == 8 {
            return Ok(());
        }
        self.within += 1;
        let list = |n: &str| p.properties.get(n).and_then(|p| self.stage.floats(p)).unwrap_or_default();
        let (at, sizes, turns) = (list("positions"), list("scales"), list("orientations"));
        let binary = matches!(p.properties.get("orientations").and_then(|p| p.value.as_ref()), Some(Value::Packed(_)));
        let which = p.properties.get("protoIndices").and_then(|p| self.stage.whole_numbers(p)).unwrap_or_default();
        let gone = p.properties.get("invisibleIds").and_then(|p| self.stage.whole_numbers(p)).unwrap_or_default();
        let root = self.root;
        let kinds: Vec<Option<&Prim>> = p.properties.get("prototypes").map(|p| p.paths.iter().map(|q| inside(root, q)).collect()).unwrap_or_default();
        for (i, (at, which)) in at.chunks_exact(3).zip(&which).enumerate() {
            let Some(Some(one)) = usize::try_from(*which).ok().and_then(|w| kinds.get(w)) else { continue };
            if gone.contains(&(i as i32)) {
                continue;
            }
            let size = sizes.get(i * 3..i * 3 + 3).map_or(HERE, |s| scaled([s[0], s[1], s[2]]));
            let turn = turns.get(i * 4..i * 4 + 4).map_or(HERE, |q| turned(if binary { [q[0], q[1], q[2], q[3]] } else { [q[1], q[2], q[3], q[0]] }));
            let place = both(&both(&both(&size, &turn), &moved([at[0], at[1], at[2]])), &given.place);
            // (it is not hidden just because the pattern is not shown at its own place)
            self.draw(&Prim { drawn: Drawn::Yes, ..(*one).clone() }, &Given { place, ..given.clone() })?;
        }
        self.within -= 1;
        Ok(())
    }
}

fn bound(p: &Prim) -> Option<String> {
    ["material:binding", "material:binding:preview", "material:binding:full"].iter().find_map(|n| p.properties.get(*n)?.paths.first().cloned())
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<(Found, Up), Error> {
    if !is_usdz_head(data) {
        return scene(data, near, max);
    }
    // (nothing in it is packed, that is a rule of the format; but some are)
    let zip = RefCell::new(zip::ZipArchive::new(Cursor::new(data)).map_err(broken)?);
    let part = |i: usize| -> Option<Vec<u8>> {
        let mut zip = zip.borrow_mut();
        let mut file = zip.by_index(i).ok()?;
        let most = near.left.get().min(file.compressed_size().saturating_mul(1032));
        let mut out = Vec::new();
        let n = std::io::Read::read_to_end(&mut std::io::Read::take(&mut file, most.saturating_add(1)), &mut out).ok()?;
        (n as u64 <= most).then_some(out)
    };
    let names: Vec<String> = { zip.borrow().file_names().map(|n| n.map(|n| n.to_string()).unwrap_or_default()).collect() };
    let is_scene = |n: &String| n.rsplit_once('.').is_some_and(|e| matches!(&e.1.to_ascii_lowercase()[..], "usd" | "usda" | "usdc"));
    // (the first one is the scene)
    let first = names.iter().position(is_scene).ok_or(Error::Empty)?;
    let folder = names[first].rfind('/').map_or("", |i| &names[first][..=i]).to_string();
    let give = |name: &str| {
        let whole = beside(&folder, name);
        part(names.iter().position(|n| *n == whole || n == name).or_else(|| names.iter().position(|n| n.ends_with(&format!("/{name}"))))?)
    };
    let own = part(first).ok_or(Error::Empty)?;
    let inner = Near::giving(&give, near.cancel, near.left.get());
    scene(&own, &inner, max)
}

fn scene(data: &[u8], near: &Near, max: u64) -> Result<(Found, Up), Error> {
    let mut stage = Stage { layers: Vec::new(), by_name: HashMap::new(), near, left: 2_000_000, taking: Vec::new() };
    stage.add(Cow::Borrowed(data), String::new())?;
    stage.with_those_below(0, 0);
    let first = stage.layers[0].clone();
    let up = if first.tree.z_up { Up::Z } else { Up::Y };
    let mut root = Prim { drawn: Drawn::Yes, ..Prim::default() };
    for c in &first.tree.root.children {
        let path = format!("/{}", c.name);
        root.children.push(stage.whole(c.clone(), 0, &path, &path, 0)?);
    }
    let mut drawing = Drawing { stage: &stage, root: &root, materials: RefCell::default(), canvas: Canvas::new(max, near.cancel), left: 2_000_000, within: 0 };
    for c in &root.children {
        drawing.draw(c, &Given { place: HERE, material: None })?;
    }
    Ok((drawing.canvas.finish()?, up))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::{Mesh, is_mesh};

    const TEXT: &[u8] = include_bytes!("../tests/files/all.usda");
    const BINARY: &[u8] = include_bytes!("../tests/files/all.usdc");

    fn open(ext: &str, data: &[u8]) -> Mesh {
        assert!(is_mesh(ext, &data[..data.len().min(crate::HEAD_LEN)]));
        Mesh::from_bytes(ext, data).unwrap()
    }

    /// The triangles of one colour, as their corners.
    fn of(m: &Mesh, colour: u32) -> Vec<V> {
        m.tris.iter().zip(&m.colours).filter(|(_, c)| **c == colour).flat_map(|(t, _)| *t).collect()
    }

    fn has(all: &[V], p: V) -> bool {
        all.iter().any(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 0.01))
    }

    #[test]
    fn a_scene_as_text_and_as_binary() {
        for m in [open("usda", TEXT), open("usdc", BINARY), open("usd", BINARY)] {
            assert_eq!(m.up, Up::Z);
            // the sheet at its first moment, with one square in green and one left out
            let (red, green) = (of(&m, 0xff0000), of(&m, 0x00ff00));
            assert_eq!((red.len(), green.len()), (34 * 2 * 3, 6));
            // (twice as wide, turned by a quarter, then moved)
            assert!(has(&green, [10.0, 0.0, 0.0]) && has(&green, [10.0, 2.0, 0.0]) && has(&green, [9.0, 0.0, 0.0]), "{green:?}");
            assert!(has(&red, [10.0, 12.0, 0.0]) && !has(&red, [4.0, 12.0, 0.0]), "the last one is a hole");
            // the pattern where it was taken to, and not where it is
            let blue = of(&m, 0x0000ff);
            assert!(blue.len() == 3 && has(&blue, [0.0, 0.0, -5.0]) && has(&blue, [1.0, 0.0, -5.0]), "{blue:?}");
            let plain = of(&m, PLAIN);
            // the larger box was chosen; many of one stand where each is said to; no hidden ball
            assert!(has(&plain, [-22.0, 2.0, 2.0]) && !has(&plain, [-21.0, 1.0, 1.0]));
            assert!(has(&plain, [1.0, 30.0, 0.0]) && has(&plain, [0.0, 43.0, 0.0]) && has(&plain, [-3.0, 40.0, 0.0]));
            assert_eq!(plain.len(), (12 + 2) * 3);
        }
    }

    #[test]
    fn parts_from_other_files_and_from_a_zip() {
        let main = b"#usda 1.0\n( defaultPrim = \"A\"\n subLayers = [@./more.usda@] )\ndef \"A\" {\n def \"One\" ( prepend references = @parts/one.usda@ ) { over \"Body\" { double size = 6 } }\n}\n";
        let more = b"#usda 1.0\nover \"A\" { def Cone \"Top\" { double radius = 3\n double height = 8\n token axis = \"Y\" } }";
        let one = b"#usda 1.0\n( defaultPrim = \"P\" )\ndef \"P\" ( references = [@../main.usda@] ) { def Cube \"Body\" ( ) { rel material:binding = </P/M> }\n def Material \"M\" { token outputs:surface.connect = </P/M/S.outputs:surface>\n def Shader \"S\" { color3f inputs:diffuseColor = (0, 0, 1) } } }";
        let give = |name: &str| match name {
            "more.usda" => Some(more.to_vec()),
            "parts/one.usda" => Some(one.to_vec()),
            "main.usda" => Some(main.to_vec()),
            _ => None,
        };
        let look = |m: &Mesh| {
            // the box in blue, as large as the first file says; and the cone from the file below it
            let blue = of(m, 0x0000ff);
            assert!(has(&blue, [3.0, 3.0, -3.0]) && blue.len() == 36, "{blue:?}");
            assert!(has(&of(m, PLAIN), [0.0, 4.0, 0.0]) && has(&of(m, PLAIN), [0.0, -4.0, 3.0]));
        };
        look(&Mesh::with("usda", main, &give).unwrap());
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, data) in [("main.usda", &main[..]), ("more.usda", more), ("parts/one.usda", one)] {
            zip.start_file(name, zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored)).unwrap();
            zip.write_all(data).unwrap();
        }
        look(&open("usdz", &zip.finish().unwrap().into_inner()));
        // (one that was cut off in the middle of a thing has nothing of it)
        assert!(Mesh::from_bytes("usda", &main[..main.len() - 9]).is_err());
    }

    #[test]
    fn broken_files_are_no_crash_and_small_ones_do_not_grow_without_end() {
        for data in [TEXT, BINARY] {
            for i in 0..data.len() {
                if i % 7 == 0 {
                    let _ = Mesh::from_bytes("usd", &data[..i]);
                    let mut other = data.to_vec();
                    other[i] ^= 0x55;
                    let _ = Mesh::from_bytes("usd", &other);
                }
            }
        }
        // each has ten of the one before it
        let mut bomb = String::from("#usda 1.0\nclass \"C0\" { def Cube \"B\" {} }\n");
        for i in 1..12 {
            bomb += &format!("class \"C{i}\" {{\n");
            (0..10).for_each(|k| bomb += &format!("def \"K{k}\" ( references = </C{}> ) {{}}\n", i - 1));
            bomb += "}\n";
        }
        bomb += "def \"All\" ( references = </C11> ) {}";
        assert!(matches!(Mesh::from_bytes("usda", bomb.as_bytes()), Err(Error::TooBig)));
        let deep = format!("#usda 1.0\n{}", "def \"a\" {".repeat(100_000));
        assert!(Mesh::from_bytes("usda", deep.as_bytes()).is_err());
        // a pattern that has itself in it
        let own = r#"#usda 1.0
def PointInstancer "A" { point3f[] positions = [(0,0,0), (5,0,0)] int[] protoIndices = [0, 0] rel prototypes = </A> def Cube "B" {} }"#;
        let _ = Mesh::from_bytes("usda", own.as_bytes());
        let go = AtomicBool::new(true);
        assert!(matches!(read(TEXT, &Near::new(None, &go, 1 << 30), 1 << 30), Err(Error::Cancelled)));
    }
}
