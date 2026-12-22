//! FBX to triangles, both as binary and as text. The format has no public description; this follows what its files have in them and
//! what other free readers found out.
//!
//! A file is a tree of records with values. The bodies, their places, materials and pictures stand side by side in it, and a list of
//! connections says what belongs to what.

use std::collections::HashMap;
use std::io::Read;
use std::rc::Rc;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, decode, rgb_of};
use crate::parse::listed;
use crate::raster::Up;
use crate::space::{HERE, Place, V, both, moved, put, scaled, turned_around, turned_back};
use crate::{Error, PLAIN};

const MAGIC: &[u8] = b"Kaydara FBX Binary  \0";
const MAX_DEPTH: usize = 64;

pub fn is_fbx_head(head: &[u8]) -> bool {
    head.starts_with(MAGIC) || (!head.contains(&0) && memchr::memmem::find(head, b"FBXHeaderExtension").is_some())
}

enum Value<'a> {
    Whole(i64),
    Real(f64),
    /// Text, a word, or raw bytes.
    Text(&'a [u8]),
    /// Many numbers of one kind (`i`, `l`, `f`, `d`, `b`), as they are in the file; packed or not.
    Many { kind: u8, count: usize, packed: bool, data: &'a [u8] },
    /// Many numbers as text.
    Written(&'a [u8]),
}

impl Value<'_> {
    fn number(&self) -> Option<f64> {
        match self {
            Value::Whole(v) => Some(*v as f64),
            Value::Real(v) => Some(*v),
            _ => None,
        }
    }
}

struct Record<'a> {
    name: &'a [u8],
    values: Vec<Value<'a>>,
    inner: Vec<Record<'a>>,
}

impl<'a> Record<'a> {
    fn get(&self, name: &[u8]) -> Option<&Record<'a>> {
        self.inner.iter().find(|r| r.name == name)
    }

    fn text(&self) -> Option<&'a [u8]> {
        self.values.iter().find_map(|v| if let Value::Text(t) = v { Some(*t) } else { None })
    }

    /// The numbers of a record that has many. (As f64: it holds every index and every place exactly.)
    fn numbers(&self, near: &Near) -> Result<Vec<f64>, Error> {
        let inner = self.get(b"a").map_or(&[][..], |a| &a.values);
        for v in self.values.iter().chain(inner) {
            match v {
                Value::Many { kind, count, packed, data } => return many(*kind, *count, *packed, data, near),
                Value::Written(t) => {
                    near.take(t.len())?;
                    let number = |w: &[u8]| std::str::from_utf8(w.trim_ascii()).ok()?.parse().ok();
                    let all = listed(t, |b| b == b',', |t| t.split(|b| *b == b',').filter_map(number).collect(), near.cancel);
                    return near.go_on().map(|_| all);
                }
                _ => {}
            }
        }
        Ok(self.values.iter().filter_map(Value::number).collect())
    }

    /// A setting of an object: `P: "name", "type", "label", "flags", value...`
    fn setting(&self, name: &[u8]) -> Option<&[Value<'a>]> {
        let (list, from) = self.get(b"Properties70").map(|l| (l, 4)).or_else(|| self.get(b"Properties60").map(|l| (l, 3)))?;
        list.inner.iter().find(|p| p.text() == Some(name))?.values.get(from..)
    }

    fn setting_of<const N: usize>(&self, name: &[u8]) -> Option<[f32; N]> {
        let v = self.setting(name)?;
        let mut out = [0.0; N];
        for (i, o) in out.iter_mut().enumerate() {
            *o = v.get(i)?.number()? as f32;
        }
        Some(out)
    }
}

fn many(kind: u8, count: usize, packed: bool, data: &[u8], near: &Near) -> Result<Vec<f64>, Error> {
    let size = match kind {
        b'd' | b'l' => 8,
        b'f' | b'i' => 4,
        _ => 1,
    };
    let len = count.checked_mul(size).ok_or(Error::TooBig)?;
    near.take(len)?;
    let mut open = Vec::new();
    let mut raw = data;
    if packed {
        let mut from = flate2::read::ZlibDecoder::new(data).take(len as u64);
        // (a damaged end leaves what came before it)
        while let Ok(1..) = (&mut from).take(1 << 20).read_to_end(&mut open) {
            near.go_on()?;
        }
        raw = &open;
    }
    let raw = &raw[..len.min(raw.len())];
    macro_rules! all {
        ($t:ty, $n:literal) => {
            raw.as_chunks::<$n>().0.iter().map(|b| <$t>::from_le_bytes(*b) as f64).collect()
        };
    }
    Ok(match kind {
        b'd' => all!(f64, 8),
        b'l' => all!(i64, 8),
        b'f' => all!(f32, 4),
        b'i' => all!(i32, 4),
        _ => raw.iter().map(|b| *b as f64).collect(),
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The two ways it is written
// ---------------------------------------------------------------------------------------------------------------------

struct Binary<'a> {
    data: &'a [u8],
    at: usize,
    /// Since version 7.5 lengths have 8 bytes.
    long: bool,
}

impl<'a> Binary<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = self.data.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(b)
    }

    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.first_chunk().copied()
    }

    fn word(&mut self) -> Option<usize> {
        self.bytes().map(|b| u32::from_le_bytes(b) as usize)
    }

    fn len(&mut self) -> Option<usize> {
        if self.long { usize::try_from(u64::from_le_bytes(self.bytes()?)).ok() } else { self.word() }
    }

    /// The records from here to `end`. A damaged one ends the list it is in.
    fn records(&mut self, end: usize, deep: usize) -> Vec<Record<'a>> {
        let mut out = Vec::new();
        while self.at < end && deep < MAX_DEPTH {
            let Some(Some(r)) = self.record(end, deep) else { break };
            out.push(r);
        }
        out
    }

    /// `Some(None)`: the empty record that ends a list.
    fn record(&mut self, end: usize, deep: usize) -> Option<Option<Record<'a>>> {
        let (to, count, _) = (self.len()?, self.len()?, self.len()?);
        let name = self.bytes::<1>()?[0] as usize;
        let name = self.take(name)?;
        if to == 0 {
            return Some(None);
        }
        if to > end.min(self.data.len()) || to < self.at {
            return None;
        }
        let mut values = Vec::new();
        for _ in 0..count {
            values.push(self.value()?);
        }
        let inner = if self.at < to { self.records(to, deep + 1) } else { Vec::new() };
        self.at = to;
        Some(Some(Record { name, values, inner }))
    }

    fn value(&mut self) -> Option<Value<'a>> {
        let kind = self.bytes::<1>()?[0];
        Some(match kind {
            b'C' | b'B' => Value::Whole(self.bytes::<1>()?[0] as i64),
            b'Y' => Value::Whole(i16::from_le_bytes(self.bytes()?) as i64),
            b'I' => Value::Whole(i32::from_le_bytes(self.bytes()?) as i64),
            b'L' => Value::Whole(i64::from_le_bytes(self.bytes()?)),
            b'F' => Value::Real(f32::from_le_bytes(self.bytes()?) as f64),
            b'D' => Value::Real(f64::from_le_bytes(self.bytes()?)),
            b'S' | b'R' => {
                let n = self.word()?;
                Value::Text(self.take(n)?)
            }
            b'f' | b'd' | b'l' | b'i' | b'b' => {
                let (count, packed, n) = (self.word()?, self.word()? == 1, self.word()?);
                let size = if matches!(kind, b'd' | b'l') { 8 } else if kind == b'b' { 1 } else { 4 };
                let n = if packed { n } else { count.checked_mul(size)? };
                Value::Many { kind, count, packed, data: self.take(n)? }
            }
            _ => return None,
        })
    }
}

struct Text<'a> {
    rest: &'a [u8],
}

impl<'a> Text<'a> {
    fn skip(&mut self, also: &[u8]) {
        loop {
            self.rest = &self.rest[self.rest.iter().position(|b| !b.is_ascii_whitespace() && !also.contains(b)).unwrap_or(self.rest.len())..];
            if self.rest.first() != Some(&b';') {
                return;
            }
            self.rest = &self.rest[memchr::memchr(b'\n', self.rest).unwrap_or(self.rest.len())..];
        }
    }

    fn records(&mut self, deep: usize, near: &Near) -> Result<Vec<Record<'a>>, Error> {
        let mut out = Vec::new();
        loop {
            near.go_on()?;
            self.skip(b",");
            if self.rest.first() == Some(&b'}') {
                self.rest = &self.rest[1..];
                return Ok(out);
            }
            let Some(end) = memchr::memchr2(b':', b'\n', self.rest).filter(|i| self.rest[*i] == b':') else {
                // (no name: the end, or a line that is none)
                match memchr::memchr(b'\n', self.rest) {
                    Some(i) => self.rest = &self.rest[i + 1..],
                    None => {
                        self.rest = &[];
                        return Ok(out);
                    }
                }
                continue;
            };
            let name = self.rest[..end].trim_ascii();
            self.rest = &self.rest[end + 1..];
            let mut values = Vec::new();
            let mut inner = Vec::new();
            loop {
                // (a list goes on in the next line when there is a comma on either side of the line's end)
                let line = self.rest.iter().position(|b| !matches!(b, b' ' | b'\t' | b'\r')).unwrap_or(self.rest.len());
                self.rest = &self.rest[line..];
                match self.rest.first() {
                    None => break,
                    Some(b'\n') => {
                        let next = self.rest.trim_ascii_start();
                        if next.first() != Some(&b',') {
                            break;
                        }
                        self.rest = next;
                    }
                    Some(b',') => self.rest = self.rest[1..].trim_ascii_start(),
                    Some(b'{') => {
                        self.rest = &self.rest[1..];
                        if deep >= MAX_DEPTH {
                            return Err(Error::Empty);
                        }
                        inner = self.records(deep + 1, near)?;
                        break;
                    }
                    Some(b'}') => break,
                    Some(b';') => self.rest = &self.rest[memchr::memchr(b'\n', self.rest).unwrap_or(self.rest.len())..],
                    Some(b'"') => {
                        let end = memchr::memchr(b'"', &self.rest[1..]).map_or(self.rest.len(), |i| i + 1);
                        values.push(Value::Text(&self.rest[1..end]));
                        self.rest = self.rest.get(end + 1..).unwrap_or_default();
                    }
                    Some(_) => {
                        // the long lists are left as they are: a value for each number would take many times the memory
                        let long = matches!(name, b"a" | b"Vertices" | b"PolygonVertexIndex" | b"UV" | b"UVIndex" | b"Colors" | b"ColorIndex" | b"Materials");
                        let end = if long && self.rest[0] != b'*' {
                            let mut last = 0;
                            self.rest.iter().position(|b| {
                                let number = matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b',') || b.is_ascii_whitespace() || (matches!(b, b'e' | b'E') && matches!(last, b'0'..=b'9' | b'.'));
                                last = *b;
                                !number
                            })
                        } else {
                            self.rest.iter().position(|b| b.is_ascii_whitespace() || matches!(b, b',' | b'{' | b'}'))
                        };
                        let (word, rest) = self.rest.split_at(end.unwrap_or(self.rest.len()));
                        // (nothing of this can be a number: over it, or it would be met for ever)
                        self.rest = if word.is_empty() { &rest[1.min(rest.len())..] } else { rest };
                        let said = std::str::from_utf8(word).unwrap_or_default();
                        values.push(if long && !word.starts_with(b"*") {
                            Value::Written(word)
                        } else if let Ok(v) = said.parse() {
                            Value::Whole(v)
                        } else {
                            said.parse().map_or(Value::Text(word), Value::Real)
                        });
                        if long && !word.starts_with(b"*") {
                            break;
                        }
                    }
                }
            }
            out.push(Record { name, values, inner });
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// What is in it
// ---------------------------------------------------------------------------------------------------------------------

/// What an object is called: a number, or (before version 7) its name.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Id<'a> {
    Number(i64),
    Name(&'a [u8]),
}

fn id<'a>(v: Option<&Value<'a>>) -> Option<Id<'a>> {
    match v? {
        Value::Whole(n) => Some(Id::Number(*n)),
        Value::Text(t) => Some(Id::Name(t)),
        _ => None,
    }
}

/// Something each corner, point or face of a body has.
struct Layer {
    values: Vec<f64>,
    /// Which of them; without it they are in order.
    index: Option<Vec<f64>>,
    per: Per,
}

#[derive(Clone, Copy)]
enum Per {
    Corner,
    Point,
    Face,
    All,
}

impl Layer {
    fn read(body: &Record, layer: &[u8], values: &[u8], index: &[u8], near: &Near) -> Result<Option<Layer>, Error> {
        let Some(l) = body.get(layer) else { return Ok(None) };
        let per = match l.get(b"MappingInformationType").and_then(Record::text) {
            Some(b"ByPolygonVertex") => Per::Corner,
            Some(b"ByVertex" | b"ByVertice" | b"ByControlPoint") => Per::Point,
            Some(b"ByPolygon") => Per::Face,
            Some(b"AllSame") => Per::All,
            _ => return Ok(None),
        };
        let numbers = |name| l.get(name).map(|r| r.numbers(near)).transpose();
        let direct = l.get(b"ReferenceInformationType").and_then(Record::text) == Some(b"Direct");
        let Some(values) = numbers(values)? else { return Ok(None) };
        Ok(Some(Layer { values, index: if direct { None } else { numbers(index)? }, per }))
    }

    fn at<const N: usize>(&self, corner: usize, point: usize, face: usize) -> Option<[f32; N]> {
        let i = match self.per {
            Per::Corner => corner,
            Per::Point => point,
            Per::Face => face,
            Per::All => 0,
        };
        let i = match &self.index {
            Some(list) => *list.get(i)? as usize,
            None => i,
        };
        let v: &[f64; N] = self.values.get(i.checked_mul(N)?..)?.first_chunk()?;
        Some(v.map(|v| v as f32))
    }
}

struct Body {
    points: Vec<f64>,
    corners: Vec<f64>,
    on: Option<Layer>,
    colours: Option<Layer>,
    materials: Option<Layer>,
}

#[derive(Clone)]
struct Material {
    colour: u32,
    picture: Option<Picture>,
    scale: [f32; 2],
    offset: [f32; 2],
}

struct Doc<'a, 'r> {
    objects: HashMap<Id<'a>, &'r Record<'a>>,
    /// What belongs to an object, and to which setting of it.
    parts: HashMap<Id<'a>, Vec<(Id<'a>, &'a [u8])>>,
    owner: HashMap<Id<'a>, Id<'a>>,
    near: &'r Near<'r>,
}

impl<'a, 'r> Doc<'a, 'r> {
    fn parts(&self, of: Id<'a>, kind: &'static [u8]) -> impl Iterator<Item = (Id<'a>, &'r Record<'a>, &'a [u8])> {
        let list = self.parts.get(&of).map_or(&[][..], Vec::as_slice);
        list.iter().filter_map(move |(id, setting)| Some((*id, *self.objects.get(id)?, *setting))).filter(move |(_, r, _)| r.name == kind)
    }

    /// Where a model stands: its own steps, then those of what it is in.
    fn place(&self, id: Id<'a>) -> Place {
        let mut out = HERE;
        let mut at = Some(id);
        for _ in 0..256 {
            let Some((id, r)) = at.and_then(|id| Some((id, *self.objects.get(&id)?))).filter(|(_, r)| r.name == b"Model") else { break };
            out = both(&out, &own_place(r));
            at = self.owner.get(&id).copied();
        }
        out
    }

    fn material(&self, id: Id<'a>, m: &Record<'a>, model: Id<'a>) -> Material {
        const COLOUR: [&[u8]; 6] = [b"DiffuseColor", b"Diffuse", b"Maya|baseColor", b"Maya|TEX_color_map", b"3dsMax|Parameters|base_color_map", b"3dsMax|Parameters|base_color"];
        let colour = COLOUR.iter().find_map(|n| m.setting_of::<3>(n));
        // (before version 7 a picture belongs to the model)
        let texture = self.parts(id, b"Texture").find(|(_, _, s)| COLOUR.contains(s)).or_else(|| self.parts(model, b"Texture").next());
        let mut out = Material { colour: colour.map_or(PLAIN, rgb_of), picture: None, scale: [1.0; 2], offset: [0.0; 2] };
        let Some((id, t, _)) = texture else { return out };
        // in the file itself, or beside it under one of the names it had
        let packed = self.parts(id, b"Video").find_map(|(_, v, _)| v.get(b"Content")?.text()).filter(|c| !c.is_empty());
        let names = [b"RelativeFilename".as_slice(), b"FileName", b"Filename"].into_iter().filter_map(|n| t.get(n)?.text()).map(|n| String::from_utf8_lossy(n).into_owned());
        let names: Vec<String> = names.collect();
        let first = names.first().map_or("", String::as_str);
        let image = packed.and_then(|c| {
            // (by where it is in the file: two pictures may have one name)
            self.near.kept(&format!("#{:p}", c.as_ptr()), || decode(c, first).or_else(|| decode(&crate::gltf::base64(c), first)))
        });
        let image = image.or_else(|| names.iter().find_map(|n| self.near.picture(n)));
        let tile = [b"WrapModeU", b"WrapModeV"].map(|n| if t.setting_of::<1>(n) == Some([1.0]) { Tile::Clamp } else { Tile::Wrap });
        out.picture = image.map(|image| Picture { image, tile, holes: false });
        let two = |n: &[u8]| t.setting_of::<2>(n);
        out.scale = two(b"Scaling").unwrap_or([1.0; 2]);
        out.offset = two(b"Translation").unwrap_or([0.0; 2]);
        out
    }
}

/// A turn of three angles; the axis named first turns first.
fn turn(angles: V, order: usize) -> Place {
    const AXES: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 2, 0], [1, 0, 2], [2, 0, 1], [2, 1, 0]];
    AXES.get(order).unwrap_or(&AXES[0]).iter().fold(HERE, |m, &k| {
        let mut axis = [0.0; 3];
        axis[k] = 1.0;
        both(&m, &turned_around(axis, angles[k]))
    })
}

fn own_place(m: &Record) -> Place {
    let get = |name: &[u8]| m.setting_of::<3>(name).unwrap_or([0.0; 3]);
    let back = |v: V| moved(v.map(|v| -v));
    let (around, from) = (get(b"RotationPivot"), get(b"ScalingPivot"));
    let order = m.setting_of::<1>(b"RotationOrder").map_or(0, |o| o[0] as usize);
    [
        back(from),
        scaled(m.setting_of(b"Lcl Scaling").unwrap_or([1.0; 3])),
        moved(from),
        moved(get(b"ScalingOffset")),
        back(around),
        turned_back(&turn(get(b"PostRotation"), 0)),
        turn(get(b"Lcl Rotation"), order),
        turn(get(b"PreRotation"), 0),
        moved(around),
        moved(get(b"RotationOffset")),
        moved(get(b"Lcl Translation")),
    ]
    .iter()
    .fold(HERE, |a, b| both(&a, b))
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<(Found, Up), Error> {
    let top = if data.starts_with(MAGIC) {
        let version = data.get(23..).and_then(|d| d.first_chunk()).map_or(0, |v| u32::from_le_bytes(*v));
        Binary { data, at: 27, long: version >= 7500 }.records(data.len(), 0)
    } else {
        Text { rest: data }.records(0, near)?
    };
    near.go_on()?;
    let find = |name: &'static [u8]| top.iter().filter(move |r| r.name == name).flat_map(|r| &r.inner);
    let mut doc = Doc { objects: HashMap::new(), parts: HashMap::new(), owner: HashMap::new(), near };
    let mut models = Vec::new();
    for r in find(b"Objects") {
        let Some(id) = id(r.values.first()) else { continue };
        if r.name == b"Model" {
            models.push((id, r));
        }
        doc.objects.insert(id, r);
    }
    for c in find(b"Connections") {
        let (Some(part), Some(of)) = (id(c.values.get(1)), id(c.values.get(2))) else { continue };
        let setting = if let Some(Value::Text(s)) = c.values.get(3) { *s } else { b"" };
        doc.parts.entry(of).or_default().push((part, setting));
        if doc.objects.get(&of).is_some_and(|o| o.name == b"Model") {
            doc.owner.entry(part).or_insert(of);
        }
    }
    // (the settings of the whole file, which before version 7 had another place)
    let whole = top.iter().find(|r| r.name == b"GlobalSettings").or_else(|| find(b"Objects").find(|r| r.name == b"GlobalSettings"));
    let (up, first) = match whole.and_then(|g| g.setting_of::<1>(b"UpAxis")).map(|v| v[0]) {
        Some(2.0) => (Up::Z, HERE),
        // (the drawing knows two ways up: one that lies is stood on its end)
        Some(0.0) => (Up::Y, turned_around([0.0, 0.0, 1.0], 90.0)),
        _ => (Up::Y, HERE),
    };
    let mut canvas = Canvas::new(max, near.cancel);
    let mut bodies: HashMap<*const Record, Rc<Body>> = HashMap::new();
    for (id, model) in models {
        near.go_on()?;
        let shapes = doc.parts(id, b"Geometry").map(|(_, g, _)| g).chain([model]).filter(|g| g.get(b"PolygonVertexIndex").is_some());
        let shapes: Vec<&Record> = shapes.collect();
        if shapes.is_empty() {
            continue;
        }
        let turned = turn(model.setting_of(b"GeometricRotation").unwrap_or([0.0; 3]), 0);
        let own = both(&scaled(model.setting_of(b"GeometricScaling").unwrap_or([1.0; 3])), &turned);
        let own = both(&own, &moved(model.setting_of(b"GeometricTranslation").unwrap_or([0.0; 3])));
        let place = both(&both(&own, &doc.place(id)), &first);
        let materials: Vec<Material> = doc.parts(id, b"Material").map(|(m, r, _)| doc.material(m, r, id)).collect();
        for shape in shapes {
            let body = match bodies.get(&(shape as *const Record)) {
                Some(b) => b.clone(),
                None => {
                    let b = Rc::new(Body::read(shape, near)?);
                    bodies.insert(shape, b.clone());
                    b
                }
            };
            body.draw(&place, &materials, near, &mut canvas)?;
        }
    }
    Ok((canvas.finish()?, up))
}

impl Body {
    fn read(r: &Record, near: &Near) -> Result<Body, Error> {
        let numbers = |name: &[u8]| r.get(name).map_or(Ok(Vec::new()), |r| r.numbers(near));
        Ok(Body {
            points: numbers(b"Vertices")?,
            corners: numbers(b"PolygonVertexIndex")?,
            on: Layer::read(r, b"LayerElementUV", b"UV", b"UVIndex", near)?,
            colours: Layer::read(r, b"LayerElementColor", b"Colors", b"ColorIndex", near)?,
            // (what is called an index there are the values)
            materials: Layer::read(r, b"LayerElementMaterial", b"Materials", b"", near)?,
        })
    }

    fn draw(&self, place: &Place, materials: &[Material], near: &Near, canvas: &mut Canvas) -> Result<(), Error> {
        // (most big ones are triangles only, in one colour)
        let one_material = materials.len() <= 1 || self.materials.as_ref().is_none_or(|l| matches!(l.per, Per::All));
        let triangles = self.corners.len() % 3 == 0 && self.corners.chunks_exact(3).all(|c| c[0] >= 0.0 && c[1] >= 0.0 && c[2] < 0.0);
        if triangles && one_material && self.colours.is_none() && (self.on.is_none() || materials.iter().all(|m| m.picture.is_none())) {
            let of = self.materials.as_ref().and_then(|l| l.at::<1>(0, 0, 0)).map_or(0, |m| m[0] as usize);
            let point = |c: f64| self.points.get((if c < 0.0 { -1.0 - c } else { c } as usize).saturating_mul(3)..)?.first_chunk::<3>().map(|p| put(place, p.map(|v| v as f32)));
            return canvas.many(self.corners.len() / 3, materials.get(of).map_or(PLAIN, |m| m.colour), |t| {
                let c = &self.corners[3 * t..3 * t + 3];
                Some([point(c[0])?, point(c[1])?, point(c[2])?])
            });
        }
        let (mut at, mut uv, mut own, mut face, mut whole) = (Vec::new(), Vec::new(), Vec::new(), 0, true);
        for (i, &c) in self.corners.iter().enumerate() {
            if i % 4096 == 0 {
                near.go_on()?;
            }
            // the last corner of a face is written as `-1 - point`
            let last = c < 0.0;
            let point = if last { -1.0 - c } else { c } as usize;
            match self.points.get(point.saturating_mul(3)..).and_then(|p| p.first_chunk::<3>()) {
                Some(p) => at.push(put(place, p.map(|v| v as f32))),
                None => whole = false,
            }
            uv.push(self.on.as_ref().and_then(|l| l.at::<2>(i, point, face)));
            own.push(self.colours.as_ref().and_then(|l| l.at::<4>(i, point, face)).map_or(PLAIN, |c| rgb_of([c[0], c[1], c[2]])));
            if !last {
                continue;
            }
            if whole {
                let m = self.materials.as_ref().and_then(|l| l.at::<1>(i, point, face)).map_or(0.0, |m| m[0]);
                let m = materials.get(m as usize);
                let mut skin = Skin::plain(m.map_or(PLAIN, |m| m.colour));
                let mut laid: Vec<[f32; 2]> = Vec::new();
                if let Some(m) = m
                    && let Some(p) = &m.picture
                    && uv.iter().all(Option::is_some)
                {
                    laid.extend(uv.iter().flatten().map(|v| -> [f32; 2] { std::array::from_fn(|k| v[k] * m.scale[k] + m.offset[k]) }));
                    skin = Skin { picture: Some((p, &laid)), ..Skin::plain(PLAIN) };
                } else if own.iter().any(|c| *c != PLAIN) {
                    skin = Skin { corners: Some(&own), ..Skin::plain(PLAIN) };
                }
                canvas.face(&at, skin)?;
            }
            (at.clear(), uv.clear(), own.clear());
            whole = true;
            face += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn fbx(data: &[u8]) -> Result<(Found, Up), Error> {
        read(data, &Near::new(None, &AtomicBool::new(false), 1 << 24), u64::MAX)
    }

    const TEXT: &str = r#"; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7400
}
GlobalSettings:  {
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",2
	}
}
Objects:  {
	Geometry: 10, "Geometry::", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,
1,1,0,0,1,0
		}
		PolygonVertexIndex: *7 {
			a: 0,1,2,-4,0,1,-3
		}
		Edges: *1 {
			a: 0
		}
		LayerElementMaterial: 0 {
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "IndexToDirect"
			Materials: *2 {
				a: 1,0
			}
		}
	}
	Model: 20, "Model::a", "Mesh" {
		Properties70:  {
			P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90
			P: "Lcl Scaling", "Lcl Scaling", "", "A",2,2,2
			P: "GeometricTranslation", "Vector3D", "Vector", "",1,0,0
		}
	}
	Model: 21, "Model::above", "Null" {
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,0,5
		}
	}
	Material: 30, "Material::red", "" {
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",1,0,0
		}
	}
	Material: 31, "Material::blue", "" {
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",0,0,1
		}
	}
}
Connections:  {
	;Geometry::, Model::a
	C: "OO",10,20
	C: "OO",30,20
	C: "OO",31,20
	C: "OO",20,21
	C: "OO",21,0
}
"#;

    #[test]
    fn a_text_file_with_places_and_materials() {
        assert!(is_fbx_head(TEXT.as_bytes()));
        let (f, up) = fbx(TEXT.as_bytes()).unwrap();
        assert!(up == Up::Z && f.2 == 3, "{}", f.2);
        assert_eq!(f.1, [0x0000FF, 0x0000FF, 0xFF0000]);
        // (0, 0, 0): moved to (1, 0, 0) by itself, made twice as big, turned, and lifted by what it is in
        let p = f.0[0][0];
        assert!(p[0].abs() < 1e-5 && (p[1] - 2.0).abs() < 1e-5 && p[2] == 5.0, "{p:?}");
        // cut off anywhere it is an error or fewer triangles; one in itself ends
        (0..TEXT.len()).for_each(|n| _ = fbx(&TEXT.as_bytes()[..n]));
        assert!(fbx(TEXT.replace("C: \"OO\",21,0", "C: \"OO\",21,20").as_bytes()).is_ok());
    }

    #[test]
    fn a_binary_file_with_packed_numbers() {
        fn record(out: &mut Vec<u8>, name: &str, values: &[Vec<u8>], inner: &mut dyn FnMut(&mut Vec<u8>)) {
            let at = out.len();
            let v = values.concat();
            out.extend([0; 4]);
            out.extend((values.len() as u32).to_le_bytes());
            out.extend((v.len() as u32).to_le_bytes());
            out.push(name.len() as u8);
            out.extend(name.bytes());
            out.extend(v);
            let before = out.len();
            inner(out);
            if out.len() > before {
                out.extend([0; 13]);
            }
            let end = out.len() as u32;
            out[at..at + 4].copy_from_slice(&end.to_le_bytes());
        }
        let whole = |v: i64| [&b"L"[..], &v.to_le_bytes()].concat();
        let text = |s: &str| [&b"S"[..], &(s.len() as u32).to_le_bytes(), s.as_bytes()].concat();
        let many = |kind: u8, count: u32, raw: Vec<u8>| {
            let mut packed = Vec::new();
            flate2::read::ZlibEncoder::new(raw.as_slice(), flate2::Compression::default()).read_to_end(&mut packed).unwrap();
            [&[kind][..], &count.to_le_bytes(), &1u32.to_le_bytes(), &(packed.len() as u32).to_le_bytes(), &packed].concat()
        };
        let points = many(b'd', 9, [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect());
        let corners = many(b'i', 3, [0i32, 1, -3].iter().flat_map(|v| v.to_le_bytes()).collect());
        let mut file = [MAGIC, &[0x1a, 0], &7400u32.to_le_bytes()].concat();
        record(&mut file, "Objects", &[], &mut |o| {
            record(o, "Geometry", &[whole(1), text("g"), text("Mesh")], &mut |o| {
                record(o, "Vertices", &[points.clone()], &mut |_| {});
                record(o, "PolygonVertexIndex", &[corners.clone()], &mut |_| {});
            });
            record(o, "Model", &[whole(2), text("m"), text("Mesh")], &mut |_| {});
        });
        record(&mut file, "Connections", &[], &mut |o| record(o, "C", &[text("OO"), whole(1), whole(2)], &mut |_| {}));
        assert_eq!(fbx(&file).unwrap().0.0, [[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
        (0..file.len()).for_each(|n| _ = fbx(&file[..n]));
    }
}
