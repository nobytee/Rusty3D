//! 3MF to triangles with their colours. A 3MF is a zip with one or more XML models in it: objects of triangles, objects put together
//! from others, and what of them stands where.
//!
//! Colours come from two places. The standard has materials, colours for each corner and pictures laid over the surface. The slicers
//! (Bambu Studio, OrcaSlicer, PrusaSlicer) do not use those: they say which filament a part or a painted spot is printed with, and
//! keep the filaments' colours in a settings file of their own. Both are read, and all of it ends as one colour a triangle, the only
//! thing the drawing knows: a triangle whose colour changes across it is cut into smaller ones. A painted model without such settings
//! (made to be put into a project that has the filaments) gets the user's (`crate::filament`).

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Seek};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use memchr::{memchr, memmem};
use zip::ZipArchive;

use crate::near::Near;
use crate::paint::{FINE, Found, Picture, Pictured, Tile, decode, graded, lay, mixed};
use crate::parse::{finite, number};
use crate::space::{HERE, Place, both, put};
use crate::{Error, PLAIN, Tri};

/// While a file is read a triangle's colour may also be "the filament with this number", which only the settings turn into a colour.
const FILAMENT: u32 = 1 << 24;

/// How many objects may stand in a model, and how deep they may be made of each other: a small file can name itself without end.
const MAX_PLACED: usize = 200_000;
const MAX_DEPTH: usize = 32;
/// Into how many pieces a painted triangle may be cut.
const MAX_PIECES: usize = 1 << 22;

pub fn is_3mf_head(head: &[u8]) -> bool {
    head.starts_with(b"PK\x03\x04")
}

/// Reads a whole file. `max` is the most that may be unpacked, and the most the triangles may take as a binary STL file.
pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let cancel = near.cancel;
    let zip = ZipArchive::new(Cursor::new(data)).map_err(broken)?;
    let mut pack = Pack { zip, left: max, cancel };
    let root = match pack.read("_rels/.rels")?.as_deref().and_then(|r| related(r, b"/3dmodel")) {
        Some(p) => p,
        None => "3D/3dmodel.model".into(),
    };
    let slicer = Slicer::read(&mut pack);
    let mut b = Build {
        pack,
        slicer,
        root: key(&root),
        models: HashMap::new(),
        pictures: HashMap::new(),
        fine_left: FINE,
        max_tris: (max / 36) as usize,
        placed: 0,
        count: 0,
        tris: Vec::new(),
        colours: Vec::new(),
        painted: false,
        materials: Vec::new(),
    };
    b.all()?;
    if b.tris.is_empty() {
        // a project saved for the printer only: its models are left out, the finished plates are in it
        let plate = (1..=36).find_map(|n| b.pack.read(&format!("Metadata/plate_{n}.gcode")).transpose()).transpose()?;
        if let Some(plate) = plate {
            return crate::gcode::read(&plate, near, max);
        }
    }
    b.name_filaments(near);
    // (a model without any colour is drawn as an STL is)
    if b.colours.iter().all(|c| *c == PLAIN) {
        b.colours = Vec::new();
    }
    Ok((b.tris, b.colours, b.count))
}

/// The small picture of the model that slicers put into the file, with nothing else of it read: what a list of files shows.
pub fn saved_picture(file: impl Read + Seek) -> Option<image::DynamicImage> {
    const MAX: u64 = 16 << 20;
    let mut zip = ZipArchive::new(file).ok()?;
    let mut part = |name: &str| {
        let mut out = Vec::new();
        let n = zip.by_name(name.trim_start_matches('/')).ok()?.take(MAX + 1).read_to_end(&mut out).ok()? as u64;
        (n <= MAX).then_some(out)
    };
    let named = part("_rels/.rels").and_then(|r| related(&r, b"/metadata/thumbnail"));
    let data = named.into_iter().chain(["Metadata/thumbnail.png".into(), "Metadata/plate_1.png".into()]).find_map(|n: String| part(&n))?;
    let mut reader = image::ImageReader::new(Cursor::new(data)).with_guessed_format().ok()?;
    let mut limits = image::Limits::default();
    (limits.max_image_width, limits.max_image_height, limits.max_alloc) = (Some(4096), Some(4096), Some(128 << 20));
    reader.limits(limits);
    reader.decode().ok()
}

pub(crate) fn broken(e: impl std::fmt::Display) -> Error {
    Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

struct Pack<'a> {
    zip: ZipArchive<Cursor<&'a [u8]>>,
    /// How many bytes may still be unpacked.
    left: u64,
    cancel: &'a AtomicBool,
}

impl Pack<'_> {
    fn go_on(&self) -> Result<(), Error> {
        if self.cancel.load(Ordering::Relaxed) { Err(Error::Cancelled) } else { Ok(()) }
    }

    /// A part of the package; `None` when there is none of this name.
    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, Error> {
        let name = name.trim_start_matches('/');
        // (the names of parts do not tell upper from lower case)
        let at = self.zip.index_for_name(name).or_else(|| (0..self.zip.len()).find(|&i| self.zip.name_for_index(i).is_some_and(|n| n.is_ok_and(|n| n.eq_ignore_ascii_case(name)))));
        let Some(at) = at else { return Ok(None) };
        let cancel = self.cancel;
        let mut file = self.zip.by_index(at).map_err(broken)?;
        let mut out = Vec::new();
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            // (what the zip says of a part's size is not believed: the bytes are counted as they come)
            let n = (&mut file).take((1 << 20).min(self.left.saturating_add(1))).read_to_end(&mut out)? as u64;
            if n > self.left {
                return Err(Error::TooBig);
            }
            self.left -= n;
            if n == 0 {
                return Ok(Some(out));
            }
        }
    }
}

impl Pack<'_> {
    /// The first `most` bytes of a part.
    fn start(&mut self, name: &str, most: u64) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let most = most.min(self.left);
        self.zip.by_name(name).ok()?.take(most).read_to_end(&mut out).ok()?;
        self.left -= out.len() as u64;
        Some(out)
    }
}

/// How a model's path is kept: the same however it is written.
fn key(path: &str) -> String {
    path.trim_start_matches('/').to_ascii_lowercase()
}

/// The part of the package that is this to it (the end of the relationship's name).
fn related(rels: &[u8], what: &[u8]) -> Option<String> {
    tags(rels).filter(|t| t.name == b"Relationship").find_map(|t| {
        let is_it = t.get(b"Type").is_some_and(|v| v.ends_with(what));
        is_it.then(|| t.get(b"Target").map(string)).flatten()
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// XML: only its tags and their attributes, which is all a model is made of
// ---------------------------------------------------------------------------------------------------------------------

/// WHY not an XML crate: a model is one tag for each point and triangle, millions of them, and a tree of them would take many times
/// the memory of the model.
#[derive(Clone, Copy)]
pub(crate) struct Tag<'a> {
    /// Without its namespace: the prefix is the file's own choice.
    pub name: &'a [u8],
    attrs: &'a [u8],
    after: &'a [u8],
    /// `</name>`
    pub closes: bool,
    /// `<name/>`
    empty: bool,
}

fn local(name: &[u8]) -> &[u8] {
    memchr::memrchr(b':', name).map_or(name, |i| &name[i + 1..])
}

pub(crate) fn tags(data: &[u8]) -> impl Iterator<Item = Tag<'_>> {
    let mut rest = data;
    std::iter::from_fn(move || {
        loop {
            rest = &rest[memchr(b'<', rest)? + 1..];
            let skip = match rest {
                [b'!', b'-', b'-', ..] => Some(b"-->".as_slice()),
                [b'!', b'[', ..] => Some(b"]]>".as_slice()),
                [b'!' | b'?', ..] => Some(b">".as_slice()),
                _ => None,
            };
            if let Some(end) = skip {
                rest = &rest[memmem::find(rest, end)? + end.len()..];
                continue;
            }
            // (a `>` inside quotes does not end the tag)
            let mut quote = 0;
            let end = rest.iter().position(|&b| {
                match b {
                    b'"' | b'\'' if quote == 0 => quote = b,
                    _ if b == quote => quote = 0,
                    b'>' => return quote == 0,
                    _ => {}
                }
                false
            })?;
            let (tag, after) = (&rest[..end], &rest[end + 1..]);
            rest = after;
            let (closes, tag) = tag.strip_prefix(b"/").map_or((false, tag), |t| (true, t));
            let (empty, tag) = tag.strip_suffix(b"/").map_or((false, tag), |t| (true, t));
            let (name, attrs) = tag.split_at(tag.iter().position(u8::is_ascii_whitespace).unwrap_or(tag.len()));
            return Some(Tag { name: local(name), attrs, after, closes, empty });
        }
    })
}

impl<'a> Tag<'a> {
    /// What is written behind it, up to the next tag.
    pub fn text(&self) -> &'a [u8] {
        &self.after[..memchr(b'<', self.after).unwrap_or(self.after.len())]
    }

    fn attrs(&self) -> impl Iterator<Item = (&'a [u8], &'a [u8])> + use<'a> {
        let mut rest = self.attrs;
        std::iter::from_fn(move || {
            let eq = memchr(b'=', rest)?;
            let name = rest[..eq].trim_ascii();
            let value = rest[eq + 1..].trim_ascii_start();
            let quote = *value.first()?;
            let value = &value[1..];
            let end = memchr(quote, value)?;
            rest = &value[end + 1..];
            Some((local(name), &value[..end]))
        })
    }

    pub fn get(&self, name: &[u8]) -> Option<&'a [u8]> {
        self.attrs().find(|(k, _)| *k == name).map(|(_, v)| v)
    }

    pub fn int(&self, name: &[u8]) -> Option<u32> {
        int(self.get(name)?)
    }
}

fn int(v: &[u8]) -> Option<u32> {
    std::str::from_utf8(v.trim_ascii()).ok()?.parse().ok()
}

fn ints(v: &[u8]) -> impl Iterator<Item = u32> + '_ {
    v.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty()).map(|w| int(w).unwrap_or(u32::MAX))
}

fn string(v: &[u8]) -> String {
    String::from_utf8_lossy(v).replace("&amp;", "&")
}

/// `#RRGGBB` or `#RRGGBBAA`. How far one can see through it is left out: the drawing has solid bodies only.
fn colour(v: &[u8]) -> Option<u32> {
    let hex = std::str::from_utf8(v.trim_ascii()).ok()?.strip_prefix('#')?;
    if !matches!(hex.len(), 6 | 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(&hex[..6], 16).ok()
}

// ---------------------------------------------------------------------------------------------------------------------
// The slicers' own settings
// ---------------------------------------------------------------------------------------------------------------------

/// A part of an object: which filament it is printed with (0: the object's), and whether it is one at all. A slicer also keeps the
/// bodies here that only change settings where they stand, cut a hole, or forbid supports.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    filament: u32,
    solid: bool,
}

#[derive(Default)]
struct Slicer {
    /// The filaments' colours; empty when no slicer wrote the file.
    filaments: Vec<u32>,
    objects: HashMap<u32, u32>,
    /// Bambu Studio and OrcaSlicer: by the object and the component of it.
    parts: HashMap<(u32, u32), Part>,
    /// PrusaSlicer keeps an object as one mesh; its parts are runs of triangles, first and last.
    runs: HashMap<u32, Vec<(u32, u32, Part)>>,
}

impl Slicer {
    /// (a settings file that cannot be read leaves the model without its colours, not without a preview)
    fn read(pack: &mut Pack) -> Slicer {
        let mut part = |name| pack.read(name).ok().flatten();
        let mut s = Slicer::default();
        if let Some(d) = part("Metadata/project_settings.config") {
            s.filaments = json_colours(&d);
            if let Some(d) = part("Metadata/model_settings.config") {
                s.read_parts(&d);
            }
        } else if let Some(d) = part("Metadata/Slic3r_PE.config") {
            s.filaments = ini_colours(&d);
            if let Some(d) = part("Metadata/Slic3r_PE_model.config") {
                s.read_parts(&d);
            }
        } else if let Some(d) = part("Metadata/model_settings.config") {
            s.read_parts(&d);
        }
        if s.filaments.iter().all(|c| *c == PLAIN) {
            s.filaments = elsewhere(pack);
        }
        s
    }

    fn read_parts(&mut self, data: &[u8]) {
        let mut object = None;
        // (the part's number, or its first and last triangle)
        let mut open: Option<(Option<u32>, Option<(u32, u32)>, Part)> = None;
        for t in tags(data) {
            match (t.name, t.closes) {
                (b"object", false) => object = t.int(b"id"),
                (b"object", true) => object = None,
                (b"part" | b"volume", false) => {
                    let solid = t.get(b"subtype").is_none_or(|s| s == b"normal_part");
                    open = Some((t.int(b"id"), t.int(b"firstid").zip(t.int(b"lastid")), Part { filament: 0, solid }));
                }
                (b"part" | b"volume", true) => {
                    if let (Some(o), Some((id, run, part))) = (object, open.take()) {
                        match (run, id) {
                            (Some((first, last)), _) => self.runs.entry(o).or_default().push((first, last, part)),
                            (None, Some(id)) => _ = self.parts.insert((o, id), part),
                            _ => {}
                        }
                    }
                }
                (b"metadata", false) => {
                    let value = t.get(b"value").unwrap_or_default();
                    match (t.get(b"key").unwrap_or_default(), &mut open, object) {
                        (b"extruder", Some((_, _, part)), _) => part.filament = int(value).unwrap_or(0),
                        (b"extruder", None, Some(o)) => _ = self.objects.insert(o, int(value).unwrap_or(0)),
                        (b"volume_type", Some((_, _, part)), _) => part.solid = value == b"ModelPart",
                        (b"modifier", Some((_, _, part)), _) if value == b"1" => part.solid = false,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

}

/// The filaments' colours from wherever else in the package a slicer left them: each of them, and each of their versions, has places of its
/// own, so all settings are looked through for the names they use.
fn elsewhere(pack: &mut Pack) -> Vec<u32> {
    const MOST: u64 = 8 << 20;
    let mut names: Vec<String> = pack.zip.file_names().filter_map(|n| n.ok()).map(|n| n.to_string()).filter(|n| n.to_ascii_lowercase().starts_with("metadata/")).collect();
    names.sort_unstable();
    let ends = |n: &str, with: &[&str]| with.iter().any(|w| n.to_ascii_lowercase().ends_with(w));
    // (settings before finished plates: these are large, and only name the filaments they use)
    let settings = names.iter().filter(|n| ends(n, &[".config", ".ini", ".json", ".xml", ".txt"]));
    for name in settings.chain(names.iter().filter(|n| ends(n, &[".gcode"]))).take(64) {
        let Some(d) = pack.start(name, if ends(name, &[".gcode"]) { 1 << 20 } else { MOST }) else { continue };
        for found in [json_colours(&d), ini_colours(&d), used_colours(&d), plate_colours(&d)] {
            if found.iter().any(|c| *c != PLAIN) {
                return found;
            }
        }
    }
    Vec::new()
}

/// A colour for each number from 1 on; those between that have none are [`PLAIN`].
fn numbered(list: impl Iterator<Item = (u32, u32)>) -> Vec<u32> {
    let mut out = Vec::new();
    for (n, c) in list.filter(|(n, _)| (1..=256).contains(n)) {
        out.resize(out.len().max(n as usize), PLAIN);
        out[n as usize - 1] = c;
    }
    out
}

/// `<filament id="2" type="PLA" color="#00AE42"/>`: what a plate was cut into layers for (Bambu Studio, OrcaSlicer).
fn used_colours(data: &[u8]) -> Vec<u32> {
    if memmem::find(data, b"<filament ").is_none() {
        return Vec::new();
    }
    numbered(tags(data).filter(|t| t.name == b"filament").filter_map(|t| Some((t.int(b"id")?, colour(t.get(b"color")?)?))))
}

/// `"filament_colors": ["#00AE42"], "filament_ids": [1]`, the numbers from 0 on: the same for the picture of a plate.
fn plate_colours(data: &[u8]) -> Vec<u32> {
    if memmem::find(data, b"\"filament_colors\"").is_none() {
        return Vec::new();
    }
    let read = || {
        let v: serde_json::Value = serde_json::from_slice(data).ok()?;
        let (colours, ids) = (v.get("filament_colors")?.as_array()?, v.get("filament_ids").and_then(|i| i.as_array()));
        let nth = |i: usize| ids.map_or(Some(i as u64), |ids| ids.get(i)?.as_u64());
        Some(numbered(colours.iter().enumerate().filter_map(|(i, c)| Some((u32::try_from(nth(i)?).ok()?.checked_add(1)?, colour(c.as_str()?.as_bytes())?)))))
    };
    read().unwrap_or_default()
}

fn unquoted(v: &[u8]) -> &[u8] {
    v.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")).unwrap_or(v)
}

/// `"filament_colour": ["#FFFFFF", "#0A2CA5"]` in the project's JSON; the extruders' own colours if it has only those.
fn json_colours(data: &[u8]) -> Vec<u32> {
    let list = |name: &[u8]| {
        let rest = &data[memmem::find(data, name)? + name.len()..];
        let rest = rest.trim_ascii_start().strip_prefix(b":")?.trim_ascii_start().strip_prefix(b"[")?;
        let list = &rest[..memchr(b']', rest)?];
        Some(list.split(|b| *b == b'"').skip(1).step_by(2).map(|c| colour(c).unwrap_or(PLAIN)).collect::<Vec<_>>())
    };
    let any = |v: &Vec<u32>| v.iter().any(|c| *c != PLAIN);
    [b"\"filament_colour\"".as_slice(), b"\"extruder_colour\""].iter().filter_map(|n| list(n)).find(any).unwrap_or_default()
}

/// `; extruder_colour = #FF8000;""` and `; filament_colour = ...`: the first where the user gave one, else the second.
pub(crate) fn ini_colours(data: &[u8]) -> Vec<u32> {
    let list = |name: &str| -> Vec<u32> {
        let value = data.split(|b| *b == b'\n').find_map(|l| {
            let l = l.trim_ascii_start();
            let l = l.strip_prefix(b";").unwrap_or(l).trim_ascii_start().strip_prefix(name.as_bytes())?;
            l.trim_ascii_start().strip_prefix(b"=")
        });
        value.unwrap_or_default().split(|b| *b == b';').map(|c| colour(unquoted(c.trim_ascii())).unwrap_or(PLAIN)).collect()
    };
    let (own, filament) = (list("extruder_colour"), list("filament_colour"));
    let at = |v: &[u32], i: usize| v.get(i).copied().unwrap_or(PLAIN);
    (0..own.len().max(filament.len())).map(|i| if at(&own, i) == PLAIN { at(&filament, i) } else { at(&own, i) }).collect()
}

impl Build<'_> {
    /// Gives what is printed with a filament that filament's colour: the slicer's, or, if the file has none, that of the material with
    /// this number, or the one it has for every such file (`crate::filament`; these are noted in `near`, so that the user can change them).
    fn name_filaments(&mut self, near: &Near) {
        let mut used: Vec<u32> = Vec::new();
        for c in self.colours.iter().filter(|c| is_filament(**c)) {
            let n = *c & !FILAMENT;
            if !used.contains(&n) {
                used.push(n);
            }
        }
        used.sort_unstable();
        // (a model of one filament nobody named is one without colours)
        let bare = !self.painted && used.len() < 2;
        let materials = !bare && used.last().is_some_and(|n| *n as usize <= self.materials.len());
        let mut colours = HashMap::new();
        for n in used {
            let nth = |all: &[u32]| all.get((n as usize).wrapping_sub(1)).copied().filter(|c| *c != PLAIN);
            let colour = match nth(&self.slicer.filaments).or_else(|| nth(&self.materials).filter(|_| materials)) {
                Some(c) => c,
                None if bare => PLAIN,
                None => near.unnamed(n),
            };
            colours.insert(n, colour);
        }
        for c in self.colours.iter_mut().filter(|c| is_filament(**c)) {
            *c = colours[&(*c & !FILAMENT)];
        }
    }
}

fn is_filament(c: u32) -> bool {
    c != PLAIN && c & FILAMENT != 0
}

// ---------------------------------------------------------------------------------------------------------------------
// One model of the package
// ---------------------------------------------------------------------------------------------------------------------

fn place(v: Option<&[u8]>) -> Place {
    let read = || {
        let mut rest = v?;
        let mut m = HERE;
        for x in m.iter_mut().flatten() {
            (*x, rest) = number(rest)?;
        }
        Some(m)
    };
    read().unwrap_or(HERE)
}

struct Placed {
    object: u32,
    /// The model it is in, when that is another one.
    path: Option<String>,
    at: Place,
}

impl Placed {
    fn new(t: &Tag) -> Option<Placed> {
        Some(Placed { object: t.int(b"objectid")?, path: t.get(b"path").map(|p| key(&string(p))), at: place(t.get(b"transform")) })
    }
}

#[derive(Default)]
struct Object {
    /// A body that is not to be made: what a slicer keeps for its settings.
    other: bool,
    /// Its triangles before any was cut for its colours.
    count: usize,
    tris: Vec<Tri>,
    /// One for each triangle: a colour, [`PLAIN`], or a [`FILAMENT`].
    colours: Vec<u32>,
    components: Vec<Placed>,
}

#[derive(Default)]
struct Model {
    objects: HashMap<u32, Object>,
    items: Vec<Placed>,
}

/// One entry of a list of properties: its colour, and its place on the list's picture.
#[derive(Clone, Copy)]
struct Look {
    colour: u32,
    uv: Option<[f32; 2]>,
}

#[derive(Default)]
struct Group {
    looks: Vec<Look>,
    picture: Option<u32>,
}

/// A triangle painted in a slicer. The brush halves the triangle's sides again and again, and the text is that tree, a hex digit for
/// each step, from its END: the lower two bits say how many sides are halved, the upper two at which corner that starts, or, in a
/// piece that is not cut further, its filament (0: not painted; 3 and more go on in the next digit). A piece's own pieces come last
/// one first. `None`: the text ends too early, or never.
fn painted(tree: &[u8], t: Tri, colour: u32, out: &mut Vec<(Tri, u32)>) -> Option<()> {
    let mut digits = tree.iter().rev().map(|b| (*b as char).to_digit(16));
    // (a stack of its own, not recursion: how deep it goes is the file's word)
    let mut open = vec![t];
    while let Some(t) = open.pop() {
        let code = digits.next()??;
        let from = (code >> 2) as usize;
        if code & 3 == 0 {
            let n = match from {
                3 => match digits.next()?? {
                    15 => digits.next()?? + 18,
                    n => n + 3,
                },
                n => n as u32,
            };
            out.push((t, if n == 0 { colour } else { FILAMENT | n }));
            continue;
        }
        if from > 2 || out.len() > MAX_PIECES {
            return None;
        }
        let [a, b, c]: Tri = std::array::from_fn(|k| t[(from + k) % 3]);
        let half = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| a[k] * 0.5 + b[k] * 0.5) };
        let (ab, bc, ca) = (half(a, b), half(b, c), half(c, a));
        // (the last one pushed is the first one read)
        match code & 3 {
            1 => open.extend([[a, b, bc], [bc, c, a]]),
            2 => open.extend([[a, ab, ca], [ab, b, ca], [b, c, ca]]),
            _ => open.extend([[a, ab, ca], [ab, b, bc], [bc, c, ca], [ab, bc, ca]]),
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------------------------------------------------
// The whole
// ---------------------------------------------------------------------------------------------------------------------

struct Build<'a> {
    pack: Pack<'a>,
    slicer: Slicer,
    root: String,
    models: HashMap<String, Arc<Model>>,
    pictures: HashMap<String, Option<Arc<image::RgbaImage>>>,
    fine_left: usize,
    max_tris: usize,
    placed: usize,
    count: usize,
    tris: Vec<Tri>,
    colours: Vec<u32>,
    /// Something of it has a filament of its own, not only its object.
    painted: bool,
    /// The first list of materials or colours in the file.
    materials: Vec<u32>,
}

impl Build<'_> {
    fn all(&mut self) -> Result<(), Error> {
        let root = self.root.clone();
        let model = self.model(&root)?;
        for i in &model.items {
            self.add(i, &root, &HERE, None, 0)?;
        }
        if self.tris.is_empty() {
            // nothing is said to stand anywhere: the objects that are no part of another one
            let parts: HashSet<u32> = model.objects.values().flat_map(|o| &o.components).map(|c| c.object).collect();
            let mut alone: Vec<u32> = model.objects.keys().copied().filter(|id| !parts.contains(id)).collect();
            alone.sort_unstable();
            for object in alone {
                self.add(&Placed { object, path: None, at: HERE }, &root, &HERE, None, 0)?;
            }
        }
        Ok(())
    }

    fn model(&mut self, path: &str) -> Result<Arc<Model>, Error> {
        if let Some(m) = self.models.get(path) {
            return Ok(m.clone());
        }
        let m = match self.pack.read(path)? {
            Some(data) => self.parse(&data, path == self.root)?,
            None => Model::default(),
        };
        let m = Arc::new(m);
        self.models.insert(path.to_string(), m.clone());
        Ok(m)
    }

    /// Adds an object where it stands. `whole`: the object it is a part of, and that one's filament.
    fn add(&mut self, p: &Placed, from: &str, outer: &Place, whole: Option<(u32, u32)>, depth: usize) -> Result<(), Error> {
        self.placed += 1;
        if self.placed > MAX_PLACED {
            return Err(Error::TooBig);
        }
        self.pack.go_on()?;
        let path = p.path.as_deref().unwrap_or(from);
        let model = self.model(path)?;
        let Some(object) = model.objects.get(&p.object).filter(|o| !o.other) else { return Ok(()) };
        let (top, mut filament) = whole.unwrap_or_else(|| (p.object, self.slicer.objects.get(&p.object).copied().unwrap_or(0).max(1)));
        if whole.is_some()
            && let Some(part) = self.slicer.parts.get(&(top, p.object))
        {
            if !part.solid {
                return Ok(());
            }
            if part.filament > 0 {
                filament = part.filament;
            }
        }
        let at = both(&p.at, outer);
        if self.tris.len() + object.tris.len() > self.max_tris {
            return Err(Error::TooBig);
        }
        self.count += object.count;
        for (t, c) in object.tris.iter().zip(&object.colours) {
            let t = t.map(|p| put(&at, p));
            if finite(&t) {
                self.tris.push(t);
                // (which colour a filament has: see `name_filaments`)
                self.colours.push(if *c == PLAIN { FILAMENT | filament & 0xffff } else { *c });
                self.painted |= is_filament(*c);
            }
        }
        if depth < MAX_DEPTH {
            for c in &object.components {
                self.add(c, path, &at, Some((top, filament)), depth + 1)?;
            }
        }
        Ok(())
    }

    fn picture(&mut self, path: &str) -> Result<Option<Arc<image::RgbaImage>>, Error> {
        if let Some(p) = self.pictures.get(path) {
            return Ok(p.clone());
        }
        let p = self.pack.read(path)?.and_then(|d| decode(&d, path));
        self.pictures.insert(path.to_string(), p.clone());
        Ok(p)
    }

    fn parse(&mut self, data: &[u8], is_root: bool) -> Result<Model, Error> {
        let mut model = Model::default();
        let mut groups: HashMap<u32, Group> = HashMap::new();
        let mut pictures: HashMap<u32, Picture> = HashMap::new();
        // the list being read, and what it is made from: a list of materials and which of them, or lists laid over each other
        let mut group: Option<(u32, Group)> = None;
        let mut made_from: (Vec<u32>, Vec<u32>) = Default::default();

        let mut object: Option<(u32, Object)> = None;
        let mut property: (Option<u32>, Option<u32>) = (None, None);
        let mut runs: Vec<(u32, u32, Part)> = Vec::new();
        let mut points: Vec<[f32; 3]> = Vec::new();
        let mut count = 0u32;
        let mut pieces: Vec<(Tri, u32)> = Vec::new();
        // triangles with a picture on them wait for the end of their object: how finely they are cut depends on how many there are
        let mut pictured: Vec<Pictured> = Vec::new();

        for (i, t) in tags(data).enumerate() {
            if i % (1 << 16) == 0 {
                self.pack.go_on()?;
            }
            if t.closes {
                match t.name {
                    b"object" => {
                        if let Some((id, mut o)) = object.take() {
                            lay(std::mem::take(&mut pictured), &mut self.fine_left, self.pack.cancel, &mut o.tris, &mut o.colours);
                            self.pack.go_on()?;
                            model.objects.insert(id, o);
                        }
                    }
                    b"basematerials" | b"colorgroup" | b"texture2dgroup" | b"compositematerials" | b"multiproperties" => {
                        if self.materials.is_empty()
                            && let Some((_, g)) = &group
                        {
                            self.materials = g.looks.iter().map(|l| l.colour).take_while(|c| *c != PLAIN).collect();
                        }
                        groups.extend(group.take());
                    }
                    _ => {}
                }
                continue;
            }
            match t.name {
                b"vertex" if object.is_some() => {
                    let mut p = [f32::NAN; 3];
                    for (k, v) in t.attrs() {
                        if let [axis @ b'x'..=b'z'] = k {
                            p[(axis - b'x') as usize] = number(v).map_or(f32::NAN, |n| n.0);
                        }
                    }
                    points.push(p);
                }
                b"triangle" => {
                    let Some((_, o)) = &mut object else { continue };
                    let (mut v, mut p) = ([None; 3], [None; 3]);
                    let (mut pid, mut tree) = (None, b"".as_slice());
                    for (k, value) in t.attrs() {
                        match k {
                            [b'v', n @ b'1'..=b'3'] => v[(n - b'1') as usize] = int(value),
                            [b'p', n @ b'1'..=b'3'] => p[(n - b'1') as usize] = int(value),
                            b"pid" => pid = int(value),
                            b"paint_color" | b"mmu_segmentation" => tree = value,
                            _ => {}
                        }
                    }
                    count += 1;
                    let mut plain = PLAIN;
                    if let Some((_, _, part)) = runs.iter().find(|(first, last, _)| (*first..=*last).contains(&(count - 1))) {
                        if !part.solid {
                            continue;
                        }
                        if part.filament > 0 {
                            plain = FILAMENT | part.filament & 0xffff;
                        }
                    }
                    let corner = |i: Option<u32>| points.get(i? as usize).copied();
                    let (Some(a), Some(b), Some(c)) = (corner(v[0]), corner(v[1]), corner(v[2])) else { continue };
                    let tri = [a, b, c];
                    if !finite(&tri) {
                        continue;
                    }
                    o.count += 1;
                    let first = p[0].or(property.1);
                    let looks = pid.or(property.0).and_then(|id| groups.get(&id)).and_then(|g| {
                        let at = |i: Option<u32>| g.looks.get(i.or(first)? as usize).copied();
                        Some((g.picture, [at(p[0])?, at(p[1])?, at(p[2])?]))
                    });
                    if let Some((_, l)) = looks
                        && l[0].colour != PLAIN
                    {
                        plain = l[0].colour;
                    }
                    if !tree.is_empty() {
                        pieces.clear();
                        if painted(tree, tri, plain, &mut pieces).is_none() {
                            pieces.clear();
                            pieces.push((tri, plain));
                        }
                        o.tris.extend(pieces.iter().map(|p| p.0));
                        o.colours.extend(pieces.iter().map(|p| p.1));
                    } else if let Some((Some(picture), l)) = looks
                        && let Some(picture) = pictures.get(&picture)
                        && let (Some(a), Some(b), Some(c)) = (l[0].uv, l[1].uv, l[2].uv)
                    {
                        pictured.push(Pictured { tri, uv: [a, b, c], picture: picture.clone(), under: Some(plain), tint: PLAIN });
                    } else {
                        let l = looks.map_or([plain; 3], |(_, l)| l.map(|l| if l.colour == PLAIN { plain } else { l.colour }));
                        graded(&tri, l, &mut self.fine_left, |t, c| {
                            o.tris.push(t);
                            o.colours.push(c);
                        });
                    }
                    if o.tris.len() + pictured.len() > self.max_tris {
                        return Err(Error::TooBig);
                    }
                }
                b"object" => {
                    let Some(id) = t.int(b"id") else { continue };
                    property = (t.int(b"pid"), t.int(b"pindex"));
                    points.clear();
                    pictured.clear();
                    count = 0;
                    // (the settings speak of the first model's objects)
                    runs = if is_root { self.slicer.runs.get(&id).cloned().unwrap_or_default() } else { Vec::new() };
                    if !t.empty {
                        object = Some((id, Object { other: t.get(b"type") == Some(b"other"), ..Default::default() }));
                    }
                }
                b"component" => {
                    if let Some((_, o)) = &mut object {
                        o.components.extend(Placed::new(&t));
                    }
                }
                b"item" => model.items.extend(Placed::new(&t)),

                b"basematerials" | b"colorgroup" | b"texture2dgroup" | b"compositematerials" | b"multiproperties" => {
                    let Some(id) = t.int(b"id") else { continue };
                    let list = |name: &[u8]| -> Vec<u32> { ints(t.get(name).unwrap_or_default()).collect() };
                    let mut g = Group { looks: Vec::new(), picture: t.int(b"texid") };
                    made_from = match t.name {
                        b"compositematerials" => (list(b"matid"), list(b"matindices")),
                        _ => (list(b"pids"), Vec::new()),
                    };
                    if t.name == b"multiproperties" {
                        g.picture = made_from.0.iter().rev().find_map(|id| groups.get(id)?.picture);
                    }
                    group = Some((id, g));
                }
                b"base" | b"color" | b"tex2coord" | b"composite" | b"multi" => {
                    let Some((_, g)) = &mut group else { continue };
                    let mut look = Look { colour: PLAIN, uv: None };
                    match t.name {
                        b"base" => look.colour = t.get(b"displaycolor").and_then(colour).unwrap_or(PLAIN),
                        b"color" => look.colour = t.get(b"color").and_then(colour).unwrap_or(PLAIN),
                        b"tex2coord" => {
                            let at = |name: &[u8]| t.get(name).and_then(number).map_or(0.0, |n| n.0);
                            look.uv = Some([at(b"u"), at(b"v")]);
                        }
                        b"composite" => {
                            let from = made_from.0.first().and_then(|id| groups.get(id));
                            let mut shares = t.get(b"values").unwrap_or_default();
                            look.colour = mixed(made_from.1.iter().map_while(|i| {
                                let share;
                                (share, shares) = number(shares)?;
                                Some((from?.looks.get(*i as usize).map_or(PLAIN, |l| l.colour), share.max(0.0)))
                            }));
                        }
                        // the uppermost colour, and the picture over it
                        _ => {
                            for (id, i) in made_from.0.iter().zip(ints(t.get(b"pindices").unwrap_or_default()).chain(std::iter::repeat(0))) {
                                let Some(l) = groups.get(id).and_then(|g| g.looks.get(i as usize)) else { continue };
                                if l.colour != PLAIN {
                                    look.colour = l.colour;
                                }
                                look.uv = l.uv.or(look.uv);
                            }
                        }
                    }
                    g.looks.push(look);
                }
                b"texture2d" => {
                    let (Some(id), Some(path)) = (t.int(b"id"), t.get(b"path")) else { continue };
                    let tile = [b"tilestyleu", b"tilestylev"].map(|k| match t.get(k) {
                        Some(b"mirror") => Tile::Mirror,
                        Some(b"clamp" | b"none") => Tile::Clamp,
                        _ => Tile::Wrap,
                    });
                    if let Some(image) = self.picture(&string(path))? {
                        pictures.insert(id, Picture { image, tile, holes: true });
                    }
                }
                _ => {}
            }
        }
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    const RED: u32 = 0xff0000;
    const BLUE: u32 = 0x0000ff;

    fn pack(parts: &[(&str, &[u8])]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, data) in parts {
            z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    fn open(parts: &[(&str, &[u8])]) -> Result<Found, Error> {
        // (no limit at all is one, too)
        from(&pack(parts), u64::MAX, &AtomicBool::new(false))
    }

    fn from(data: &[u8], max: u64, cancel: &AtomicBool) -> Result<Found, Error> {
        read(data, &Near::new(None, cancel, max), max)
    }

    fn model(resources: &str, build: &str) -> String {
        format!("<?xml version=\"1.0\"?>\n<!-- <item objectid=\"9\"/> --><model unit=\"millimeter\"><resources>{resources}</resources><build>{build}</build></model>")
    }

    /// An object with one square of two triangles, each with these attributes besides its corners.
    fn square(id: u32, more: &str, first: &str, second: &str) -> String {
        format!(
            "<object id=\"{id}\" {more}><mesh><vertices><vertex x=\"0\" y=\"0\" z=\"0\"/><vertex x=\"4\" y=\"0\" z=\"0\"/><vertex x=\"4\" y=\"4\" z=\"0\"/><vertex x='0' y='4' z='0' /></vertices>\
             <triangles><triangle v1=\"0\" v2=\"1\" v3=\"2\" {first}/><triangle v1=\"0\" v2=\"2\" v3=\"3\" {second}/></triangles></mesh></object>"
        )
    }

    fn area(tris: &[Tri]) -> f32 {
        tris.iter().map(|[a, b, c]| ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.0).sum()
    }

    /// The area drawn in each colour, largest number first.
    fn areas(m: &Found) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (t, c) in m.0.iter().zip(&m.1) {
            match out.iter_mut().find(|o| o.0 == *c) {
                Some(o) => o.1 += area(&[*t]),
                None => out.push((*c, area(&[*t]))),
            }
        }
        out.sort_by_key(|o| std::cmp::Reverse(o.0));
        out
    }

    #[test]
    fn objects_stand_where_the_build_puts_them() {
        let parts = square(1, "", "", "")
            + "<object id=\"2\"><components><component objectid=\"1\" transform=\"1 0 0 0 1 0 0 0 1 10 0 0\"/><component objectid=\"1\"/></components></object>\
               <object id=\"3\" type=\"other\"><components><component objectid=\"1\"/></components></object>";
        // turned a quarter around Z, then moved up
        let build = "<item objectid=\"2\" transform=\"0 1 0 -1 0 0 0 0 1 0 0 5\"/><item objectid=\"3\"/><item objectid=\"77\"/>";
        let (tris, colours, count) = open(&[("3D/3dmodel.model", model(&parts, build).as_bytes())]).unwrap();
        assert_eq!((tris.len(), colours.len(), count), (4, 0, 4));
        assert_eq!(tris[0], [[0.0, 10.0, 5.0], [0.0, 14.0, 5.0], [-4.0, 14.0, 5.0]]);
        assert_eq!(tris[2], [[0.0, 0.0, 5.0], [0.0, 4.0, 5.0], [-4.0, 4.0, 5.0]]);
        // without a build: what is no part of another object, once
        assert_eq!(open(&[("3D/3dmodel.model", model(&parts, "").as_bytes())]).unwrap().0.len(), 4);
        // the model has a name of its own, and its parts lie in another one
        let rels = b"<Relationships><Relationship Target=\"/3D/Main.model\" Id=\"r\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/></Relationships>";
        let main = model("<object id=\"8\"><components><component p:path=\"/3D/Objects/a.model\" objectid=\"1\"/></components></object>", "<item objectid=\"8\"/>");
        let found = open(&[("_rels/.rels", rels), ("3D/main.model", main.as_bytes()), ("3D/Objects/a.model", model(&parts, "").as_bytes())]).unwrap();
        assert_eq!(found.0.len(), 2);
    }

    #[test]
    fn the_standards_colours() {
        let lists = "<basematerials id=\"5\"><base name=\"a\" displaycolor=\"#FF0000\"/><base name=\"b\" displaycolor=\"#0000FF80\"/></basematerials>\
                     <m:colorgroup id=\"6\"><m:color color=\"#00FF00\"/><m:color color=\"#000000\"/></m:colorgroup>\
                     <m:compositematerials id=\"7\" matid=\"5\" matindices=\"0 1\"><m:composite values=\"0.5 0.5\"/></m:compositematerials>\
                     <m:multiproperties id=\"8\" pids=\"5 6\"><m:multi pindices=\"0 1\"/><m:multi pindices=\"1\"/></m:multiproperties>";
        let read = |more: &str, first: &str, second: &str| areas(&open(&[("3D/3dmodel.model", model(&(lists.to_string() + &square(1, more, first, second)), "<item objectid=\"1\"/>").as_bytes())]).unwrap());
        // the object's own, and a triangle's instead
        assert_eq!(read("pid=\"5\" pindex=\"0\"", "", "pid=\"5\" p1=\"1\""), [(RED, 8.0), (BLUE, 8.0)]);
        assert_eq!(read("", "pid=\"7\" p1=\"0\"", ""), [(PLAIN, 8.0), (0x800080, 8.0)]);
        assert_eq!(read("pid=\"8\" pindex=\"0\"", "", "p1=\"1\""), [(0x00ff00, 8.0), (0, 8.0)]);
        // a list or a colour that is not there
        assert_eq!(read("pid=\"5\" pindex=\"9\"", "pid=\"55\" p1=\"0\"", ""), []);
        // from green to black: many steps between, half of the light in all, and nothing lost
        let green = read("", "pid=\"6\" p1=\"0\" p2=\"1\" p3=\"1\"", "pid=\"6\" p1=\"0\"");
        assert!(green.len() > 12, "{green:?}");
        assert!((green.iter().map(|g| g.1).sum::<f32>() - 16.0).abs() < 1e-3);
        let light: f32 = green.iter().map(|(c, a)| (c >> 8) as f32 / 255.0 * a).sum();
        assert!((light - 8.0 - 8.0 / 3.0).abs() < 0.05, "{light}");
    }

    #[test]
    fn a_picture_lies_the_right_way_up() {
        // red over blue, the right half of the red see-through
        let mut img = image::RgbaImage::from_pixel(64, 64, image::Rgba([0, 0, 255, 255]));
        for (x, y, p) in img.enumerate_pixels_mut() {
            if y < 32 {
                *p = image::Rgba([255, 0, 0, if x < 32 { 255 } else { 0 }]);
            }
        }
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let lists = "<m:texture2d id=\"3\" path=\"/3D/Textures/a.png\" contenttype=\"image/png\"/><m:texture2dgroup id=\"4\" texid=\"3\">\
                     <m:tex2coord u=\"0\" v=\"0\"/><m:tex2coord u=\"1\" v=\"0\"/><m:tex2coord u=\"1\" v=\"1\"/><m:tex2coord u=\"0\" v=\"1\"/></m:texture2dgroup>";
        let whole = model(&(lists.to_string() + &square(1, "", "pid=\"4\" p1=\"0\" p2=\"1\" p3=\"2\"", "pid=\"4\" p1=\"0\" p2=\"2\" p3=\"3\"")), "<item objectid=\"1\"/>");
        let m = open(&[("3D/3dmodel.model", whole.as_bytes()), ("3D/Textures/a.png", &png)]).unwrap();
        let a = areas(&m);
        // (many small ones are drawn, but the file has two)
        assert!(m.2 == 2 && m.0.len() > 100);
        for (got, want) in a.iter().zip([(PLAIN, 4.0), (RED, 4.0), (BLUE, 8.0)]) {
            assert!(got.0 == want.0 && (got.1 - want.1).abs() < 0.4, "{a:?}");
        }
        let blue_is_low = m.0.iter().zip(&m.1).filter(|(_, c)| **c == BLUE).all(|(t, _)| t.iter().map(|p| p[1]).sum::<f32>() / 3.0 < 2.3);
        assert!(a.len() == 3 && blue_is_low);
        // one that is missing or broken: the shape alone
        assert_eq!(open(&[("3D/3dmodel.model", whole.as_bytes()), ("3D/Textures/a.png", b"no picture")]).unwrap().0.len(), 2);
    }

    #[test]
    fn bambu_studios_and_orcaslicers_filaments() {
        let settings = br##"{ "filament_colour_type": ["1"], "filament_colour": [ "#FF0000", "#0000FF", "#00FF00FF" ], "x": 1 }"##;
        let parts = b"<config><object id=\"9\"><metadata key=\"extruder\" value=\"2\"/><part id=\"1\" subtype=\"normal_part\"><metadata key=\"name\" value=\"a > b\"/></part>\
                      <part id=\"2\" subtype=\"normal_part\"><metadata key=\"extruder\" value=\"3\"/></part><part id=\"3\" subtype=\"modifier_part\"></part></object></config>";
        // the second square's first triangle is painted: a quarter of it left as it is, three with the first filament
        let objects = model(&(square(1, "", "", "") + &square(2, "", "paint_color=\"04443\"", "paint_color=\"4\"") + &square(3, "", "", "")), "");
        let main = model(
            "<object id=\"9\" type=\"model\"><components><component p:path=\"/3D/Objects/o.model\" objectid=\"1\"/><component p:path=\"/3D/Objects/o.model\" objectid=\"2\"/>\
             <component p:path=\"/3D/Objects/o.model\" objectid=\"3\"/></components></object>",
            "<item objectid=\"9\" printable=\"1\"/>",
        );
        let m = open(&[
            ("3D/3dmodel.model", main.as_bytes()),
            ("3D/Objects/o.model", objects.as_bytes()),
            ("Metadata/project_settings.config", settings),
            ("Metadata/model_settings.config", parts),
        ]);
        assert_eq!(areas(&m.unwrap()), [(RED, 14.0), (0x00ff00, 2.0), (BLUE, 16.0)]);
    }

    #[test]
    fn prusaslicers_filaments() {
        let settings = b"; bed = 1\n; extruder_colour = #FF0000;\"\"\n; filament_colour = #111111;#0000FF\n";
        let parts = b"<config><object id=\"1\"><metadata type=\"object\" key=\"extruder\" value=\"1\"/>\
                      <volume firstid=\"1\" lastid=\"1\"><metadata type=\"volume\" key=\"volume_type\" value=\"ModelPart\"/><metadata type=\"volume\" key=\"extruder\" value=\"2\"/></volume></object></config>";
        let read = |first: &str, parts: &[u8]| {
            let m = model(&square(1, "", first, ""), "<item objectid=\"1\"/>");
            areas(&open(&[("3D/3dmodel.model", m.as_bytes()), ("Metadata/Slic3r_PE.config", settings), ("Metadata/Slic3r_PE_model.config", parts)]).unwrap())
        };
        assert_eq!(read("", parts), [(RED, 8.0), (BLUE, 8.0)]);
        assert_eq!(read("slic3rpe:mmu_segmentation=\"8\"", parts), [(BLUE, 16.0)]);
        let modifier = String::from_utf8_lossy(parts).replace("ModelPart", "ParameterModifier");
        assert_eq!(read("", modifier.as_bytes()), [(RED, 8.0)]);
    }

    /// Of a file with what is said of its filaments: the colours, and the filaments nobody named.
    fn named(xml: &str, more: &[(&str, &[u8])]) -> (Vec<(u32, f32)>, Vec<u32>) {
        let m = model(xml, "");
        let data = pack(&[&[("3D/3dmodel.model", m.as_bytes())], more].concat());
        let go = AtomicBool::new(false);
        let near = Near::new(None, &go, 1 << 30);
        let mut all = areas(&super::read(&data, &near, 1 << 30).unwrap());
        all.sort_by(|a, b| b.0.cmp(&a.0));
        (all, near.slots.take().iter().map(|s| s.0).collect())
    }

    #[test]
    fn a_painted_file_that_names_no_filament() {
        let f = crate::filament::filament;
        let painted = square(1, "", "paint_color=\"8\"", "paint_color=\"0C\"") + &square(2, "", "", "");
        // (what is not painted is printed with the first)
        let mut want = vec![(f(1), 16.0), (f(2), 8.0), (f(3), 8.0)];
        want.sort_by(|a, b| b.0.cmp(&a.0));
        assert_eq!(named(&painted, &[]), (want, vec![1, 2, 3]));
        // a model nobody painted has no colours at all
        assert_eq!(named(&square(1, "", "", ""), &[]), (vec![], vec![]));
        // two objects of which the settings say the filaments, but not their colours
        let parts = br#"<config><object id="2"><metadata key="extruder" value="2"/></object></config>"#;
        assert_eq!(named(&(square(1, "", "", "") + &square(2, "", "", "")), &[("Metadata/model_settings.config", parts)]).1, [1, 2]);
    }

    #[test]
    fn a_painted_files_colours_are_found_wherever_a_slicer_left_them() {
        let painted = square(1, "", "paint_color=\"8\"", "paint_color=\"4\"");
        let want = (vec![(RED, 8.0), (BLUE, 8.0)], vec![]);
        for (name, data) in [
            ("Metadata/project_settings.config", br##"{ "filament_colour": ["#FF0000", "#0000FF"] }"##.as_slice()),
            ("Metadata/project_settings.config", br##"{ "filament_colour": [""], "extruder_colour" : ["#FF0000", "#0000FF"] }"##),
            ("Metadata/Slic3r.config", b"; filament_colour = #FF0000;#0000FF\n"),
            ("Metadata/other.ini", b"bed = 1\nextruder_colour = #FF0000;#0000FF\n"),
            ("Metadata/slice_info.config", br##"<config><plate><filament id="1" type="PLA" color="#FF0000"/><filament id="2" color="#0000FF"/></plate></config>"##),
            ("Metadata/plate_1.json", br##"{"filament_colors":["#0000FF","#FF0000"],"filament_ids":[1,0]}"##),
            ("Metadata/plate_1.gcode", b"; HEADER\n; filament_colour = #FF0000;#0000FF\nG1 X1\n"),
        ] {
            assert_eq!(named(&painted, &[(name, data)]), want, "{name}");
        }
        // the standard's own list of materials, but only one that has them all
        let materials = r##"<basematerials id="9"><base name="a" displaycolor="#FF0000"/><base name="b" displaycolor="#0000FF"/></basematerials>"##;
        assert_eq!(named(&(materials.to_string() + &painted), &[]), want);
        assert_eq!(named(&(materials.to_string() + &painted.replace("\"8\"", "\"0C\"")), &[]).1, [1, 3]);
        // one more than the settings have
        let got = named(&painted.replace("\"8\"", "\"0C\""), &[("Metadata/project_settings.config", br##"{ "filament_colour": ["#FF0000", "#0000FF"] }"##)]);
        assert!(got.0.contains(&(RED, 8.0)) && got.1 == [3], "{got:?}");
    }

    #[test]
    fn a_painted_triangles_pieces() {
        let t = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let read = |tree: &str| {
            let mut out = Vec::new();
            painted(tree.as_bytes(), t, PLAIN, &mut out).map(|()| out)
        };
        let f = |n: u32| FILAMENT | n;
        assert_eq!(read("4").unwrap(), [(t, f(1))]);
        // filaments 3, 17 and 18, which take one and two digits more
        assert_eq!([read("0C").unwrap()[0].1, read("EC").unwrap()[0].1, read("0FC").unwrap()[0].1], [f(3), f(17), f(18)]);
        // as OrcaSlicer writes a triangle whose corners have a filament each: the pieces at the corners, the middle one last
        let got = read("480C03").unwrap();
        let at = |p: [f32; 3]| got.iter().find(|(t, _)| t.contains(&p)).unwrap().1;
        assert_eq!((got.len(), at([0.0, 0.0, 0.0]), at([4.0, 0.0, 0.0]), at([0.0, 4.0, 0.0])), (4, f(1), f(2), f(3)));
        assert_eq!(got.iter().find(|g| g.1 == PLAIN).unwrap().0, [[2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]]);
        // one side and two sides halved, from each corner: nothing lost and nothing twice
        for tree in ["481", "485", "489", "4802", "4806", "480A", "4484813"] {
            assert_eq!(area(&read(tree).unwrap().iter().map(|p| p.0).collect::<Vec<_>>()), 8.0, "{tree}");
        }
        // cut off, no hex, and a corner there is not
        assert!(["3", "443", "C", "4x3", "44D", ""].iter().all(|t| read(t).is_none()));
    }

    #[test]
    fn a_file_made_to_do_harm_ends_soon() {
        // each object ten times the one before it, and one that is a part of itself
        let mut parts = square(1, "", "", "");
        for i in 2..30 {
            parts += &format!("<object id=\"{i}\"><components>{}</components></object>", format!("<component objectid=\"{}\"/>", i - 1).repeat(10));
        }
        let again = "<object id=\"40\"><components><component objectid=\"40\"/><component objectid=\"40\"/></components></object>";
        for (parts, item) in [(parts.as_str(), 29), (again, 40)] {
            assert!(matches!(open(&[("3D/3dmodel.model", model(parts, &format!("<item objectid=\"{item}\"/>")).as_bytes())]), Err(Error::TooBig)));
        }
        // a part that unpacks to more than is allowed
        let zeros = pack(&[("3D/3dmodel.model", &vec![b' '; 3 << 20])]);
        assert!(zeros.len() < 1 << 16 && matches!(from(&zeros, 1 << 20, &AtomicBool::new(false)), Err(Error::TooBig)));
        assert!(matches!(from(&zeros, 1 << 30, &AtomicBool::new(true)), Err(Error::Cancelled)));
        assert!(matches!(from(b"PK\x03\x04 no zip", 1 << 30, &AtomicBool::new(false)), Err(Error::Io(_))));
        assert!(open(&[("notes.txt", b"hello")]).unwrap().0.is_empty());
    }

    /// Whatever the model says, reading ends without a panic.
    #[test]
    fn any_model_at_all() {
        let good = model(
            &("<basematerials id=\"5\"><base displaycolor=\"#FF0000\"/></basematerials><m:multiproperties id=\"6\" pids=\"5 5\"><m:multi pindices=\"0 0\"/></m:multiproperties>".to_string()
                + &square(1, "pid=\"6\" pindex=\"0\"", "paint_color=\"480C03\"", "p1=\"0\" p2=\"0\" p3=\"0\"")),
            "<item objectid=\"1\" transform=\"1 0 0 0 1 0 0 0 1 0 0 0\"/>",
        );
        let mut seed = 7u32;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % n
        };
        for _ in 0..400 {
            let mut d = good.clone().into_bytes();
            for _ in 0..4 {
                let at = next(d.len());
                match next(3) {
                    0 => d.truncate(at.max(1)),
                    1 => d[at] = b"<>\"'=/: 9-#\0\xff"[next(13)],
                    _ => _ = d.drain(at..(at + next(30)).min(d.len())),
                }
                if d.is_empty() {
                    d.push(b'<');
                }
            }
            let _ = open(&[("3D/3dmodel.model", &d)]);
            let _ = (json_colours(&d), ini_colours(&d));
            Slicer::default().read_parts(&d);
        }
    }

    #[test]
    fn the_picture_a_slicer_saved_is_found_without_the_model() {
        let mut png = Vec::new();
        image::RgbImage::from_pixel(3, 2, image::Rgb([10, 20, 30])).write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let pack = |name: &str, rels: &str| {
            let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
            for (n, d) in [("_rels/.rels", rels.as_bytes()), (name, &png), ("3D/3dmodel.model", b"not a model")] {
                z.start_file(n, zip::write::SimpleFileOptions::default()).unwrap();
                std::io::Write::write_all(&mut z, d).unwrap();
            }
            z.finish().unwrap()
        };
        let named = r#"<Relationships><Relationship Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/><Relationship Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail" Target="/Thumbnails/a.png"/></Relationships>"#;
        assert_eq!(saved_picture(pack("Thumbnails/a.png", named)).map(|p| (p.width(), p.height())), Some((3, 2)));
        assert!(saved_picture(pack("Metadata/plate_1.png", "<Relationships/>")).is_some());
        assert!(saved_picture(pack("other.png", "<Relationships/>")).is_none() && saved_picture(Cursor::new(b"PK")).is_none());
    }
}
