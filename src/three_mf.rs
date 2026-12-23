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

use memchr::{memchr, memchr2, memmem};
use rayon::prelude::*;
use zip::ZipArchive;

use crate::near::Near;
use crate::paint::{FINE, Found, Picture, Pictured, Room, Run, Tile, decode, lay, mixed, settle};
use crate::parse::{finite, joined, number, pieces, quoted};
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
    let mut pack = Pack { zip, data, left: max, cancel, soon: Vec::new(), ready: HashMap::new() };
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
        laid: Vec::new(),
        laid_tris: 0,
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
    crate::let_go(std::mem::take(&mut b.models));
    b.name_filaments(near);
    // (a model without any colour is drawn as an STL is)
    if b.colours.par_iter().with_min_len(1 << 14).all(|c| *c == PLAIN) {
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
    /// The whole file.
    data: &'a [u8],
    /// How many bytes may still be unpacked.
    left: u64,
    cancel: &'a AtomicBool,
    /// The parts that will be asked for, in this order.
    soon: Vec<String>,
    /// Those of them that are unpacked already.
    ready: HashMap<usize, Vec<u8>>,
}

impl Pack<'_> {
    fn go_on(&self) -> Result<(), Error> {
        if self.cancel.load(Ordering::Relaxed) { Err(Error::Cancelled) } else { Ok(()) }
    }

    /// (the names of parts do not tell upper from lower case)
    fn index(&self, name: &str) -> Option<usize> {
        let name = name.trim_start_matches('/');
        self.zip.index_for_name(name).or_else(|| (0..self.zip.len()).find(|&i| self.zip.name_for_index(i).is_some_and(|n| n.is_ok_and(|n| n.eq_ignore_ascii_case(name)))))
    }

    /// A part of the package; `None` when there is none of this name.
    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, Error> {
        let Some(at) = self.index(name) else { return Ok(None) };
        self.unpack_ahead(name);
        if let Some(out) = self.ready.remove(&at) {
            self.go_on()?;
            self.left = self.left.checked_sub(out.len() as u64).ok_or(Error::TooBig)?;
            return Ok(Some(out));
        }
        let out = unpacked(&mut self.zip, self.data, at, self.left, true, self.cancel)?;
        self.left -= out.len() as u64;
        Ok(Some(out))
    }

    /// Unpacks the part and those asked for after it side by side: one part can only be unpacked from its beginning on, by one thread,
    /// but Bambu Studio and OrcaSlicer give each object a part of its own.
    fn unpack_ahead(&mut self, name: &str) {
        // (no more at a time than this, or all of them would lie in memory unpacked)
        const MOST: u64 = 256 << 20;
        const PARTS: usize = 64;
        let Some(from) = self.soon.iter().position(|n| n == name) else { return };
        let (mut these, mut all, mut n) = (Vec::new(), 0u64, 0);
        for name in &self.soon[from..self.soon.len().min(from + PARTS)] {
            if let Some(i) = self.index(name) {
                let size = self.zip.by_index_raw(i).map_or(0, |f| f.size());
                all = all.saturating_add(size);
                if all > MOST.min(self.left) {
                    break;
                }
                these.push((i, size));
            }
            n += 1;
        }
        // (the part itself is never asked for again, whatever becomes of it here)
        self.soon.drain(..from + n.max(1));
        if these.len() < 2 {
            return;
        }
        let (zip, data, cancel) = (&self.zip, self.data, self.cancel);
        // (a part of its own for each thread is unpacked sooner than by many threads one after the other, unless one is most of it)
        let alone = |size: u64| size > all / 3;
        // (one that cannot be read, or is larger than the zip says, is left to `read`, which says what is wrong with it)
        self.ready = these.into_par_iter().with_max_len(1).filter_map(|(i, size)| Some((i, unpacked(&mut zip.clone(), data, i, size, alone(size), cancel).ok()?))).collect();
    }
}

/// A part of the zip `data`, of at most `most` bytes. `many`: by several threads, if it is a long one of the usual kind.
fn unpacked(zip: &mut ZipArchive<Cursor<&[u8]>>, data: &[u8], at: usize, most: u64, many: bool, cancel: &AtomicBool) -> Result<Vec<u8>, Error> {
    if many
        && let Ok(f) = zip.by_index_raw(at)
        && f.compression() == zip::CompressionMethod::Deflated
        && !f.encrypted()
        && f.size() <= most
        && let Some(from) = f.data_start()
        && let Some(packed) = from.checked_add(f.compressed_size()).and_then(|to| data.get(from as usize..to as usize))
        && let Some(out) = crate::inflate::unpack(packed, f.size() as usize, f.crc32(), cancel)
    {
        return Ok(out);
    }
    let mut file = zip.by_index(at).map_err(broken)?;
    let mut out = Vec::new();
    // (what the zip says of a part's size is not believed, or a small file could ask for all the memory: one byte never unpacks to more
    // than about a thousand, and the bytes are counted as they come)
    let said = file.size().min(file.compressed_size().saturating_mul(1032)).min(most).min(1 << 30);
    let _ = out.try_reserve_exact(said as usize + 1);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let left = most - out.len() as u64;
        let n = (&mut file).take((1 << 20).min(left.saturating_add(1))).read_to_end(&mut out)? as u64;
        if n > left {
            return Err(Error::TooBig);
        }
        if n == 0 {
            return Ok(out);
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
    std::iter::from_fn(move || next_tag(&mut rest))
}

/// The next tag; `rest` is what is behind it then.
fn next_tag<'a>(rest: &mut &'a [u8]) -> Option<Tag<'a>> {
    loop {
        *rest = &rest[memchr(b'<', rest)? + 1..];
        let skip = match rest {
            [b'!', b'-', b'-', ..] => Some(b"-->".as_slice()),
            [b'!', b'[', ..] => Some(b"]]>".as_slice()),
            [b'!' | b'?', ..] => Some(b">".as_slice()),
            _ => None,
        };
        if let Some(end) = skip {
            *rest = &rest[memmem::find(rest, end)? + end.len()..];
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
        *rest = after;
        let (closes, tag) = tag.strip_prefix(b"/").map_or((false, tag), |t| (true, t));
        let (empty, tag) = tag.strip_suffix(b"/").map_or((false, tag), |t| (true, t));
        let (name, attrs) = tag.split_at(tag.iter().position(u8::is_ascii_whitespace).unwrap_or(tag.len()));
        return Some(Tag { name: local(name), attrs, after, closes, empty });
    }
}

/// What stands between `<name>`, which was just read, and `</name>`, cut for the threads where a tag begins; and what comes from
/// `</name>` on. `None` when a cut could fall into something that is no tag: there the tags are read one after the other.
fn inside<'a>(rest: &'a [u8], name: &[u8]) -> Option<(Vec<&'a [u8]>, &'a [u8])> {
    const RUN: usize = 1 << 18;
    let look = |i: usize| memmem::find(&rest[i * RUN..rest.len().min((i + 1) * RUN + name.len() - 1)], name).map(|at| i * RUN + at);
    let end = memchr::memrchr(b'<', &rest[..(0..rest.len().div_ceil(RUN)).into_par_iter().find_map_first(look)?])?;
    let (list, after) = rest.split_at(end);
    // (a comment, or one of the other things that begin with `<!` and `<?`)
    if after.get(1) != Some(&b'/') || list.par_chunks(RUN).any(|l| memchr2(b'!', b'?', l).is_some()) {
        return None;
    }
    Some((pieces(list, |d, at| memchr(b'<', &d[at..]).map(|i| at + i)), after))
}

/// How many tags there are in each piece of a list, and room for one `T` for each of all. `None` when there are more than `most`, or
/// more than there can be when each has `least` bytes.
fn room_for<T: Copy + Default>(list: &[&[u8]], least: usize, most: usize) -> Option<(Vec<usize>, Vec<T>)> {
    let each: Vec<usize> = list.par_iter().map(|p| memchr::memchr_iter(b'<', p).count()).collect();
    let all = each.iter().sum();
    let bytes: usize = list.iter().map(|p| p.len()).sum();
    (all <= most.min(bytes / least)).then(|| (each, vec![T::default(); all]))
}

/// `all`, cut into parts of these lengths.
fn split<'a, T>(mut all: &'a mut [T], each: &[usize]) -> Vec<&'a mut [T]> {
    each.iter()
        .map(|n| {
            let (this, more) = std::mem::take(&mut all).split_at_mut(*n);
            all = more;
            this
        })
        .collect()
}

/// The value of an attribute, when the next bytes are its name with a quote behind it as every program writes them.
fn said<'a>(rest: &mut &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let s = rest.strip_prefix(name)?;
    let n = s.iter().position(|b| *b == b'"')?;
    *rest = &s[n + 1..];
    Some(&s[..n])
}

/// The same for a whole number.
#[inline(always)]
fn said_int(rest: &mut &[u8], name: &[u8]) -> Option<u32> {
    let s = rest.strip_prefix(name)?;
    let (mut v, mut n) = (0u32, 0);
    while let Some(d) = s.get(n).map(|b| b.wrapping_sub(b'0')).filter(|d| *d < 10) {
        (v, n) = (v.wrapping_mul(10).wrapping_add(d as u32), n + 1);
    }
    if n == 0 || n > 9 || s.get(n) != Some(&b'"') {
        return None;
    }
    *rest = &s[n + 1..];
    Some(v)
}

/// What nearly every line of the two long lists looks like, read without the detour of [`Tag`]; `None`, and nothing read, for any other.
fn plain_vertex(rest: &mut &[u8]) -> Option<[f32; 3]> {
    let mut s = *rest;
    let mut value = |name: &[u8]| {
        if let Some((v, behind)) = quoted(s.strip_prefix(name)?) {
            s = behind;
            return Some(v);
        }
        Some(number(said(&mut s, name)?).map_or(f32::NAN, |n| n.0))
    };
    let p = [value(b"<vertex x=\"")?, value(b" y=\"")?, value(b" z=\"")?];
    *rest = end(s)?;
    Some(p)
}

fn plain_triangle(rest: &mut &[u8]) -> Option<[u32; 3]> {
    let mut s = *rest;
    let v = [said_int(&mut s, b"<triangle v1=\"")?, said_int(&mut s, b" v2=\"")?, said_int(&mut s, b" v3=\"")?];
    *rest = end(s)?;
    Some(v)
}

/// Behind the end of a tag, at the next one.
fn end(s: &[u8]) -> Option<&[u8]> {
    let s = s.strip_prefix(b"/>").or_else(|| s.strip_prefix(b" />"))?;
    // (a line's end and what it is moved in by)
    let n = s.iter().position(|b| *b == b'<').unwrap_or(s.len());
    Some(&s[n..])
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
        const RUN: usize = 1 << 14;
        let add = |mut used: Vec<u32>, n: u32| {
            if !used.contains(&n) {
                used.push(n);
            }
            used
        };
        let of_run = |run: &[u32]| run.iter().filter(|c| is_filament(**c)).map(|c| *c & !FILAMENT).fold(Vec::new(), add);
        let mut used = self.colours.par_chunks(RUN).map(of_run).reduce(Vec::new, |a, b| b.into_iter().fold(a, add));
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
        self.colours.par_chunks_mut(RUN).for_each(|run| {
            // (neighbours mostly have the same one)
            let mut last = (PLAIN, PLAIN);
            for c in run.iter_mut().filter(|c| is_filament(**c)) {
                if last.0 != *c {
                    last = (*c, colours[&(*c & !FILAMENT)]);
                }
                *c = last.1;
            }
        });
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

fn vertex(t: &Tag) -> [f32; 3] {
    let mut p = [f32::NAN; 3];
    for (k, v) in t.attrs() {
        if let [axis @ b'x'..=b'z'] = k {
            p[(axis - b'x') as usize] = number(v).map_or(f32::NAN, |n| n.0);
        }
    }
    p
}

/// What a triangle's tag is understood by.
#[derive(Clone, Copy)]
struct Around<'a> {
    points: &'a [[f32; 3]],
    groups: &'a HashMap<u32, Group>,
    pictures: &'a HashMap<u32, Picture>,
    /// The object's own list of properties, and which of them.
    property: (Option<u32>, Option<u32>),
    /// The object's parts as runs of triangles, first and last.
    parts: &'a [(u32, u32, Part)],
}

impl Around<'_> {
    /// Reads a list of nothing but triangles without colours of their own. `nth`: the number of the first. `None` when there is
    /// anything else in it.
    fn plain(&self, list: &[&[u8]], nth: u32, most: usize, cancel: &AtomicBool) -> Option<(Vec<Tri>, Vec<u32>)> {
        let (each, mut tris) = room_for::<Tri>(list, b"<triangle v1=\"0\" v2=\"1\" v3=\"2\"/>".len(), most)?;
        let mut colours = vec![0; tris.len()];
        let from: Vec<u32> = each.iter().scan(nth, |next, n| Some(std::mem::replace(next, next.wrapping_add(*n as u32)))).collect();
        let whole = AtomicBool::new(true);
        let read = |mut p: &[u8], nth: u32, tris: &mut [Tri], colours: &mut [u32]| -> Option<()> {
            // (without parts all have the same)
            let one = if self.parts.is_empty() { Some(self.own(nth)?) } else { None };
            for (i, (tri, colour)) in tris.iter_mut().zip(colours).enumerate() {
                if i % 4096 == 0 && (cancel.load(Ordering::Relaxed) || !whole.load(Ordering::Relaxed)) {
                    return None;
                }
                let v = plain_triangle(&mut p)?;
                *tri = [*self.points.get(v[0] as usize)?, *self.points.get(v[1] as usize)?, *self.points.get(v[2] as usize)?];
                if !finite(tri) {
                    return None;
                }
                *colour = match one {
                    Some(c) => c,
                    None => self.own(nth.wrapping_add(i as u32))?,
                };
            }
            Some(())
        };
        list.par_iter().zip(from).zip(split(&mut tris, &each)).zip(split(&mut colours, &each)).for_each(|(((p, nth), tris), colours)| {
            if read(p, nth, tris, colours).is_none() {
                whole.store(false, Ordering::Relaxed);
            }
        });
        whole.into_inner().then_some((tris, colours))
    }

    /// Reads the triangles of a piece of a list, the first of them the `nth`. `then` is asked after each whether to go on.
    fn each(&self, mut p: &[u8], mut nth: u32, pieces: &mut Vec<(Tri, u32)>, out: &mut Run, mut then: impl FnMut(&Run) -> Result<(), Error>) -> Result<(), Error> {
        out.reserve(p.len() / 45);
        let same = if self.parts.is_empty() { self.own(nth) } else { None };
        loop {
            // (in a painted model too most triangles are not)
            let before = p;
            if let Some(v) = plain_triangle(&mut p)
                && let Some(colour) = same.or_else(|| self.own(nth))
            {
                if let [Some(a), Some(b), Some(c)] = v.map(|i| self.points.get(i as usize))
                    && finite(&[*a, *b, *c])
                {
                    out.count += 1;
                    out.push([*a, *b, *c], colour);
                }
            } else {
                p = before;
                let Some(t) = next_tag(&mut p) else { return Ok(()) };
                p = &p[memchr(b'<', p).unwrap_or(p.len())..];
                if t.name != b"triangle" || t.closes {
                    continue;
                }
                self.triangle(&t, nth, pieces, out);
            }
            nth = nth.wrapping_add(1);
            then(out)?;
        }
    }

    /// The colour of a triangle that says nothing of it. `None`: it is not to be made, or has a picture.
    fn own(&self, nth: u32) -> Option<u32> {
        let mut colour = PLAIN;
        if let Some((_, _, part)) = self.parts.iter().find(|(first, last, _)| (*first..=*last).contains(&nth)) {
            if !part.solid {
                return None;
            }
            if part.filament > 0 {
                colour = FILAMENT | part.filament & 0xffff;
            }
        }
        if let Some(g) = self.property.0.and_then(|id| self.groups.get(&id))
            && let Some(l) = self.property.1.and_then(|i| g.looks.get(i as usize))
        {
            if g.picture.is_some() {
                return None;
            }
            if l.colour != PLAIN {
                colour = l.colour;
            }
        }
        Some(colour)
    }

    /// Reads the object's `nth` triangle. (`pieces`: room to work in)
    fn triangle(&self, t: &Tag, nth: u32, pieces: &mut Vec<(Tri, u32)>, out: &mut Run) {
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
        let mut plain = PLAIN;
        if let Some((_, _, part)) = self.parts.iter().find(|(first, last, _)| (*first..=*last).contains(&nth)) {
            if !part.solid {
                return;
            }
            if part.filament > 0 {
                plain = FILAMENT | part.filament & 0xffff;
            }
        }
        let corner = |i: Option<u32>| self.points.get(i? as usize).copied();
        let (Some(a), Some(b), Some(c)) = (corner(v[0]), corner(v[1]), corner(v[2])) else { return };
        let tri = [a, b, c];
        if !finite(&tri) {
            return;
        }
        out.count += 1;
        let first = p[0].or(self.property.1);
        let looks = pid.or(self.property.0).and_then(|id| self.groups.get(&id)).and_then(|g| {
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
            if painted(tree, tri, plain, pieces).is_none() {
                pieces.clear();
                pieces.push((tri, plain));
            }
            pieces.iter().for_each(|(t, c)| out.push(*t, *c));
        } else if let Some((Some(picture), l)) = looks
            && let Some(picture) = self.pictures.get(&picture)
            && let (Some(a), Some(b), Some(c)) = (l[0].uv, l[1].uv, l[2].uv)
        {
            out.pictured.push(Pictured { tri, uv: [a, b, c], picture: picture.clone(), under: Some(plain), tint: PLAIN });
        } else {
            out.graded(tri, looks.map_or([plain; 3], |(_, l)| l.map(|l| if l.colour == PLAIN { plain } else { l.colour })));
        }
    }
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
    /// What stands where, with its filament; and how many triangles these have together.
    laid: Vec<(Arc<Model>, u32, Place, u32)>,
    laid_tris: usize,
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
        let (mut soon, mut known) = (Vec::new(), HashSet::new());
        for i in &model.items {
            let parts = model.objects.get(&i.object).filter(|_| i.path.is_none()).map_or(&[][..], |o| &o.components);
            for path in std::iter::once(i).chain(parts).filter_map(|p| p.path.as_ref()).filter(|p| **p != root) {
                if known.insert(path) {
                    soon.push(path.clone());
                }
            }
        }
        self.pack.soon = soon;
        for i in &model.items {
            self.add(i, &root, &HERE, None, 0)?;
        }
        drop(model);
        self.lay_down()?;
        if self.tris.is_empty() {
            // nothing is said to stand anywhere: the objects that are no part of another one
            let model = self.model(&root)?;
            let parts: HashSet<u32> = model.objects.values().flat_map(|o| &o.components).map(|c| c.object).collect();
            let mut alone: Vec<u32> = model.objects.keys().copied().filter(|id| !parts.contains(id)).collect();
            alone.sort_unstable();
            for object in alone {
                self.add(&Placed { object, path: None, at: HERE }, &root, &HERE, None, 0)?;
            }
            drop(model);
            self.lay_down()?;
        }
        Ok(())
    }

    /// Makes the triangles of all that was added. WHY not at once: only here it is known that an object stands nowhere else, and that
    /// the memory it was read into can be used for the finished model too.
    fn lay_down(&mut self) -> Result<(), Error> {
        const RUN: usize = 1 << 13;
        let mut laid = std::mem::take(&mut self.laid);
        self.pack.go_on()?;
        let (painted, broken) = (AtomicBool::new(false), AtomicBool::new(false));
        let place = |at: &Place, t: &Tri| {
            let t = t.map(|p| put(at, p));
            if !finite(&t) {
                broken.store(true, Ordering::Relaxed);
            }
            t
        };
        // (which colour a filament has: see `name_filaments`)
        let colour = |c: u32, filament: u32| {
            if is_filament(c) && !painted.load(Ordering::Relaxed) {
                painted.store(true, Ordering::Relaxed);
            }
            if c == PLAIN { FILAMENT | filament & 0xffff } else { c }
        };
        let only = match &laid[..] {
            // (one that ends up nowhere is not used up: `all` may want to put it elsewhere)
            [(m, id, at, _)] if m.objects[id].tris[0].iter().all(|p| put(at, *p).iter().all(|v| v.is_finite())) => laid.pop(),
            _ => None,
        };
        if let Some((model, id, at, filament)) = only {
            self.models.clear();
            let (mut tris, mut colours) = match Arc::try_unwrap(model) {
                Ok(mut m) => m.objects.remove(&id).map(|o| (o.tris, o.colours)).unwrap_or_default(),
                Err(m) => (m.objects[&id].tris.clone(), m.objects[&id].colours.clone()),
            };
            tris.par_iter_mut().with_min_len(RUN).for_each(|t| *t = place(&at, t));
            colours.par_iter_mut().with_min_len(RUN).for_each(|c| *c = colour(*c, filament));
            (self.tris, self.colours) = (tris, colours);
        } else {
            let each: Vec<usize> = laid.iter().map(|(m, id, ..)| m.objects[id].tris.len()).collect();
            let all = each.iter().sum();
            (self.tris, self.colours) = (vec![Tri::default(); all], vec![0; all]);
            let places = split(&mut self.tris, &each).into_par_iter().zip(split(&mut self.colours, &each));
            laid.par_iter().zip(places).for_each(|((m, id, at, filament), (tris, colours))| {
                let o = &m.objects[id];
                tris.par_iter_mut().with_min_len(RUN).zip(&o.tris).for_each(|(to, t)| *to = place(at, t));
                colours.par_iter_mut().with_min_len(RUN).zip(&o.colours).for_each(|(to, c)| *to = colour(*c, *filament));
            });
        }
        self.painted = self.painted || painted.into_inner();
        if broken.into_inner() {
            let good: Vec<(Tri, u32)> = self.tris.iter().copied().zip(self.colours.iter().copied()).filter(|(t, _)| finite(t)).collect();
            (self.tris, self.colours) = good.into_iter().unzip();
        }
        self.pack.go_on()
    }

    fn model(&mut self, path: &str) -> Result<Arc<Model>, Error> {
        if let Some(m) = self.models.get(path) {
            return Ok(m.clone());
        }
        let m = match self.pack.read(path)? {
            Some(data) => {
                let m = self.parse(&data, path == self.root);
                crate::let_go(data);
                m?
            }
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
        self.laid_tris += object.tris.len();
        if self.laid_tris > self.max_tris {
            return Err(Error::TooBig);
        }
        self.count += object.count;
        if !object.tris.is_empty() {
            self.laid.push((model.clone(), p.object, at, filament));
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
        let mut parts: Vec<(u32, u32, Part)> = Vec::new();
        let mut points: Vec<[f32; 3]> = Vec::new();
        let mut count = 0u32;
        // the triangles that are read one after the other
        let mut single = (Run::default(), Vec::new());
        // triangles with a picture on them wait for the end of their object: how finely they are cut depends on how many there are
        let mut pictured: Vec<Pictured> = Vec::new();

        let cancel = self.pack.cancel;
        let mut rest = data;
        let mut i = 0;
        while let Some(t) = next_tag(&mut rest) {
            if i % (1 << 16) == 0 {
                self.pack.go_on()?;
            }
            i += 1;
            if t.closes {
                match t.name {
                    b"object" => {
                        if let Some((id, mut o)) = object.take() {
                            o.count += settle(vec![std::mem::take(&mut single.0)], &mut self.fine_left, self.max_tris, cancel, &mut o.tris, &mut o.colours, &mut pictured)?;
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
                // the two long lists of an object, nearly all of the file: by several threads
                b"vertices" if object.is_some() && !t.empty => {
                    let Some((list, after)) = inside(rest, b"vertices") else { continue };
                    // (nearly always there is nothing in it but points: straight to their place)
                    if points.is_empty()
                        && let Some((each, mut all)) = room_for(&list, b"<vertex/>".len(), usize::MAX)
                    {
                        let read = |(p, to): (&&[u8], &mut [[f32; 3]])| {
                            let mut p = *p;
                            to.iter_mut().all(|to| {
                                let v = plain_vertex(&mut p).or_else(|| next_tag(&mut p).filter(|t| t.name == b"vertex" && !t.closes).map(|t| vertex(&t)));
                                v.map(|v| *to = v).is_some()
                            })
                        };
                        let whole = list.par_iter().zip(split(&mut all, &each)).all(|x| !cancel.load(Ordering::Relaxed) && read(x));
                        self.pack.go_on()?;
                        if whole {
                            (points, rest) = (all, after);
                            continue;
                        }
                    }
                    let read = |p: &[u8]| tags(p).filter(|t| t.name == b"vertex" && !t.closes).map(|t| vertex(&t)).collect();
                    let mut all = vec![std::mem::take(&mut points)];
                    all.par_extend(list.into_par_iter().map(|p| if cancel.load(Ordering::Relaxed) { Vec::new() } else { read(p) }));
                    points = joined(all, cancel);
                    self.pack.go_on()?;
                    rest = after;
                }
                b"triangles" if !t.empty => {
                    let Some((_, o)) = &mut object else { continue };
                    let Some((list, after)) = inside(rest, b"triangles") else { continue };
                    let around = Around { points: &points, groups: &groups, pictures: &pictures, property, parts: &parts };
                    // (and here nothing but triangles without a word about their colours)
                    if o.tris.is_empty()
                        && pictured.is_empty()
                        && single.0.count == 0
                        && list.first().is_some_and(|p| plain_triangle(&mut &**p).is_some())
                        && let Some((tris, colours)) = around.plain(&list, count, self.max_tris, cancel)
                    {
                        count += tris.len() as u32;
                        o.count += tris.len();
                        (o.tris, o.colours, rest) = (tris, colours, after);
                        continue;
                    }
                    self.pack.go_on()?;
                    let triangles = |p| tags(p).filter(|t: &Tag| t.name == b"triangle" && !t.closes);
                    // (only the parts of an object go by the number of a triangle)
                    let mut from = vec![count; list.len()];
                    if !parts.is_empty() {
                        let each: Vec<u32> = list.par_iter().map(|p| triangles(*p).count() as u32).collect();
                        for (from, n) in from.iter_mut().zip(each) {
                            *from = count;
                            count += n;
                        }
                    }
                    let room = Room::new(self.max_tris.saturating_sub(o.tris.len() + pictured.len()), cancel);
                    let runs: Result<Vec<Run>, Error> = list
                        .into_par_iter()
                        .zip(from)
                        .map(|(p, from)| {
                            let (mut run, mut cut, mut said) = (Run::default(), Vec::new(), 0);
                            around.each(p, from, &mut cut, &mut run, |run| {
                                if run.len() - said > 4096 {
                                    room.take(run.len() - said)?;
                                    said = run.len();
                                }
                                Ok(())
                            })?;
                            room.take(run.len() - said)?;
                            Ok(run)
                        })
                        .collect();
                    let mut runs = runs?;
                    runs.insert(0, std::mem::take(&mut single.0));
                    o.count += settle(runs, &mut self.fine_left, self.max_tris, cancel, &mut o.tris, &mut o.colours, &mut pictured)?;
                    rest = after;
                }
                b"vertex" if object.is_some() => points.push(vertex(&t)),
                b"triangle" => {
                    let Some((_, o)) = &mut object else { continue };
                    Around { points: &points, groups: &groups, pictures: &pictures, property, parts: &parts }.triangle(&t, count, &mut single.1, &mut single.0);
                    count += 1;
                    if o.tris.len() + pictured.len() + single.0.len() > self.max_tris {
                        return Err(Error::TooBig);
                    }
                }
                b"object" => {
                    let Some(id) = t.int(b"id") else { continue };
                    property = (t.int(b"pid"), t.int(b"pindex"));
                    points.clear();
                    pictured.clear();
                    single.0 = Run::default();
                    count = 0;
                    // (the settings speak of the first model's objects)
                    parts = if is_root { self.slicer.runs.get(&id).cloned().unwrap_or_default() } else { Vec::new() };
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

    /// Points and triangles enough for several threads. `odd`: with a comment in each list, so that one thread reads them all.
    fn large(odd: bool, triangle: impl Fn(usize) -> String) -> String {
        const SIDE: usize = 160;
        let odd = if odd { "<!-- </vertices> <triangle v1=\"0\"/> -->" } else { "" };
        let mut s = String::from("<vertices>");
        (0..SIDE * SIDE).for_each(|i| s += &format!("<vertex x=\"{}.{:030}\" y=\"{}\" z=\"{}\"/>\n", i % SIDE, i, i / SIDE, i % 7));
        s += &format!("{odd}</vertices><triangles>{odd}");
        let (mut n, mut i) = (0, 0);
        while i < SIDE * (SIDE - 1) {
            if i % SIDE < SIDE - 1 {
                for v in [[i, i + 1, i + SIDE], [i + 1, i + SIDE + 1, i + SIDE]] {
                    s += &format!("<triangle v1=\"{}\" v2=\"{}\" v3=\"{}\" {}/>\n", v[0], v[1], v[2], triangle(n));
                    n += 1;
                }
            }
            i += 1;
        }
        s + "</triangles>"
    }

    #[test]
    fn many_threads_read_what_one_does() {
        let groups = "<m:colorgroup id=\"5\"><m:color color=\"#FF0000\"/><m:color color=\"#0000FF\"/><m:color color=\"#FF2000\"/></m:colorgroup>";
        let config = "<config><object id=\"1\"><volume firstid=\"0\" lastid=\"30000\"><metadata key=\"extruder\" value=\"3\"/></volume><volume firstid=\"30001\" lastid=\"40000\"><metadata key=\"volume_type\" value=\"ParameterModifier\"/></volume></object></config>";
        // colours that change across a triangle (more of them than may be cut), painted ones, broken ones
        let looks: [&dyn Fn(usize) -> String; 3] = [
            &|n| format!("pid=\"5\" p1=\"{}\" p2=\"{}\" p3=\"{}\"", n % 3, n / 3 % 3, n / 9 % 2),
            &|n| if n % 5 == 0 { "slic3rpe:mmu_segmentation=\"8441\"".into() } else { String::new() },
            &|n| if n % 1000 == 7 { "v3=\"99999999\"".into() } else { format!("pid=\"5\" p1=\"{}\"", n % 4) },
        ];
        for look in looks {
            let read = |odd| {
                let model = format!("<model><resources>{groups}<object id=\"1\"><mesh>{}</mesh></object></resources><build><item objectid=\"1\"/></build></model>", large(odd, look));
                assert!(model.len() > 3 << 20);
                open(&[("3D/3dmodel.model", model.as_bytes()), ("Metadata/Slic3r_PE_model.config", config.as_bytes())]).unwrap()
            };
            let (many, one) = (read(false), read(true));
            assert!(many.0.len() > 40_000 && many.2 == one.2);
            assert!(many.0 == one.0 && many.1 == one.1);
        }
    }

    #[test]
    fn triangles_that_say_nothing_of_their_colour() {
        let groups = "<m:colorgroup id=\"5\"><m:color color=\"#FF0000\"/><m:color color=\"#0000FF\"/></m:colorgroup>";
        let parts = "<config><object id=\"1\"><volume firstid=\"0\" lastid=\"30000\"><metadata key=\"extruder\" value=\"3\"/></volume><volume firstid=\"30001\" lastid=\"90000\"><metadata key=\"extruder\" value=\"2\"/></volume></object></config>";
        let away = parts.replace("key=\"extruder\" value=\"2\"", "key=\"volume_type\" value=\"ParameterModifier\"");
        for (of_object, config, colours) in [("", "<config/>", 0), ("pid=\"5\" pindex=\"1\"", "<config/>", 1), ("", parts, 2), ("", &away, 0)] {
            let read = |odd| {
                let model = format!(
                    "<model><resources>{groups}<object id=\"1\" {of_object}><mesh>{}</mesh></object></resources><build><item objectid=\"1\" transform=\"1 0 0 0 1 0 0 0 1 5 6 7\"/></build></model>",
                    large(odd, |_| String::new())
                );
                open(&[("3D/3dmodel.model", model.as_bytes()), ("Metadata/Slic3r_PE.config", b"; filament_colour = #111111;#0000FF;#00FF00\n"), ("Metadata/Slic3r_PE_model.config", config.as_bytes())]).unwrap()
            };
            let (many, one) = (read(false), read(true));
            assert!(many.0.len() > 30_000 && many.0[0][0] == [5.0, 6.0, 7.0]);
            assert!(many.0 == one.0 && many.1 == one.1 && many.2 == one.2);
            let mut kinds = many.1.clone();
            kinds.sort_unstable();
            kinds.dedup();
            assert!(kinds.len() >= colours, "{kinds:x?} {of_object} {config}");
        }
    }

    #[test]
    fn objects_in_parts_of_their_own() {
        let one = |x: usize| format!("<model><resources><object id=\"1\"><mesh><vertices><vertex x=\"{x}\" y=\"0\" z=\"0\"/><vertex x=\"{x}\" y=\"1\" z=\"0\"/><vertex x=\"{x}\" y=\"0\" z=\"1\"/></vertices><triangles><triangle v1=\"0\" v2=\"1\" v3=\"2\"/></triangles></mesh></object></resources></model>");
        // (more than are unpacked at once, one asked for twice, one that is not there)
        let items: String = (0..150).chain([3, 999]).map(|n| format!("<item objectid=\"1\" p:path=\"/3D/Objects/Part_{n}.model\"/>")).collect();
        let mut parts = vec![("3D/3dmodel.model".to_string(), format!("<model><build>{items}</build></model>"))];
        parts.extend((0..150).map(|n| (format!("3D/Objects/Part_{n}.model"), one(n))));
        let parts: Vec<(&str, &[u8])> = parts.iter().map(|(n, d)| (n.as_str(), d.as_bytes())).collect();
        let f = open(&parts).unwrap();
        assert_eq!(f.0.iter().map(|t| t[0][0] as usize).collect::<Vec<_>>(), (0..150).chain([3]).collect::<Vec<_>>());
        // what may be unpacked is counted for all of them together
        let all: usize = parts.iter().map(|p| p.1.len()).sum();
        assert_eq!(from(&pack(&parts), all as u64, &AtomicBool::new(false)).unwrap().2, 151);
        assert!(matches!(from(&pack(&parts), all as u64 - 1, &AtomicBool::new(false)), Err(Error::TooBig)));
    }
}
