//! PLY to triangles: what 3D scanners and Blender write. Its head says what is in it and how it is written, value by value.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Room, Run, Skin, Tile, rgb_of};
use crate::parse::{joined, lines, number};
use crate::points::{self, Rows, Bytes};
use crate::{Error, PLAIN, going};

pub fn is_ply_head(head: &[u8]) -> bool {
    matches!(head, [b'p', b'l', b'y', b'\r' | b'\n', ..])
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn of(word: &[u8]) -> Option<Kind> {
        Some(match word {
            b"char" | b"int8" => Kind::I8,
            b"uchar" | b"uint8" => Kind::U8,
            b"short" | b"int16" => Kind::I16,
            b"ushort" | b"uint16" => Kind::U16,
            b"int" | b"int32" => Kind::I32,
            b"uint" | b"uint32" => Kind::U32,
            b"float" | b"float32" => Kind::F32,
            b"double" | b"float64" => Kind::F64,
            _ => return None,
        })
    }

    /// How many bytes it takes in a binary file.
    fn size(self) -> usize {
        match self {
            Kind::I8 | Kind::U8 => 1,
            Kind::I16 | Kind::U16 => 2,
            Kind::I32 | Kind::U32 | Kind::F32 => 4,
            Kind::F64 => 8,
        }
    }

    /// The value that stands for a full colour.
    fn full(self) -> f64 {
        match self {
            Kind::F32 | Kind::F64 => 1.0,
            Kind::I16 | Kind::U16 => 65535.0,
            _ => 255.0,
        }
    }
}

struct Prop<'a> {
    name: &'a [u8],
    /// For a list: how its length is written.
    list: Option<Kind>,
    kind: Kind,
}

struct Element<'a> {
    name: &'a [u8],
    count: u64,
    props: Vec<Prop<'a>>,
}

#[derive(Clone, Copy, PartialEq)]
enum How {
    Text,
    Little,
    Big,
}

#[derive(Clone, Copy)]
struct Values<'a> {
    rest: &'a [u8],
    how: How,
}

impl Values<'_> {
    /// (an f64 holds every value of every kind exactly)
    fn next(&mut self, kind: Kind) -> Option<f64> {
        if self.how == How::Text {
            let from = self.rest.iter().position(|b| !b.is_ascii_whitespace())?;
            let s = &self.rest[from..];
            // whole numbers by themselves: the place of a point in a list of many millions does not fit into the f32 of `number`
            let digits = s.iter().take(16).take_while(|b| b.is_ascii_digit()).count();
            if digits > 0 && s.get(digits).is_none_or(u8::is_ascii_whitespace) {
                self.rest = &s[digits..];
                return Some(s[..digits].iter().fold(0u64, |n, b| n * 10 + (b - b'0') as u64) as f64);
            }
            let (v, rest) = number(s)?;
            self.rest = rest;
            return Some(v as f64);
        }
        let big = self.how == How::Big;
        macro_rules! read {
            ($t:ty) => {{
                let (b, rest) = self.rest.split_first_chunk()?;
                self.rest = rest;
                (if big { <$t>::from_be_bytes(*b) } else { <$t>::from_le_bytes(*b) }) as f64
            }};
        }
        Some(match kind {
            Kind::I8 => read!(i8),
            Kind::U8 => read!(u8),
            Kind::I16 => read!(i16),
            Kind::U16 => read!(u16),
            Kind::I32 => read!(i32),
            Kind::U32 => read!(u32),
            Kind::F32 => read!(f32),
            Kind::F64 => read!(f64),
        })
    }
}

struct Head<'a> {
    how: How,
    elements: Vec<Element<'a>>,
    pictures: Vec<String>,
    data: &'a [u8],
}

fn head(data: &[u8]) -> Option<Head<'_>> {
    let (mut how, mut elements, mut pictures) = (None, Vec::<Element>::new(), Vec::new());
    let mut at = 0;
    for line in lines(data) {
        at += line.len() + 1;
        let mut words = line.split(u8::is_ascii_whitespace).filter(|w| !w.is_empty());
        let word = |w: Option<&[u8]>| std::str::from_utf8(w?).ok()?.parse::<u64>().ok();
        match words.next() {
            Some(b"format") => {
                how = Some(match words.next()? {
                    b"ascii" => How::Text,
                    b"binary_little_endian" => How::Little,
                    b"binary_big_endian" => How::Big,
                    _ => return None,
                });
            }
            Some(b"comment") if words.next() == Some(b"TextureFile") => {
                let name = line.trim_ascii().splitn(3, |b| *b == b' ').nth(2)?;
                pictures.push(String::from_utf8_lossy(name).into_owned());
            }
            Some(b"element") => elements.push(Element { name: words.next()?, count: word(words.next())?, props: Vec::new() }),
            Some(b"property") => {
                let mut kind = words.next()?;
                let mut list = None;
                if kind == b"list" {
                    list = Some(Kind::of(words.next()?)?);
                    kind = words.next()?;
                }
                elements.last_mut()?.props.push(Prop { name: words.next()?, list, kind: Kind::of(kind)? });
            }
            Some(b"end_header") => return Some(Head { how: how?, elements, pictures, data: data.get(at..)? }),
            _ => {}
        }
    }
    None
}

/// Where a value is in the rows of an element, and how it is written there.
#[derive(Clone, Copy)]
pub struct Column {
    /// In bytes, or as the number of the word in a text.
    pub at: usize,
    kind: Kind,
    big: bool,
}

impl Column {
    #[inline(always)]
    pub fn get(self, row: &[u8]) -> f64 {
        let r = &row[self.at..];
        if self.kind == Kind::F32 && !self.big {
            return f32::from_le_bytes([r[0], r[1], r[2], r[3]]) as f64;
        }
        Values { rest: r, how: if self.big { How::Big } else { How::Little } }.next(self.kind).unwrap_or(f64::NAN)
    }
}

/// The rows of one element, all of one size.
pub struct Table<'a> {
    pub element: &'a [u8],
    pub names: Vec<&'a [u8]>,
    pub columns: Vec<Column>,
    /// The bytes of a row; `None`: a text.
    pub row: Option<usize>,
    pub count: u64,
}

impl Table<'_> {
    pub fn find(&self, names: &[&[u8]]) -> Option<Column> {
        names.iter().find_map(|n| self.names.iter().position(|m| m == n)).map(|i| self.columns[i])
    }

    pub fn three(&self, names: [&[&[u8]]; 3]) -> Option<[Column; 3]> {
        Some([self.find(names[0])?, self.find(names[1])?, self.find(names[2])?])
    }
}

/// The elements that are not empty, and where the first one begins; `None` when one of them has lists: a file with faces is a model.
pub fn tables(file: &[u8]) -> Option<(Vec<Table<'_>>, usize)> {
    let Head { how, elements, data, .. } = head(file)?;
    let mut out = Vec::new();
    for e in elements.iter().filter(|e| e.count > 0) {
        if e.props.iter().any(|p| p.list.is_some()) {
            return None;
        }
        let mut at = 0;
        let columns = e
            .props
            .iter()
            .map(|p| {
                let c = Column { at, kind: p.kind, big: how == How::Big };
                at += if how == How::Text { 1 } else { p.kind.size() };
                c
            })
            .collect();
        out.push(Table { element: e.name, names: e.props.iter().map(|p| p.name).collect(), columns, row: (how != How::Text).then_some(at), count: e.count });
    }
    Some((out, file.len() - data.len()))
}

/// A cloud of points, when the file is one. `file`: all of it, or its beginning when it is on the disk. (A text has to be here.)
pub fn cloud(file: &[u8], source: Bytes, near: &Near) -> Option<Result<crate::Mesh, Error>> {
    let (tables, start) = tables(file)?;
    let t = tables.first().filter(|t| t.element == b"vertex")?;
    let data = &file[start..];
    if t.row.is_none() && matches!(source, Bytes::Disk(..)) {
        return None;
    }
    let at = t.three([&[b"x"], &[b"y"], &[b"z"]])?;
    let colour = t.three([&[b"red", b"diffuse_red", b"r"], &[b"green", b"diffuse_green", b"g"], &[b"blue", b"diffuse_blue", b"b"]]);
    let bright = t.find(&[b"intensity", b"scalar_Intensity", b"scalar_intensity", b"reflectance"]).filter(|_| colour.is_none());
    let full = colour.map_or(1.0, |c| 255.0 / c[0].kind.full());
    let of = |c: [f64; 3]| crate::paint::rgb(c.map(|v| (v * full + 0.5) as u8));
    let coloured = colour.is_some() || bright.is_some();
    let binary = |row: usize| {
        let rows = Rows::new(source, start as u64, row, t.count)?;
        let (low, one) = match bright {
            Some(b) => points::range(rows.sample()?.chunks_exact(row).map(|r| b.get(r)).collect()),
            None => (0.0, 0.0),
        };
        rows.points(near, |r| {
            let c = match (colour, bright) {
                (Some(c), _) => of(c.map(|c| c.get(r))),
                (_, Some(b)) => points::grey(((b.get(r) - low) * one) as f32),
                _ => PLAIN,
            };
            (at.map(|c| c.get(r)), c)
        })
    };
    let text = || {
        let (low, one) = bright.map_or((0.0, 0.0), |b| {
            let mut row = [0.0; 32];
            points::range(lines(data).take(20_000).filter_map(|l| points::numbers(l, &mut row).get(b.at).copied()).collect())
        });
        points::text(data, near, |n| {
            let three = |c: [Column; 3]| Some([*n.get(c[0].at)?, *n.get(c[1].at)?, *n.get(c[2].at)?]);
            let c = match (colour, bright) {
                (Some(c), _) => of(three(c)?),
                (_, Some(b)) => points::grey(((n.get(b.at)? - low) * one) as f32),
                _ => PLAIN,
            };
            Some((three(at)?, c))
        })
    };
    let read = t.row.map_or_else(text, binary);
    Some(read.and_then(|r| points::mesh(r, coloured, None, near)))
}

/// Which part of a colour a value is.
fn part(name: &[u8]) -> Option<usize> {
    match name {
        b"red" | b"diffuse_red" | b"r" => Some(0),
        b"green" | b"diffuse_green" | b"g" => Some(1),
        b"blue" | b"diffuse_blue" | b"b" => Some(2),
        _ => None,
    }
}

/// How many rows a thread takes at a time.
const ROWS: u64 = 1 << 12;

/// Cuts the rows of an element for the threads, and goes behind them; `false`: the file ends before the last one. `None` when it cannot
/// be said where a row begins without reading those before it.
#[allow(clippy::type_complexity)]
fn parts<'a>(v: &mut Values<'a>, e: &Element, cancel: &AtomicBool) -> Result<Option<(Vec<(Values<'a>, u64)>, bool)>, Error> {
    let mut out = Vec::new();
    let mut part = |rest: &'a [u8], rows: u64| out.push((Values { rest, how: v.how }, rows));
    if v.how == How::Text {
        // every program writes a row a line. (Nothing says it has to: `side_by_side` sees whether it was so.)
        let (mut from, mut n) = (0, 0);
        for i in memchr::memchr_iter(b'\n', v.rest) {
            if n == e.count {
                break;
            }
            n += 1;
            if n % ROWS == 0 || n == e.count {
                going(cancel)?;
                part(&v.rest[from..=i], (n - 1) % ROWS + 1);
                from = i + 1;
            }
        }
        if n + 1 == e.count {
            // (the last line of a file may have no end)
            n += 1;
            part(&v.rest[from..], (n - 1) % ROWS + 1);
            from = v.rest.len();
        }
        v.rest = &v.rest[from..];
        return Ok((n == e.count).then_some((out, true)));
    }
    if let Some((row, n)) = alike(v, e, cancel) {
        let (these, rest) = v.rest.split_at(n * row);
        these.chunks(ROWS as usize * row).for_each(|c| part(c, (c.len() / row) as u64));
        v.rest = rest;
        return Ok(Some((out, n as u64 == e.count)));
    }
    // the rows are of different length, but only the lengths of their lists have to be read to know it
    let mut at = *v;
    let mut next = || {
        for p in &e.props {
            let bytes = match p.list {
                Some(count) => usize::try_from(at.next(count)? as u64).ok()?.checked_mul(p.kind.size())?,
                None => p.kind.size(),
            };
            at.rest = at.rest.get(bytes..)?;
        }
        Some(at.rest)
    };
    let (mut from, mut n) = (v.rest, 0);
    while n < e.count {
        let Some(rest) = next() else { break };
        v.rest = rest;
        n += 1;
        if n % ROWS == 0 {
            going(cancel)?;
            part(from, ROWS);
            from = rest;
        }
    }
    part(from, n % ROWS);
    Ok(Some((out, n == e.count)))
}

/// How long the rows of a binary file are, when all are as long as the first (most files have nothing but triangles), and how many there
/// are.
fn alike(v: &Values, e: &Element, cancel: &AtomicBool) -> Option<(usize, usize)> {
    let mut at = *v;
    // where the lengths of the lists are, and what they are in the first row
    let mut said = Vec::new();
    for p in &e.props {
        let mut bytes = p.kind.size();
        if let Some(count) = p.list {
            let from = v.rest.len() - at.rest.len();
            bytes = usize::try_from(at.next(count)? as u64).ok()?.checked_mul(bytes)?;
            said.push(from..from + count.size());
        }
        at.rest = at.rest.get(bytes..)?;
    }
    let row = v.rest.len() - at.rest.len();
    let n = usize::try_from(e.count).unwrap_or(usize::MAX).min(v.rest.len() / row);
    let same = |r: &[u8]| said.iter().all(|s| r[s.clone()] == v.rest[s.clone()]);
    let all = said.is_empty() || v.rest[..n * row].par_chunks(ROWS as usize * row).all(|c| cancel.load(Ordering::Relaxed) || c.chunks_exact(row).all(same));
    all.then_some((row, n))
}

/// Reads the rows of an element, each run of them into a `T` of its own. `read` gets the values, how many rows of them to take, and how
/// much there is room for; it says `false` when the values end before. So does this.
fn side_by_side<'a, T: Default + Send>(v: &mut Values<'a>, e: &Element, most: usize, cancel: &AtomicBool, read: impl Fn(&mut Values<'a>, u64, &mut T, &Room) -> Result<bool, Error> + Sync) -> Result<(Vec<T>, bool), Error> {
    let text = v.how == How::Text;
    let start = *v;
    if let Some((parts, whole)) = parts(v, e, cancel)? {
        let room = Room::new(most, cancel);
        let made: Result<Vec<Option<T>>, Error> = parts
            .into_par_iter()
            .map(|(mut v, rows)| {
                let mut out = T::default();
                let fits = read(&mut v, rows, &mut out, &room)? && (!text || v.rest.iter().all(u8::is_ascii_whitespace));
                Ok(fits.then_some(out))
            })
            .collect();
        match made {
            Err(e) if !text || matches!(e, Error::Cancelled) => return Err(e),
            Ok(made) if made.iter().all(Option::is_some) => return Ok((made.into_iter().flatten().collect(), whole)),
            // (rows that do not keep to the lines: one after the other, then)
            _ => {}
        }
        *v = start;
    } else {
        *v = start;
    }
    let mut out = T::default();
    let whole = read(v, e.count, &mut out, &Room::new(most, cancel))?;
    Ok((vec![out], whole))
}

#[derive(Default)]
struct Points {
    at: Vec<[f32; 3]>,
    colours: Vec<u32>,
    on_picture: Vec<[f32; 2]>,
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let h = head(data).ok_or(Error::Empty)?;
    let cancel = near.cancel;
    let mut canvas = Canvas::new(max, cancel);
    let mut v = Values { rest: h.data, how: h.how };
    let mut points = Points::default();
    // (a file that ends too soon shows what is there)
    for e in h.elements.iter().filter(|e| !e.props.is_empty()) {
        if e.name == b"vertex" {
            // where each value goes: the place, the colour, the place on the picture
            let slot = |p: &Prop| match p.name {
                b"x" => 0,
                b"y" => 1,
                b"z" => 2,
                b"s" | b"u" | b"texture_u" | b"texture_s" => 6,
                b"t" | b"v" | b"texture_v" | b"texture_t" => 7,
                n => part(n).map_or(8, |k| 3 + k),
            };
            let slots: Vec<(usize, f64)> = e.props.iter().map(|p| (slot(p), if part(p.name).is_some() { p.kind.full() } else { 1.0 })).collect();
            let has = |s: usize| slots.iter().any(|(x, _)| *x == s);
            let (coloured, placed) = (has(3) && has(4) && has(5), has(6) && has(7) && !h.pictures.is_empty());
            let row = |v: &mut Values| {
                let mut row = [0.0f32; 9];
                for (p, (slot, full)) in e.props.iter().zip(&slots) {
                    if let Some(count) = p.list {
                        for _ in 0..v.next(count)? as u64 {
                            v.next(p.kind)?;
                        }
                        continue;
                    }
                    row[*slot] = (v.next(p.kind)? / full) as f32;
                }
                Some(row)
            };
            // nothing but places: straight into the list
            if !coloured && !placed && h.how != How::Text && points.at.is_empty()
                && let Some((len, n)) = alike(&v, e, cancel)
            {
                let (rows, rest) = v.rest.split_at(n * len);
                points.at = rows.par_chunks_exact(len).with_min_len(ROWS as usize).map(|r| row(&mut Values { rest: r, how: h.how }).map_or([f32::NAN; 3], |r| [r[0], r[1], r[2]])).collect();
                v.rest = rest;
                going(cancel)?;
                if (n as u64) < e.count {
                    break;
                }
                continue;
            }
            let (made, whole) = side_by_side(&mut v, e, 0, cancel, |v, rows, out: &mut Points, _| {
                for i in 0..rows {
                    if i % 4096 == 0 {
                        going(cancel)?;
                    }
                    let Some(row) = row(v) else { return Ok(false) };
                    out.at.push([row[0], row[1], row[2]]);
                    if coloured {
                        out.colours.push(rgb_of([row[3], row[4], row[5]]));
                    }
                    if placed {
                        out.on_picture.push([row[6], row[7]]);
                    }
                }
                Ok(true)
            })?;
            let (mut at, mut colours, mut on_picture) = (vec![std::mem::take(&mut points.at)], vec![std::mem::take(&mut points.colours)], vec![std::mem::take(&mut points.on_picture)]);
            for p in made {
                (at.push(p.at), colours.push(p.colours), on_picture.push(p.on_picture));
            }
            points = Points { at: joined(at, cancel), colours: joined(colours, cancel), on_picture: joined(on_picture, cancel) };
            going(cancel)?;
            if !whole {
                break;
            }
            continue;
        }
        let pictures: Vec<Option<Picture>> = if !points.on_picture.is_empty() || e.props.iter().any(|p| p.name == b"texcoord") {
            h.pictures.iter().map(|n| near.picture(n).map(|image| Picture { image, tile: [Tile::Wrap; 2], holes: false })).collect()
        } else {
            Vec::new()
        };
        // nothing but triangles without a colour: straight to their place
        if e.name == b"face" && h.how != How::Text && points.colours.is_empty() && pictures.is_empty()
            && let [Prop { name: b"vertex_indices" | b"vertex_index", list: Some(count), kind }] = e.props[..]
            && (Values { ..v }).next(count) == Some(3.0)
            && let Some((row, n)) = alike(&v, e, cancel)
        {
            let (rows, rest) = v.rest.split_at(n * row);
            canvas.many(n, PLAIN, |i| {
                let mut at = Values { rest: &rows[i * row + count.size()..], how: v.how };
                let mut corner = || at.next(kind).filter(|i| *i >= 0.0).and_then(|i| points.at.get(i as usize).copied());
                Some([corner()?, corner()?, corner()?])
            })?;
            v.rest = rest;
            if (n as u64) < e.count {
                break;
            }
            continue;
        }
        let (runs, whole) = side_by_side(&mut v, e, canvas.room(), cancel, |v, rows, run, room| faces(v, rows, e, &points, &pictures, run, room))?;
        canvas.runs(runs)?;
        if !whole {
            break;
        }
    }
    canvas.finish()
}

/// Reads rows of any other element than the points: its faces, if it has some.
fn faces(v: &mut Values, rows: u64, e: &Element, points: &Points, pictures: &[Option<Picture>], run: &mut Run, room: &Room) -> Result<bool, Error> {
    let (mut face, mut uv, mut at, mut corner_colours, mut corner_uv) = (Vec::<f64>::new(), Vec::<f64>::new(), Vec::new(), Vec::new(), Vec::new());
    let mut said = 0;
    for i in 0..rows {
        if i % 4096 == 0 || run.len() - said > 4096 {
            room.take(run.len() - said)?;
            said = run.len();
        }
        (face.clear(), uv.clear());
        let (mut own, mut has_own, mut picture) = ([0.0f32; 3], false, 0);
        for p in &e.props {
            let Some(first) = v.next(p.list.unwrap_or(p.kind)) else { return Ok(false) };
            if p.list.is_none() {
                if let Some(k) = part(p.name) {
                    own[k] = (first / p.kind.full()) as f32;
                    has_own = true;
                } else if p.name == b"texnumber" {
                    picture = first as usize;
                }
                continue;
            }
            let mut ignored = Vec::new();
            let list = match p.name {
                b"vertex_indices" | b"vertex_index" => &mut face,
                b"texcoord" => &mut uv,
                _ => &mut ignored,
            };
            for i in 0..first as u64 {
                // (the length of a list is the file's word: one of billions must stop too)
                if i % (1 << 20) == 1 << 19 {
                    room.take(0)?;
                }
                let Some(x) = v.next(p.kind) else { return Ok(false) };
                list.push(x);
            }
        }
        let mut put = |face: &[f64], uv: &[f64]| {
            (at.clear(), corner_colours.clear(), corner_uv.clear());
            at.extend(face.iter().filter_map(|&i| points.at.get(i as usize).copied()));
            // (one that names a point that is not there is left out whole)
            if at.len() < 3 || at.len() != face.len() || face.iter().any(|i| *i < 0.0) {
                return;
            }
            let mut skin = Skin::plain(if has_own { rgb_of(own) } else { PLAIN });
            if !has_own && !points.colours.is_empty() {
                corner_colours.extend(face.iter().map(|&i| points.colours[i as usize]));
                skin.corners = Some(&corner_colours);
            }
            if uv.len() == 2 * face.len() {
                corner_uv.extend(uv.chunks_exact(2).map(|c| [c[0] as f32, c[1] as f32]));
            } else if !points.on_picture.is_empty() {
                corner_uv.extend(face.iter().map(|&i| points.on_picture[i as usize]));
            }
            if !corner_uv.is_empty()
                && let Some(Some(p)) = pictures.get(picture)
            {
                skin = Skin { picture: Some((p, &corner_uv)), ..Skin::plain(PLAIN) };
            }
            run.face(&at, skin);
        };
        if e.name == b"face" {
            put(&face, &uv);
        } else if e.name == b"tristrips" {
            for strip in face.split(|i| *i < 0.0) {
                for (i, t) in strip.windows(3).enumerate() {
                    let t = if i % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] };
                    // (a strip turns a corner by naming a point twice)
                    if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                        put(&t, &[]);
                    }
                }
            }
        }
    }
    room.take(run.len() - said)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn ply(data: &[u8]) -> Result<Found, Error> {
        read(data, &Near::new(None, &AtomicBool::new(false), u64::MAX), u64::MAX)
    }

    #[test]
    fn text_and_both_binary_kinds_are_read_alike() {
        let head = |how: &str| format!("ply\r\nformat {how} 1.0\r\ncomment made by hand\r\nelement vertex 4\r\nproperty float x\r\nproperty double y\r\nproperty float z\r\nproperty uchar red\r\nproperty uchar green\r\nproperty uchar blue\r\nelement face 1\r\nproperty int quality\r\nproperty list uchar int vertex_indices\r\nelement edge 1\r\nproperty int vertex1\r\nend_header\r\n");
        let want = |f: Found| {
            assert_eq!(f.0, [[[0.0; 3], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0]], [[0.0; 3], [2.0, 3.0, 0.0], [0.0, 3.0, 0.5]]]);
            assert_eq!((f.1, f.2), (vec![0xFF8000; 2], 2));
        };
        let points = [[0.0f64, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.5]];
        let mut text = head("ascii").into_bytes();
        points.iter().for_each(|p| text.extend(format!("{} {} {} 255 128 0\n", p[0], p[1], p[2]).bytes()));
        text.extend(b"-7 4 0 1 2 3\n5\n");
        want(ply(&text).unwrap());
        for big in [false, true] {
            let mut b = head(if big { "binary_big_endian" } else { "binary_little_endian" }).into_bytes();
            let mut put = |v: &[u8]| if big { b.extend(v.iter().rev()) } else { b.extend(v) };
            for p in points {
                put(&(p[0] as f32).to_le_bytes());
                put(&p[1].to_le_bytes());
                put(&(p[2] as f32).to_le_bytes());
                [255, 128, 0].iter().for_each(|c| put(&[*c]));
            }
            put(&(-7i32).to_le_bytes());
            put(&[4]);
            (0..4i32).for_each(|i| put(&i.to_le_bytes()));
            put(&5i32.to_le_bytes());
            want(ply(&b).unwrap());
            // cut off in the middle of the last face, and a count nothing stands behind
            assert_eq!(ply(&b[..b.len() - 8]).unwrap().2, 0);
        }
    }

    #[test]
    fn strips_colours_of_faces_and_broken_ones() {
        let strip = b"ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\nelement tristrips 1\nproperty list int int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n2 2 0\n8 0 1 2 3 -1 2 3 4\n";
        assert_eq!(ply(strip).unwrap().2, 3);
        let faces = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 3\nproperty list uchar int vertex_index\nproperty float red\nproperty float green\nproperty float blue\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2 1 0 0\n3 0 1 9 0 1 0\n3 0 1 -1 0 1 0\n";
        let f = ply(faces).unwrap();
        assert_eq!((f.1.as_slice(), f.2), ([0xFF0000].as_slice(), 1));
        assert!(matches!(ply(b"ply\nformat ascii 1.0\nelement vertex 3\n"), Err(Error::Empty)));
        let stopped = AtomicBool::new(true);
        assert!(matches!(read(strip, &Near::new(None, &stopped, 1), u64::MAX), Err(Error::Cancelled)));
        assert!(matches!(read(strip, &Near::new(None, &AtomicBool::new(false), 1), 36), Err(Error::TooBig)));
    }

    #[test]
    fn many_threads_read_what_one_does() {
        const SIDE: usize = 200;
        let head = |how: &str| format!("ply\nformat {how} 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", SIDE * SIDE, 2 * SIDE * (SIDE - 1));
        let points: Vec<([f32; 3], [u8; 3])> = (0..SIDE * SIDE).map(|i| ([(i % SIDE) as f32, (i / SIDE) as f32, (i % 5) as f32 / 4.0], [(i * 7) as u8, (i / 3) as u8, 9])).collect();
        // (three corners and four in turn, now and then one that is not there)
        let faces: Vec<Vec<i32>> = (0..2 * SIDE * (SIDE - 1)).map(|n| {
            let i = (n / 2) as i32;
            let s = SIDE as i32;
            if n % 2 == 0 { vec![i, i + 1, i + s] } else if n % 999 == 0 { vec![i, i + 1, 1 << 20] } else { vec![i, i + 1, i + s, i + s - 1] }
        }).collect();
        let mut rows: Vec<String> = points.iter().map(|(p, c)| format!("{} {} {} {} {} {}", p[0], p[1], p[2], c[0], c[1], c[2])).collect();
        rows.extend(faces.iter().map(|f| format!("{} {}", f.len(), f.iter().map(i32::to_string).collect::<Vec<_>>().join(" "))));
        let text = |rows: &[String], between: &str| ply(format!("{}{}", head("ascii"), rows.join(between)).as_bytes()).unwrap();
        // all in one line: one thread; a row a line: many
        let one = text(&rows, " ");
        assert!(one.0.len() > 1_000_000 && one.1.len() == one.0.len());
        let mut b = head("binary_little_endian").into_bytes();
        points.iter().for_each(|(p, c)| (p.iter().for_each(|v| b.extend(v.to_le_bytes())), b.extend(c)).1);
        faces.iter().for_each(|f| (b.push(f.len() as u8), f.iter().for_each(|i| b.extend(i.to_le_bytes()))).1);
        // (a line too many in the middle, and the rows keep to the lines no longer)
        let mut odd = rows.clone();
        odd[SIDE] = odd[SIDE].replacen(' ', "\n", 1);
        for many in [text(&rows, "\n"), text(&rows, "\r\n"), text(&odd, "\n"), ply(&b).unwrap()] {
            assert_eq!(many.2, one.2);
            assert!(many.0 == one.0 && many.1 == one.1);
        }
        // cut off: what is there is shown
        b.truncate(b.len() - 17 * 10_000);
        let cut = ply(&b).unwrap();
        assert!(cut.2 > 0 && cut.2 < one.2 && cut.0[..1000] == one.0[..1000]);
        // no more than there is room for
        assert!(matches!(read(&b, &Near::new(None, &AtomicBool::new(false), u64::MAX), 36 * 10_000), Err(Error::TooBig)));
    }
}
