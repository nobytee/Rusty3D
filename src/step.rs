//! STEP (ISO 10303-21) to triangles: what CAD programs hand to each other. A text of numbered entries that name each other: solids of
//! faces of surfaces and edges, put together to assemblies, with colours on any of them. It has no triangles, `curved` makes them.
//! All lengths come out in millimetres: parts of one file may be written in different units.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;

use rayon::prelude::*;

use crate::curved::{Curve, Fine, Frame, Knots, ORIGIN, P, Shape, Weighted, add, cross, face, level, long, sub, times};
use crate::near::Near;
use crate::paint::{Canvas, Found, rgb_of};
use crate::{Error, PLAIN, going};

pub fn is_step_head(head: &[u8]) -> bool {
    let head = head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(head).trim_ascii_start();
    head.starts_with(b"ISO-10303-21")
}

// ---------------------------------------------------------------------------------------------------------------------
// The text
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Arg<'a> {
    To(u32),
    Number(f64),
    /// `.T.`, without the dots
    Word(&'a [u8]),
    List(Vec<Arg<'a>>),
    /// Texts, what is left out, and what is meant for programs only.
    Other,
}

impl<'a> Arg<'a> {
    fn to(&self) -> Option<u32> {
        if let Arg::To(i) = self { Some(*i) } else { None }
    }
    fn number(&self) -> Option<f64> {
        if let Arg::Number(v) = self { Some(*v) } else { None }
    }
    fn list(&self) -> &[Arg<'a>] {
        if let Arg::List(l) = self { l } else { &[] }
    }
    fn all(&self) -> impl Iterator<Item = u32> + '_ {
        self.list().iter().filter_map(Arg::to)
    }
    fn numbers(&self) -> Vec<f64> {
        self.list().iter().filter_map(Arg::number).collect()
    }
    fn yes(&self) -> bool {
        !matches!(self, Arg::Word(b"F"))
    }
}

/// Walks through the text of an entry.
struct Text<'a>(&'a [u8]);

impl<'a> Text<'a> {
    fn space(&mut self) {
        loop {
            self.0 = self.0.trim_ascii_start();
            let Some(rest) = self.0.strip_prefix(b"/*") else { return };
            self.0 = memchr::memmem::find(rest, b"*/").map_or(&[], |i| &rest[i + 2..]);
        }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n.min(self.0.len()));
        self.0 = b;
        a
    }

    fn name(&mut self) -> &'a [u8] {
        self.space();
        self.take(self.0.iter().position(|b| !(b.is_ascii_alphanumeric() || *b == b'_')).unwrap_or(self.0.len()))
    }

    /// What is between two brackets, the first one included.
    fn list(&mut self, deep: u32) -> Vec<Arg<'a>> {
        let mut out = Vec::new();
        self.space();
        if self.0.first() != Some(&b'(') || deep > 16 {
            self.0 = &[];
            return out;
        }
        self.take(1);
        loop {
            self.space();
            let Some(b) = self.0.first() else { return out };
            match b {
                b')' => {
                    self.take(1);
                    return out;
                }
                b',' => {
                    self.take(1);
                }
                b'(' => out.push(Arg::List(self.list(deep + 1))),
                b'#' => {
                    self.take(1);
                    out.push(self.digits().map_or(Arg::Other, Arg::To));
                }
                b'\'' | b'"' => {
                    let end = *b;
                    self.take(1);
                    // (two of them stand for one in the text: it only looks like two texts)
                    let n = memchr::memchr(end, self.0).map_or(self.0.len(), |i| i + 1);
                    self.take(n);
                    if self.0.first() != Some(&end) {
                        out.push(Arg::Other);
                    }
                }
                b'.' if self.0.get(1).is_some_and(|b| !b.is_ascii_digit()) => {
                    self.take(1);
                    let n = memchr::memchr(b'.', self.0).unwrap_or(self.0.len());
                    out.push(Arg::Word(self.take(n)));
                    self.take(1);
                }
                b'$' | b'*' => {
                    self.take(1);
                    out.push(Arg::Other);
                }
                b'0'..=b'9' | b'-' | b'+' | b'.' => {
                    let n = self.0.iter().position(|b| !matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')).unwrap_or(self.0.len());
                    let v = std::str::from_utf8(self.take(n)).ok().and_then(|s| s.parse().ok());
                    out.push(v.map_or(Arg::Other, Arg::Number));
                }
                _ => {
                    // a value that says what it is: LENGTH_MEASURE(25.4)
                    if self.name().is_empty() {
                        self.take(1);
                    } else {
                        out.extend(self.list(deep + 1).into_iter().next());
                    }
                }
            }
        }
    }

    fn digits(&mut self) -> Option<u32> {
        let n = self.0.iter().position(|b| !b.is_ascii_digit()).unwrap_or(self.0.len());
        std::str::from_utf8(self.take(n)).ok()?.parse().ok()
    }
}

/// An entry: a kind and what belongs to it, or several of them at once.
struct Entry<'a>(Vec<(&'a [u8], Vec<Arg<'a>>)>);

const NOTHING: Arg = Arg::Other;

impl<'a> Entry<'a> {
    fn kind(&self) -> &'a [u8] {
        self.0.first().map_or(b"", |p| p.0)
    }
    fn part(&self, kind: &[u8]) -> Option<&[Arg<'a>]> {
        self.0.iter().find(|p| p.0 == kind).map(|p| p.1.as_slice())
    }
    fn arg(&self, i: usize) -> &Arg<'a> {
        self.0.first().and_then(|p| p.1.get(i)).unwrap_or(&NOTHING)
    }
}

struct File<'a> {
    /// Number and text of each entry, in the order of the numbers.
    entries: Vec<(u32, &'a [u8])>,
}

impl<'a> File<'a> {
    fn read(data: &'a [u8], near: &Near) -> Result<File<'a>, Error> {
        let mut entries: Vec<(u32, &[u8])> = Vec::new();
        let mut from = memchr::memmem::find(data, b"DATA").ok_or(Error::Empty)?;
        while let Some(end) = end_of(&data[from..]) {
            let mut text = Text(&data[from..from + end]);
            from += end + 1;
            text.space();
            if text.0.first() == Some(&b'#') {
                text.take(1);
                if let Some(i) = text.digits() {
                    text.space();
                    if text.0.first() == Some(&b'=') {
                        text.take(1);
                        text.space();
                        entries.push((i, text.0));
                    }
                }
            }
            if entries.len() % 4096 == 0 {
                near.go_on()?;
            }
        }
        if !entries.is_sorted_by_key(|e| e.0) {
            entries.par_sort_by_key(|e| e.0);
        }
        Ok(File { entries })
    }

    fn text(&self, i: u32) -> &'a [u8] {
        // (most files count without a gap)
        let first = self.entries.first().map_or(0, |e| e.0);
        if let Some(e) = i.checked_sub(first).and_then(|k| self.entries.get(k as usize)).filter(|e| e.0 == i) {
            return e.1;
        }
        self.entries.binary_search_by_key(&i, |e| e.0).map_or(&[], |k| self.entries[k].1)
    }

    fn get(&self, i: u32) -> Entry<'a> {
        let mut text = Text(self.text(i));
        if text.0.first() != Some(&b'(') {
            let kind = text.name();
            return Entry(vec![(kind, text.list(0))]);
        }
        text.take(1);
        let mut parts = Vec::new();
        loop {
            let kind = text.name();
            if kind.is_empty() {
                return Entry(parts);
            }
            parts.push((kind, text.list(0)));
        }
    }

    fn point(&self, i: u32) -> Option<P> {
        let v = self.get(i).0.first()?.1.last()?.numbers();
        // (a flat one lacks the third)
        (v.len() >= 2).then(|| [v[0], v[1], v.get(2).copied().unwrap_or(0.0)])
    }

    fn vector(&self, i: u32) -> Option<P> {
        let e = self.get(i);
        let d = self.point(e.arg(1).to()?)?;
        Some(times(d, e.arg(2).number()? / long(d).max(1e-300)))
    }

    fn frame(&self, i: u32) -> Option<Frame> {
        let e = self.get(i);
        let dir = |k: usize| e.arg(k).to().and_then(|i| self.point(i));
        let p = self.point(e.arg(1).to()?)?;
        Some(if e.kind() == b"AXIS2_PLACEMENT_2D" { Frame::new(p, None, dir(2)) } else { Frame::new(p, dir(2), dir(3)) })
    }
}

/// Where an entry ends: the first semicolon that is not in a text or a note.
fn end_of(data: &[u8]) -> Option<usize> {
    let mut i = 0;
    loop {
        i += memchr::memchr3(b';', b'\'', b'/', &data[i..])?;
        match data[i] {
            b';' => return Some(i),
            b'\'' => i += memchr::memchr(b'\'', &data[i + 1..])? + 2,
            _ if data.get(i + 1) == Some(&b'*') => i += memchr::memmem::find(&data[i + 2..], b"*/")? + 4,
            _ => i += 1,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Curves and surfaces
// ---------------------------------------------------------------------------------------------------------------------

/// The numbers of a spline's places, each as often as it counts; `None`: evenly apart, as the kind of spline says.
fn knots(deg: usize, n: usize, how_often: Option<&Arg>, at: Option<&Arg>, kind: &[u8]) -> Option<Knots> {
    let all = match how_often.zip(at) {
        Some((m, k)) => {
            let (m, k) = (m.numbers(), k.numbers());
            if m.iter().sum::<f64>() > 1e7 {
                return None;
            }
            k.iter().zip(m).flat_map(|(k, m)| std::iter::repeat_n(*k, m as usize)).collect()
        }
        None if kind.starts_with(b"UNIFORM") => (0..n + deg + 1).map(|i| i as f64).collect(),
        None => {
            let bezier = kind.starts_with(b"BEZIER");
            let inner = n.checked_sub(deg + 1)?;
            let mut all = vec![0.0; deg + 1];
            all.extend((0..inner).map(|i| if bezier { (i / deg.max(1) + 1) as f64 } else { (i + 1) as f64 }));
            all.extend(vec![all[all.len() - 1] + 1.0; deg + 1]);
            all
        }
    };
    Knots::new(deg, n, all)
}

impl File<'_> {
    fn weighted(&self, points: impl Iterator<Item = u32>, weights: Vec<f64>) -> Option<Vec<Weighted>> {
        let one = |(i, id)| {
            let p = self.point(id)?;
            let w = weights.get(i).copied().unwrap_or(1.0);
            (w > 0.0).then(|| [p[0] * w, p[1] * w, p[2] * w, w])
        };
        points.enumerate().map(one).collect()
    }

    fn curve(&self, i: u32, deep: u32) -> Option<Curve> {
        if deep > 8 {
            return None;
        }
        let e = self.get(i);
        let radius = |k: usize| e.arg(k).number().filter(|r| *r > 0.0);
        Some(match e.kind() {
            b"LINE" => Curve::Line(self.point(e.arg(1).to()?)?, self.vector(e.arg(2).to()?)?),
            b"CIRCLE" => Curve::Round(self.frame(e.arg(1).to()?)?, [radius(2)?; 2]),
            b"ELLIPSE" => Curve::Round(self.frame(e.arg(1).to()?)?, [radius(2)?, radius(3)?]),
            b"PARABOLA" => Curve::Parabola(self.frame(e.arg(1).to()?)?, radius(2)?),
            b"HYPERBOLA" => Curve::Hyperbola(self.frame(e.arg(1).to()?)?, [radius(2)?, radius(3)?]),
            b"POLYLINE" => {
                let mut c = self.weighted(e.arg(1).all(), Vec::new())?;
                c.dedup();
                let n = c.len();
                let all = std::iter::once(0).chain(0..n).chain(n.checked_sub(1)).map(|v| v as f64).collect();
                Curve::Spline(Knots::new(1, n, all)?, c)
            }
            // (the edge says where it begins and ends)
            b"TRIMMED_CURVE" | b"SURFACE_CURVE" | b"SEAM_CURVE" | b"INTERSECTION_CURVE" => self.curve(e.arg(1).to()?, deep + 1)?,
            _ => {
                // with everything in one entry, or in several parts of it
                let whole = e.0.iter().find(|p| p.0.ends_with(b"_CURVE") || p.0 == b"B_SPLINE_CURVE_WITH_KNOTS").filter(|_| e.0.len() == 1);
                let (kind, base, places) = match whole {
                    Some((kind, a)) => (*kind, a.get(1..)?, a.get(6..)),
                    None => {
                        let kind = e.0.iter().map(|p| p.0).find(|k| k.starts_with(b"BEZIER") || k.starts_with(b"UNIFORM")).unwrap_or(b"");
                        (kind, e.part(b"B_SPLINE_CURVE")?, e.part(b"B_SPLINE_CURVE_WITH_KNOTS"))
                    }
                };
                let weights = e.part(b"RATIONAL_B_SPLINE_CURVE").and_then(|a| a.first()).map_or(Vec::new(), Arg::numbers);
                let c = self.weighted(base.get(1)?.all(), weights)?;
                let places = places.unwrap_or(&[]);
                Curve::Spline(knots(base.first()?.number()? as usize, c.len(), places.first(), places.get(1), kind)?, c)
            }
        })
    }

    /// `turn`: what a number for an angle is in radians.
    fn surface(&self, i: u32, turn: f64, deep: u32) -> Option<Shape> {
        if deep > 8 {
            return None;
        }
        let e = self.get(i);
        let number = |k: usize| e.arg(k).number();
        let frame = || self.frame(e.arg(1).to()?);
        Some(match e.kind() {
            b"PLANE" => Shape::Plane(frame()?),
            b"CYLINDRICAL_SURFACE" => Shape::Cylinder(frame()?, number(2)?),
            b"CONICAL_SURFACE" => Shape::Cone(frame()?, number(2)?, (number(3)? * turn).tan()),
            b"SPHERICAL_SURFACE" => Shape::Ball(frame()?, number(2)?),
            b"TOROIDAL_SURFACE" | b"DEGENERATE_TOROIDAL_SURFACE" => Shape::Ring(frame()?, number(2)?, number(3)?),
            b"SURFACE_OF_LINEAR_EXTRUSION" => Shape::Pulled(self.curve(e.arg(1).to()?, 0)?, self.vector(e.arg(2).to()?)?),
            b"SURFACE_OF_REVOLUTION" => {
                let a = self.get(e.arg(2).to()?);
                let z = a.arg(2).to().and_then(|i| self.point(i));
                Shape::Turned(self.curve(e.arg(1).to()?, 0)?, Frame::new(self.point(a.arg(1).to()?)?, z, None))
            }
            b"OFFSET_SURFACE" => Shape::Beside(Box::new(self.surface(e.arg(1).to()?, turn, deep + 1)?), number(2)?),
            b"RECTANGULAR_TRIMMED_SURFACE" | b"CURVE_BOUNDED_SURFACE" => self.surface(e.arg(1).to()?, turn, deep + 1)?,
            _ => {
                let whole = e.0.iter().find(|p| p.0.ends_with(b"_SURFACE") || p.0 == b"B_SPLINE_SURFACE_WITH_KNOTS").filter(|_| e.0.len() == 1);
                let (kind, base, places) = match whole {
                    Some((kind, a)) => (*kind, a.get(1..)?, a.get(8..)),
                    None => {
                        let kind = e.0.iter().map(|p| p.0).find(|k| k.starts_with(b"BEZIER") || k.starts_with(b"UNIFORM")).unwrap_or(b"");
                        (kind, e.part(b"B_SPLINE_SURFACE")?, e.part(b"B_SPLINE_SURFACE_WITH_KNOTS"))
                    }
                };
                let rows = base.get(2)?.list();
                let (nu, nv) = (rows.len(), rows.first()?.list().len());
                let weights = e.part(b"RATIONAL_B_SPLINE_SURFACE").and_then(|a| a.first()).map_or(Vec::new(), |w| w.list().iter().flat_map(Arg::numbers).collect());
                let c = self.weighted(rows.iter().flat_map(Arg::all), weights)?;
                if c.len() != nu * nv {
                    return None;
                }
                let places = places.unwrap_or(&[]);
                let deg = |k: usize| Some(base.get(k)?.number()? as usize);
                let one = |k: usize, n: usize| knots(deg(k)?, n, places.get(k), places.get(k + 2), kind);
                Shape::Spline([one(0, nu)?, one(1, nv)?], c)
            }
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Solids
// ---------------------------------------------------------------------------------------------------------------------

/// What a number is in the part of the file it stands in.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Units {
    /// in millimetres
    length: f64,
    /// in radians
    angle: f64,
}

/// Triangles that have one colour.
type Painted = (u32, Vec<[P; 3]>);

struct Solids<'a> {
    file: &'a File<'a>,
    colours: HashMap<u32, u32>,
    cancel: &'a AtomicBool,
}

impl Solids<'_> {
    /// The faces of a solid, or of whatever has faces, and the colour each has from what it belongs to.
    fn faces(&self, i: u32, colour: u32, deep: u32, out: &mut Vec<(u32, u32)>) {
        if deep > 8 {
            return;
        }
        let colour = self.colours.get(&i).copied().unwrap_or(colour);
        let e = self.file.get(i);
        let mut go = |i: u32| self.faces(i, colour, deep + 1, out);
        match e.kind() {
            b"MANIFOLD_SOLID_BREP" | b"FACETED_BREP" => e.arg(1).to().into_iter().for_each(&mut go),
            b"BREP_WITH_VOIDS" => e.arg(1).to().into_iter().chain(e.arg(2).all()).for_each(&mut go),
            b"ORIENTED_CLOSED_SHELL" | b"ORIENTED_OPEN_SHELL" | b"ORIENTED_FACE" => e.arg(2).to().into_iter().for_each(&mut go),
            b"SHELL_BASED_SURFACE_MODEL" | b"FACE_BASED_SURFACE_MODEL" | b"CLOSED_SHELL" | b"OPEN_SHELL" | b"CONNECTED_FACE_SET" | b"GEOMETRIC_SET" => {
                e.arg(1).all().for_each(&mut go)
            }
            b"ADVANCED_FACE" | b"FACE_SURFACE" | b"FACE" => out.push((i, colour)),
            _ => {}
        }
    }

    /// The edges of a loop: each, and whether it is walked from its beginning to its end.
    fn edges(&self, l: &Entry) -> Vec<(u32, bool)> {
        if l.kind() != b"EDGE_LOOP" {
            return Vec::new();
        }
        let one = |i| {
            let e = self.file.get(i);
            Some((e.arg(3).to()?, e.arg(4).yes()))
        };
        l.arg(1).all().filter_map(one).collect()
    }

    /// The two ends of an edge.
    fn ends(&self, e: &Entry) -> Option<[P; 2]> {
        let p = |k: usize| self.file.point(self.file.get(e.arg(k).to()?).arg(1).to()?);
        Some([p(1)?, p(2)?])
    }

    fn edge(&self, i: u32, fine: Fine) -> Option<Vec<P>> {
        let e = self.file.get(i);
        let [a, b] = self.ends(&e)?;
        let same = e.arg(1).to() == e.arg(2).to() || a == b;
        Some(match e.arg(3).to().and_then(|c| self.file.curve(c, 0)) {
            Some(c) => c.between(a, b, same, e.arg(4).yes(), fine),
            None => vec![a, b],
        })
    }

    /// The triangles of a solid, in millimetres.
    fn drawn(&self, i: u32, units: Units, colour: u32) -> Result<Vec<Painted>, Error> {
        going(self.cancel)?;
        let mut faces = Vec::new();
        self.faces(i, colour, 0, &mut faces);
        // the loops of each face; those walked against the clock seen from outside go the right way round
        struct Face {
            colour: u32,
            surface: Option<u32>,
            same: bool,
            loops: Vec<(u32, bool)>,
        }
        let faces: Vec<Face> = faces
            .par_iter()
            .map(|(i, colour)| {
                let e = self.file.get(*i);
                let bound = |i| {
                    let b = self.file.get(i);
                    Some((b.arg(1).to()?, b.arg(2).yes()))
                };
                Face { colour: *colour, surface: e.arg(2).to(), same: e.arg(3).yes(), loops: e.arg(1).all().filter_map(bound).collect() }
            })
            .collect();
        let mut edges: Vec<u32> = faces.par_iter().flat_map_iter(|f| f.loops.iter().flat_map(|(l, _)| self.edges(&self.file.get(*l))).map(|e| e.0)).collect();
        edges.par_sort_unstable();
        edges.dedup();
        going(self.cancel)?;
        const NONE: [P; 2] = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        let wider = |a: [P; 2], b: [P; 2]| -> [P; 2] { [std::array::from_fn(|k| a[0][k].min(b[0][k])), std::array::from_fn(|k| a[1][k].max(b[1][k]))] };
        let around = edges.par_iter().filter_map(|i| self.ends(&self.file.get(*i))).map(|[a, b]| wider([a, a], [b, b])).reduce(|| NONE, wider);
        // (a ball or a disc has a single point: then its curves say how large it is)
        let size = Some(long(sub(around[1], around[0]))).filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(0.0);
        let fine = Fine { off: if size > 0.0 { size * 1.5e-4 } else { 1e-3 / units.length } };
        let drawn: Vec<Option<Vec<P>>> =
            edges.par_iter().map(|i| if going(self.cancel).is_ok() { self.edge(*i, fine) } else { None }).collect();
        going(self.cancel)?;
        let edge = |i: u32| edges.binary_search(&i).ok().and_then(|k| drawn[k].as_deref());
        let made: Vec<Painted> = faces
            .par_iter()
            .map(|f| {
                if going(self.cancel).is_err() {
                    return (f.colour, Vec::new());
                }
                let mut loops: Vec<Vec<P>> = Vec::new();
                for (l, forth) in &f.loops {
                    let l = self.file.get(*l);
                    let mut points: Vec<P> = Vec::new();
                    let edges = self.edges(&l);
                    // (each edge there and back: the seam of a whole ball or ring, or a slit. It encloses nothing)
                    if !edges.is_empty() && edges.iter().all(|(i, forth)| edges.contains(&(*i, !forth))) {
                        continue;
                    }
                    if l.kind() == b"POLY_LOOP" {
                        points.extend(l.arg(1).all().filter_map(|i| self.file.point(i)));
                    }
                    for (i, forth) in edges {
                        let Some(e) = edge(i) else { continue };
                        let last = e.len() - 1;
                        if forth { points.extend(&e[..last]) } else { points.extend(e[1..].iter().rev()) }
                    }
                    if !forth {
                        points.reverse();
                    }
                    points.dedup();
                    if points.len() > 1 {
                        loops.push(points);
                    }
                }
                let shape = f.surface.and_then(|i| self.file.surface(i, units.angle, 0));
                let mut tris = shape.map_or_else(|| level(&loops, fine), |s| face(&s, &loops, f.same, fine));
                tris.iter_mut().flatten().for_each(|p| *p = times(*p, units.length));
                (f.colour, tris)
            })
            .collect();
        going(self.cancel)?;
        // (one list for each colour)
        let mut by: Vec<Painted> = Vec::new();
        for (c, tris) in made {
            match by.iter_mut().find(|b| b.0 == c) {
                Some(b) => b.1.extend(tris),
                None => by.push((c, tris)),
            }
        }
        Ok(by)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Colours, units and assemblies
// ---------------------------------------------------------------------------------------------------------------------

impl File<'_> {
    /// The colour of a surface that a style ends in.
    fn colour(&self, i: u32, deep: u32) -> Option<u32> {
        let e = self.get(i);
        match e.kind() {
            b"COLOUR_RGB" => Some(rgb_of([e.arg(1).number()? as f32, e.arg(2).number()? as f32, e.arg(3).number()? as f32])),
            b"DRAUGHTING_PRE_DEFINED_COLOUR" => {
                let text = self.text(i);
                let name = text.split(|b| *b == b'\'').nth(1)?.to_ascii_lowercase();
                Some(match name.as_slice() {
                    b"red" => 0xFF0000,
                    b"green" => 0x00FF00,
                    b"blue" => 0x0000FF,
                    b"yellow" => 0xFFFF00,
                    b"magenta" => 0xFF00FF,
                    b"cyan" => 0x00FFFF,
                    b"black" => 0x000000,
                    b"white" => 0xFFFFFF,
                    _ => return None,
                })
            }
            // (lines and points have colours too)
            k if deep < 10 && (k.starts_with(b"PRESENTATION_STYLE") || k.starts_with(b"SURFACE_S") || k.starts_with(b"FILL_AREA_STYLE")) => {
                let args = &e.0.first()?.1;
                args.iter().flat_map(|a| a.to().into_iter().chain(a.all())).find_map(|i| self.colour(i, deep + 1))
            }
            _ => None,
        }
    }

    /// What the numbers of a representation mean: its context says so.
    fn units(&self, context: Option<u32>) -> Units {
        let mut units = Units { length: 1.0, angle: 1.0 };
        let Some(c) = context.map(|i| self.get(i)) else { return units };
        for u in c.part(b"GLOBAL_UNIT_ASSIGNED_CONTEXT").and_then(|a| a.first()).into_iter().flat_map(Arg::all) {
            let e = self.get(u);
            if let Some(v) = self.unit(&e, 0).filter(|v| *v > 0.0 && v.is_finite()) {
                if e.part(b"LENGTH_UNIT").is_some() {
                    units.length = v * 1000.0;
                } else if e.part(b"PLANE_ANGLE_UNIT").is_some() {
                    units.angle = v;
                }
            }
        }
        units
    }

    /// In metres, or radians.
    fn unit(&self, e: &Entry, deep: u32) -> Option<f64> {
        if let Some(si) = e.part(b"SI_UNIT") {
            // (in an entry with several parts the first argument is the prefix)
            let Some(Arg::Word(prefix)) = si.first() else { return Some(1.0) };
            return Some(match *prefix {
                b"KILO" => 1e3,
                b"HECTO" => 1e2,
                b"DECA" => 1e1,
                b"DECI" => 1e-1,
                b"CENTI" => 1e-2,
                b"MILLI" => 1e-3,
                b"MICRO" => 1e-6,
                b"NANO" => 1e-9,
                _ => 1.0,
            });
        }
        // so many of another
        let m = self.get(e.part(b"CONVERSION_BASED_UNIT").filter(|_| deep < 4)?.get(1)?.to()?);
        let of = m.0.iter().find(|p| p.1.len() >= 2)?;
        Some(of.1[0].number()? * self.unit(&self.get(of.1[1].to()?), deep + 1)?)
    }
}

/// Turned and moved: where the three directions go, and the place.
#[derive(Clone, Copy)]
struct Place(Frame);

impl Place {
    /// What lay at `from` lies at `to` then.
    fn from_to(from: &Frame, to: &Frame) -> Place {
        let turn = |d: P| {
            let q = from.of(add(from.p, d));
            sub(to.at(q), to.p)
        };
        let (x, y) = (turn(ORIGIN.x), turn(ORIGIN.y));
        Place(Frame { p: to.at(from.of([0.0; 3])), x, y, z: cross(x, y) })
    }

    /// First this one, then `next`.
    fn then(&self, next: &Place) -> Place {
        let turn = |d: P| sub(next.0.at(d), next.0.p);
        Place(Frame { p: next.0.at(self.0.p), x: turn(self.0.x), y: turn(self.0.y), z: turn(self.0.z) })
    }
}

/// Representations that are the same thing in the same place.
struct Groups(HashMap<u32, u32>);

impl Groups {
    fn of(&self, mut i: u32) -> u32 {
        while let Some(&up) = self.0.get(&i) {
            i = up;
        }
        i
    }
    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.of(a), self.of(b));
        if a != b {
            self.0.insert(a, b);
        }
    }
}

/// How many times parts may be put somewhere: a file of a few lines could ask for any number.
const PUT_MOST: usize = 200_000;

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let file = File::read(data, near)?;
    let (mut styled, mut reps, mut same, mut placed, mut products) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, text) in &file.entries {
        let kind = Text(text).name();
        match kind {
            b"STYLED_ITEM" | b"OVER_RIDING_STYLED_ITEM" => styled.push(*i),
            b"SHAPE_REPRESENTATION_RELATIONSHIP" => same.push(*i),
            b"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION" => placed.push(*i),
            b"SHAPE_DEFINITION_REPRESENTATION" => products.push(*i),
            k if k.ends_with(b"SHAPE_REPRESENTATION") => reps.push(*i),
            _ => {}
        }
    }
    near.go_on()?;
    // a style that overrides another one counts, whatever comes first
    styled.sort_by_key(|i| file.text(*i).starts_with(b"OVER"));
    let look = |i: &u32| {
        let e = file.get(*i);
        Some((e.arg(2).to()?, e.arg(1).all().find_map(|s| file.colour(s, 0))?))
    };
    let colours: HashMap<u32, u32> = styled.par_iter().filter_map(look).collect::<Vec<_>>().into_iter().collect();
    near.go_on()?;

    let mut groups = Groups(HashMap::new());
    for i in same {
        let e = file.get(i);
        if let (Some(a), Some(b)) = (e.arg(2).to(), e.arg(3).to()) {
            groups.join(a, b);
        }
    }
    // the product each representation shows: it says which of two is the part and which the assembly
    let of_shape = |i: u32| file.get(i).arg(2).to();
    let product: HashMap<u32, u32> = products
        .iter()
        .filter_map(|i| {
            let e = file.get(*i);
            Some((groups.of(e.arg(1).to()?), of_shape(e.arg(0).to()?)?))
        })
        .collect();

    let mut solids: HashMap<u32, Vec<(u32, Units, u32)>> = HashMap::new();
    let mut parts: HashMap<u32, Vec<(u32, Place)>> = HashMap::new();
    let mut is_part: HashSet<u32> = HashSet::new();
    let mut unit_of: HashMap<u32, Units> = HashMap::new();
    let units = |i: u32| file.units(file.get(i).arg(2).to());
    for i in &reps {
        let e = file.get(*i);
        let (g, u) = (groups.of(*i), units(*i));
        unit_of.insert(*i, u);
        let colour = colours.get(i).copied().unwrap_or(PLAIN);
        for item in e.arg(1).all() {
            let text = file.text(item);
            if text.starts_with(b"MAPPED_ITEM") {
                let m = file.get(item);
                let put = || {
                    let map = file.get(m.arg(1).to()?);
                    let rep = map.arg(1).to()?;
                    let place = Place::from_to(&scaled(file.frame(map.arg(0).to()?)?, units(rep)), &scaled(file.frame(m.arg(2).to()?)?, u));
                    Some((groups.of(rep), place))
                };
                if let Some((part, place)) = put() {
                    parts.entry(g).or_default().push((part, place));
                    is_part.insert(part);
                }
            } else if !text.starts_with(b"AXIS") {
                let list = solids.entry(g).or_default();
                if !list.iter().any(|s| s.0 == item) {
                    list.push((item, u, colour));
                }
            }
        }
    }
    for i in placed {
        let e = file.get(i);
        let put = || {
            let r = file.get(e.arg(0).to()?);
            let of = r.part(b"REPRESENTATION_RELATIONSHIP")?;
            let (a, b) = (of.get(2)?.to()?, of.get(3)?.to()?);
            let by = file.get(r.part(b"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")?.first()?.to()?);
            let u = |i: u32| unit_of.get(&i).copied().unwrap_or(Units { length: 1.0, angle: 1.0 });
            let (from, to) = (scaled(file.frame(by.arg(2).to()?)?, u(a)), scaled(file.frame(by.arg(3).to()?)?, u(b)));
            let (a, b) = (groups.of(a), groups.of(b));
            // (the part comes first; where the products say otherwise, the file means it the other way round)
            let used = e.arg(1).to().and_then(of_shape).map(|i| file.get(i));
            let whole = used.as_ref().and_then(|u| u.arg(3).to());
            let turned = whole.is_some() && product.get(&a) == whole.as_ref() && product.get(&b) != whole.as_ref();
            Some(if turned { (a, b, Place::from_to(&to, &from)) } else { (b, a, Place::from_to(&from, &to)) })
        };
        if let Some((whole, part, place)) = put().filter(|p| p.0 != p.1) {
            parts.entry(whole).or_default().push((part, place));
            is_part.insert(part);
        }
    }

    // some files name each solid once more by itself, beside the part that is put somewhere: that one is not to be seen
    let mut shown: HashMap<u32, u32> = HashMap::new();
    for (g, list) in &solids {
        let rank = |g: &u32| (!is_part.contains(g), !parts.contains_key(g), *g);
        for (item, ..) in list {
            shown.entry(*item).and_modify(|was| *was = *std::cmp::min_by_key(&*was, g, |g| rank(g))).or_insert(*g);
        }
    }
    let placed = |g: &u32| is_part.contains(g);
    solids.iter_mut().for_each(|(g, list)| list.retain(|s| shown[&s.0] == *g || placed(g)));
    solids.retain(|_, list| !list.is_empty());

    // from the whole down to its parts
    let mut roots: Vec<u32> = solids.keys().chain(parts.keys()).copied().filter(|g| !is_part.contains(g)).collect();
    if roots.is_empty() {
        roots = solids.keys().copied().collect();
    }
    roots.sort_unstable();
    roots.dedup();
    let mut put: HashMap<u32, Vec<Place>> = HashMap::new();
    let mut look: Vec<(u32, Place, u32)> = roots.into_iter().map(|g| (g, Place(ORIGIN), 0)).collect();
    let mut count = 0;
    while let Some((g, place, deep)) = look.pop() {
        count += 1;
        if count > PUT_MOST {
            return Err(Error::TooBig);
        }
        put.entry(g).or_default().push(place);
        if deep < 32 {
            look.extend(parts.get(&g).into_iter().flatten().map(|(part, p)| (*part, p.then(&place), deep + 1)));
        }
    }

    let make = Solids { file: &file, colours, cancel: near.cancel };
    let mut all: Vec<(u32, u32, Units, u32)> = solids.iter().filter(|(g, _)| put.contains_key(g)).flat_map(|(g, s)| s.iter().map(|s| (*g, s.0, s.1, s.2))).collect();
    all.sort_unstable_by_key(|s| s.1);
    let drawn: Vec<(u32, Vec<Painted>)> = all.par_iter().map(|(g, i, u, c)| Ok((*g, make.drawn(*i, *u, *c)?))).collect::<Result<_, Error>>()?;
    let mut canvas = Canvas::new(max, near.cancel);
    for (g, painted) in &drawn {
        for place in &put[g] {
            for (colour, tris) in painted.iter().filter(|p| !p.1.is_empty()) {
                canvas.many(tris.len(), *colour, |i| Some(tris[i].map(|p| place.0.at(p).map(|v| v as f32))))?;
            }
        }
    }
    canvas.finish()
}

fn scaled(f: Frame, u: Units) -> Frame {
    Frame { p: times(f.p, u.length), ..f }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(text: &str) -> Result<Found, Error> {
        let text = format!("ISO-10303-21;\nHEADER;\nFILE_NAME('a;b''c','',(''),(''),'','','');\nENDSEC;\nDATA;\n{text}\nENDSEC;\nEND-ISO-10303-21;\n");
        assert!(is_step_head(text.as_bytes()));
        read(text.as_bytes(), &Near::new(None, &AtomicBool::new(false), u64::MAX), u64::MAX)
    }

    /// A disc of radius 2 with a colour, in a representation (#50) of its own; lengths in `unit`.
    fn disc(unit: &str) -> String {
        format!(
            "#1=CARTESIAN_POINT('',(0.,0.,0.));#2=DIRECTION('',(0.,0.,1.));#3=DIRECTION('',(1.,0.,0.));#4=AXIS2_PLACEMENT_3D('',#1,#2,#3);\n\
             #5=CIRCLE('',#4,2.);#6=CARTESIAN_POINT('it''s; here',(2.,0.,0.));#7=VERTEX_POINT('',#6);#8=EDGE_CURVE('',#7,#7,#5,.T.);\n\
             #9=ORIENTED_EDGE('',*,*,#8,.T.);#10=EDGE_LOOP('',(#9));#11=FACE_OUTER_BOUND('',#10,.T.);#12=PLANE('',#4); /* a note; #13=X() */\n\
             #13=ADVANCED_FACE('',(#11),#12,.T.);#14=OPEN_SHELL('',(#13));#15=SHELL_BASED_SURFACE_MODEL('',(#14));\n\
             #20=COLOUR_RGB('',1.,0.,0.);#21=FILL_AREA_STYLE_COLOUR('',#20);#22=FILL_AREA_STYLE('',(#21));#23=SURFACE_STYLE_FILL_AREA(#22);\n\
             #24=SURFACE_SIDE_STYLE('',(#23));#25=SURFACE_STYLE_USAGE(.BOTH.,#24);#26=PRESENTATION_STYLE_ASSIGNMENT((#25));#27=STYLED_ITEM('',(#26),#14);\n\
             {unit}\n#41=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#40))REPRESENTATION_CONTEXT('',''));\n\
             #50=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#15,#4),#41);\n"
        )
    }

    fn bounds(f: &Found) -> [[f32; 2]; 3] {
        std::array::from_fn(|k| f.0.iter().flatten().fold([f32::MAX, f32::MIN], |b, p| [b[0].min(p[k]), b[1].max(p[k])]))
    }

    const MM: &str = "#40=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));";
    const INCH: &str = "#38=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));#39=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#38);\
                        #40=(CONVERSION_BASED_UNIT('INCH',#39)LENGTH_UNIT()NAMED_UNIT(#38));";

    #[test]
    fn a_coloured_disc_in_its_units() {
        for (unit, r) in [(MM, 2.0), (INCH, 50.8), ("", 2.0)] {
            let f = step(&disc(unit)).unwrap();
            assert!(f.0.len() > 10 && f.1.iter().all(|c| *c == 0xFF0000));
            let b = bounds(&f);
            assert!((b[0][0] + r).abs() < r * 0.02 && (b[0][1] - r).abs() < 1e-3 && b[2] == [0.0, 0.0], "{b:?}");
        }
    }

    #[test]
    fn an_assembly_puts_its_parts_where_they_belong() {
        // twice: moved up by 5, and turned to the side; the relation once written the other way round
        let more = "#60=SHAPE_REPRESENTATION('',(#4,#63,#66),#41);#61=CARTESIAN_POINT('',(0.,0.,5.));#63=AXIS2_PLACEMENT_3D('',#61,#2,#3);\n\
            #64=CARTESIAN_POINT('',(10.,0.,0.));#66=AXIS2_PLACEMENT_3D('',#64,#3,#2);\n\
            #70=ITEM_DEFINED_TRANSFORMATION('','',#4,#63);#71=(REPRESENTATION_RELATIONSHIP('','',#50,#60)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#70)SHAPE_REPRESENTATION_RELATIONSHIP());\n\
            #72=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#71,#73);#73=PRODUCT_DEFINITION_SHAPE('','',#74);#74=NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','','',#90,#91,$);\n\
            #80=ITEM_DEFINED_TRANSFORMATION('','',#66,#4);#81=(REPRESENTATION_RELATIONSHIP('','',#60,#50)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#80)SHAPE_REPRESENTATION_RELATIONSHIP());\n\
            #82=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#81,#73);\n\
            #90=PRODUCT_DEFINITION('','',$,$);#91=PRODUCT_DEFINITION('','',$,$);#92=PRODUCT_DEFINITION_SHAPE('','',#90);#93=PRODUCT_DEFINITION_SHAPE('','',#91);\n\
            #94=SHAPE_DEFINITION_REPRESENTATION(#92,#60);#95=SHAPE_DEFINITION_REPRESENTATION(#93,#50);\n";
        let one = step(&disc(MM)).unwrap();
        let f = step(&(disc(MM) + more)).unwrap();
        assert_eq!(f.0.len(), 2 * one.0.len());
        // the solid once more, by itself: it is there already
        let again = "#99=SHAPE_REPRESENTATION('solid data',(#15),#41);\n";
        assert_eq!(step(&(disc(MM) + more + again)).unwrap().0.len(), f.0.len());
        assert_eq!(step(&(disc(MM) + again)).unwrap().0.len(), one.0.len());
        let b = bounds(&f);
        assert!((b[0][1] - 10.0).abs() < 1e-4 && (b[2][1] - 5.0).abs() < 1e-4 && (b[2][0] + 2.0).abs() < 0.05, "{b:?}");
    }

    /// A whole ball has no edge but its seam, and that one twice.
    #[test]
    fn a_whole_ball_is_round() {
        let ball = disc(MM)
            .replace("#9=ORIENTED_EDGE('',*,*,#8,.T.);#10=EDGE_LOOP('',(#9));", "#9=ORIENTED_EDGE('',*,*,#8,.T.);#19=ORIENTED_EDGE('',*,*,#8,.F.);#10=EDGE_LOOP('',(#9,#19));")
            .replace("PLANE('',#4)", "SPHERICAL_SURFACE('',#4,2.)");
        let b = bounds(&step(&ball).unwrap());
        assert!(b.iter().flatten().all(|v| (v.abs() - 2.0).abs() < 0.02), "{b:?}");
    }

    #[test]
    fn what_is_broken_costs_no_more_than_itself() {
        assert!(!is_step_head(b"solid step") && is_step_head(b"\xEF\xBB\xBF\nISO-10303-21;"));
        let whole = disc(MM);
        // cut off anywhere, or with entries that name themselves: no panic, no endless round
        for n in (0..whole.len()).step_by(7) {
            let _ = step(&whole[..n]);
        }
        assert!(step("#1=SHAPE_REPRESENTATION('',(#1),#1);#2=CONNECTED_FACE_SET('',(#2));#3=SHAPE_REPRESENTATION('',(#2),#3);").unwrap().0.is_empty());
        assert!(step(&whole.replace("PLANE(", "UNKNOWN(")).unwrap().0.len() > 10);
    }
}
