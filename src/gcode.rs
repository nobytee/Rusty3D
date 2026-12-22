//! G-code to triangles: what a printer lays down, line by line, as thin bodies; of a file for a mill or a laser its cuts.
//!
//! A G-code file has no shape in it, only where the nozzle goes. A move that also feeds filament leaves a line behind, as wide and high
//! as the slicer says in its comments, or as the filament fed makes it. The colours are the filaments' when there are several, and else
//! those every slicer has for the parts of a print: walls, infill, supports.
//!
//! Also read: Prusa's binary G-code, which is the same text packed in blocks.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

use memchr::{memchr, memchr2, memmem};
use rayon::prelude::*;

use crate::near::Near;
use crate::paint::Found;
use crate::three_mf::{broken, ini_colours};
use crate::{Error, PLAIN, Tri, going};

/// From how many pieces of lines on those inside the print, which nobody sees, are left out.
const MANY: usize = 1_000_000;
/// A filament's cross-section in mm², if the file does not say it is another one.
const FILAMENT: f64 = 1.75 * 1.75 * std::f64::consts::PI / 4.0;

const BINARY: &[u8] = b"GCDE";

/// Whether this is G-code: most of the lines at its start that say anything are commands. (`.nc` is also what weather data comes in, and
/// `.g` more than one language.)
pub fn is_gcode_head(head: &[u8]) -> bool {
    if head.starts_with(BINARY) {
        return true;
    }
    if head.is_empty() || head.contains(&0) {
        return false;
    }
    let (mut commands, mut others, mut notes) = (0, 0, 0);
    for l in head.split(|b| *b == b'\n').map(<[u8]>::trim_ascii) {
        match l {
            [] | [b'%', ..] | [b'(', ..] => {}
            [b';', ..] => notes += 1,
            // (also `N10 G1`, and a line of a mill's that goes on with the last command)
            [b'G' | b'M' | b'T' | b'N' | b'X' | b'Y' | b'Z' | b'F' | b'S' | b'g' | b'm' | b't' | b'n' | b'x' | b'y' | b'z', b'0'..=b'9' | b'-' | b'.', ..] => commands += 1,
            _ => others += 1,
        }
    }
    // (a head of pictures and settings alone is a slicer's, too)
    if commands == 0 { others == 0 && notes > 3 } else { commands >= others }
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let unpacked = if data.starts_with(BINARY) { Some(unpacked(data, near)?) } else { None };
    let data = unpacked.as_deref().unwrap_or(data);
    let mut lines = Lines::read(data, false, near.cancel)?;
    if lines.paths.is_empty() {
        // nothing is fed anywhere: a mill, a laser or a pen
        lines = Lines::read(data, true, near.cancel)?;
    }
    lines.bodies(max, near)
}

// ---------------------------------------------------------------------------------------------------------------------
// Which part of the print
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The file does not say.
    None,
    /// What the printer's own start and end code lays down: a line at the edge of the bed to clean the nozzle.
    Custom,
    Outer,
    Inner,
    Overhang,
    Infill,
    Solid,
    Top,
    Bottom,
    Bridge,
    Gap,
    Skirt,
    Support,
    Interface,
    Tower,
    Ironing,
}

impl Part {
    /// By the name the slicer gives it (`External perimeter`, `Outer wall`, `WALL-OUTER`).
    fn of(name: &[u8]) -> Part {
        let name = String::from_utf8_lossy(name).to_ascii_lowercase();
        let has = |w: &str| name.contains(w);
        // (the order matters: a `support interface` is a support, too)
        match () {
            _ if has("custom") => Part::Custom,
            _ if has("interface") => Part::Interface,
            _ if has("support") => Part::Support,
            _ if has("skirt") || has("brim") || has("raft") => Part::Skirt,
            _ if has("tower") || has("prime") || has("flush") => Part::Tower,
            _ if has("overhang") => Part::Overhang,
            _ if has("bridge") => Part::Bridge,
            _ if has("ironing") => Part::Ironing,
            _ if has("outer") || has("external") => Part::Outer,
            _ if has("wall") || has("perimeter") || has("inset") => Part::Inner,
            _ if has("gap") => Part::Gap,
            _ if has("bottom") => Part::Bottom,
            _ if has("top") || has("skin") => Part::Top,
            _ if has("solid") || has("vertical shell") => Part::Solid,
            _ if has("fill") => Part::Infill,
            _ => Part::None,
        }
    }

    fn colour(self) -> u32 {
        match self {
            Part::None | Part::Custom => PLAIN,
            Part::Outer => 0xff8a3d,
            Part::Inner => 0xffe04d,
            Part::Overhang => 0x3b4ff0,
            Part::Infill => 0xb03a33,
            Part::Solid => 0x9654cc,
            Part::Top => 0xf04848,
            Part::Bottom => 0x665cc7,
            Part::Bridge => 0x4d80ba,
            Part::Gap => 0xf2f2f2,
            Part::Skirt => 0x12a386,
            Part::Support => 0x35c43f,
            Part::Interface => 0x178a2e,
            Part::Tower => 0xb3e3ab,
            Part::Ironing => 0xff8c69,
        }
    }

    /// Inside, behind the walls.
    fn hidden(self) -> bool {
        matches!(self, Part::Inner | Part::Infill | Part::Solid | Part::Gap)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The text
// ---------------------------------------------------------------------------------------------------------------------

/// A line the nozzle draws without a stop: a run of `Lines::points`.
struct Path {
    from: usize,
    to: usize,
    width: f32,
    height: f32,
    part: Part,
    tool: u32,
}

#[derive(Default)]
struct Lines {
    points: Vec<[f32; 3]>,
    paths: Vec<Path>,
    /// The filaments' colours, by the tool.
    filaments: Vec<u32>,
    cuts: bool,
}

/// Where the machine is and how it takes what it is told.
struct Machine {
    at: [f64; 3],
    fed: f64,
    /// Numbers are steps from where it is, not places. (the filament has its own)
    steps: bool,
    feed_steps: Option<bool>,
    unit: f64,
    /// The last of `G0` to `G3`: a mill's file does not say it again.
    motion: u32,
    /// `G17`: arcs lie flat.
    flat: bool,
    tool: u32,
    part: Part,
    width: Option<f32>,
    height: Option<f32>,
    /// The height the last line was drawn at, and what that is above the one before.
    layer: f64,
    thick: f32,
    filament: f64,
    /// The filament the open path has taken, and its length.
    taken: f64,
    long: f64,
}

/// A number without an exponent, and what follows it: the next letter may come at once (`X1.5Y2E.03`).
fn number(s: &[u8]) -> Option<(f64, &[u8])> {
    let (minus, mut i) = match s.first()? {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let (mut all, mut scale, mut digits, mut point) = (0.0f64, 1.0f64, 0, false);
    while let Some(b) = s.get(i) {
        match b {
            b'0'..=b'9' => {
                all = all * 10.0 + (b - b'0') as f64;
                digits += 1;
                if point {
                    scale *= 10.0;
                }
            }
            b'.' if !point => point = true,
            _ => break,
        }
        i += 1;
    }
    let v = all / scale;
    (digits > 0 && v.is_finite()).then_some((if minus { -v } else { v }, &s[i..]))
}

/// `WIDTH:0.45` and `LINE_WIDTH: 0.45`
fn said(note: &[u8], names: [&[u8]; 2]) -> Option<f32> {
    let rest = names.iter().find_map(|n| note.strip_prefix(*n))?.trim_ascii_start();
    number(rest).map(|n| n.0 as f32).filter(|v| (0.01..20.0).contains(v))
}

impl Lines {
    /// `cuts`: every move that is no rapid one draws a line, not only those that feed filament.
    fn read(data: &[u8], cuts: bool, cancel: &AtomicBool) -> Result<Lines, Error> {
        let mut out = Lines { cuts, ..Lines::default() };
        let mut m = Machine {
            at: [0.0; 3],
            fed: 0.0,
            steps: false,
            feed_steps: None,
            unit: 1.0,
            motion: 0,
            flat: true,
            tool: 0,
            part: Part::None,
            width: None,
            height: None,
            layer: 0.0,
            thick: 0.2,
            filament: FILAMENT,
            taken: 0.0,
            long: 0.0,
        };
        let mut colours = Vec::new();
        let mut rest = data;
        let mut n = 0u32;
        while !rest.is_empty() {
            n += 1;
            if n & 0xfff == 0 {
                going(cancel)?;
            }
            let end = memchr(b'\n', rest).unwrap_or(rest.len());
            let line = rest[..end].trim_ascii();
            rest = &rest[(end + 1).min(rest.len())..];
            match line {
                [] => {}
                [b';', note @ ..] => m.note(note, &mut colours),
                _ => m.line(line, &mut out)?,
            }
        }
        m.end(&mut out);
        out.filaments = ini_colours(&colours);
        Ok(out)
    }
}

impl Machine {
    fn note(&mut self, note: &[u8], colours: &mut Vec<u8>) {
        let note = note.trim_ascii_start();
        // (nearly all comments are none of ours: the first letter says so)
        match note.first() {
            Some(b'T') if note.starts_with(b"TYPE:") => self.part = Part::of(&note[5..]),
            Some(b'F') if note.starts_with(b"FEATURE:") => self.part = Part::of(&note[8..]),
            // (Simplify3D)
            Some(b'f') if note.starts_with(b"feature ") => self.part = Part::of(&note[8..]),
            Some(b'W' | b'L' | b'H') => {
                if let Some(v) = said(note, [b"WIDTH:", b"LINE_WIDTH:"]) {
                    self.width = Some(v);
                } else if let Some(v) = said(note, [b"HEIGHT:", b"LAYER_HEIGHT:"]) {
                    self.height = Some(v);
                }
            }
            Some(b'e' | b'f') if [b"extruder_colour".as_slice(), b"filament_colour"].iter().any(|n| note.starts_with(n)) => {
                // (all of them are kept, in the order in which `ini_colours` looks for them: the first one counts)
                if colours.len() < 1 << 16 {
                    colours.extend(b"; ");
                    colours.extend(note);
                    colours.push(b'\n');
                }
            }
            Some(b'f') if note.starts_with(b"filament_diameter") => {
                let at = note.iter().position(|b| b.is_ascii_digit()).unwrap_or(note.len());
                if let Some((d, _)) = number(&note[at..]).filter(|(d, _)| (0.5..5.0).contains(d)) {
                    self.filament = d * d * std::f64::consts::PI / 4.0;
                }
            }
            _ => {}
        }
    }

    fn line(&mut self, line: &[u8], out: &mut Lines) -> Result<(), Error> {
        let mut s = line;
        // X Y Z E, I J K, R
        let mut v = [None::<f64>; 8];
        let (mut first, mut sets, mut other) = (true, false, false);
        while let Some(&b) = s.first() {
            s = &s[1..];
            match b {
                b';' | b'*' | b'%' => break,
                b'(' => {
                    s = memchr(b')', s).map_or(&[], |i| &s[i + 1..]);
                    continue;
                }
                b' ' | b'\t' => continue,
                _ => {}
            }
            let Some((n, after)) = number(s.trim_ascii_start()) else {
                // a word of a firmware's own language (`EXCLUDE_OBJECT_START NAME=...`)
                if first {
                    return Ok(());
                }
                continue;
            };
            s = after;
            let whole = n as u32;
            match b.to_ascii_uppercase() {
                b'N' if first => continue,
                b'G' if n.fract() != 0.0 => other = true,
                b'G' => match whole {
                    0..=3 => self.motion = whole,
                    17 => self.flat = true,
                    18 | 19 => self.flat = false,
                    20 => self.unit = 25.4,
                    21 => self.unit = 1.0,
                    90 | 91 => self.steps = whole == 91,
                    92 => sets = true,
                    // (the mill's ways to say how fast, which tool and which corner to count from: a move may stand on the same line)
                    40..=49 | 54..=59 | 61 | 64 | 93..=99 => {}
                    _ => other = true,
                },
                b'M' => match whole {
                    82 | 83 => self.feed_steps = Some(whole == 83),
                    // (Bambu Lab's word for a change of the filament: `M1020 S2`)
                    1020 => {
                        if let Some((t, _)) = memchr2(b'S', b's', s).and_then(|i| number(&s[i + 1..])) {
                            self.change(t, out);
                        }
                        return Ok(());
                    }
                    3..=9 => {}
                    _ => other = true,
                },
                b'T' if first => self.change(n, out),
                b'X' => v[0] = Some(n * self.unit),
                b'Y' => v[1] = Some(n * self.unit),
                b'Z' => v[2] = Some(n * self.unit),
                b'E' => v[3] = Some(n * self.unit),
                b'I' => v[4] = Some(n * self.unit),
                b'J' => v[5] = Some(n * self.unit),
                b'R' => v[7] = Some(n * self.unit),
                _ => {}
            }
            first = false;
        }
        if other || v[..4].iter().all(Option::is_none) && !(self.motion > 1 && v[4].or(v[5]).is_some()) {
            return Ok(());
        }
        if sets {
            self.fed = v[3].unwrap_or(self.fed);
            for k in 0..3 {
                self.at[k] = v[k].unwrap_or(self.at[k]);
            }
            self.end(out);
            return Ok(());
        }
        let to: [f64; 3] = std::array::from_fn(|k| match v[k] {
            Some(v) if self.steps => self.at[k] + v,
            Some(v) => v,
            None => self.at[k],
        });
        // (`G90` and `G91` are for the filament, too, until the file has said what that wants)
        let fed = match v[3] {
            Some(e) if self.feed_steps.unwrap_or(self.steps) => e,
            Some(e) => {
                let fed = e - self.fed;
                self.fed = e;
                fed
            }
            None => 0.0,
        };
        if to.iter().any(|v| v.abs() > 1e6) {
            return Ok(());
        }
        let far = (0..3).map(|k| (to[k] - self.at[k]).powi(2)).sum::<f64>().sqrt();
        let round = self.motion >= 2 && self.flat && (v[4].is_some() || v[5].is_some() || v[7].is_some());
        let draws = if out.cuts { self.motion > 0 } else { fed > 1e-9 };
        if !draws || far < 1e-5 && !round {
            // (filament that is pushed back in where the nozzle stands ends no line)
            if far >= 1e-5 {
                self.end(out);
                self.at = to;
            }
            return Ok(());
        }
        self.begin(to[2], out);
        self.taken += fed;
        if round {
            self.arc(to, [v[4], v[5], v[7]], out);
        } else {
            self.long += far;
            out.points.push(to.map(|v| v as f32));
        }
        self.at = to;
        if out.points.len() > 1 << 28 { Err(Error::TooBig) } else { Ok(()) }
    }

    fn change(&mut self, tool: f64, out: &mut Lines) {
        // (`T255`, `T1000`: a printer's own words, for no tool at all)
        if (0.0..64.0).contains(&tool) && tool as u32 != self.tool {
            self.end(out);
            self.tool = tool as u32;
        }
    }

    /// The line goes on, or a new one starts where the nozzle is.
    fn begin(&mut self, z: f64, out: &mut Lines) {
        let up = z - self.layer;
        if up.abs() > 1e-4 {
            // (more than that is a print of several bodies one after the other, less a vase that rises all the time)
            if (0.03..1.5).contains(&up) {
                self.thick = up as f32;
            }
            self.layer = z;
        }
        let height = self.height.unwrap_or(self.thick);
        if let Some(p) = out.paths.last_mut().filter(|p| p.to == usize::MAX) {
            // (the width as it was said is kept in the open path: 0 when nothing was)
            if p.part == self.part && p.height == height && p.width == self.width.unwrap_or(0.0) {
                return;
            }
            self.end(out);
        }
        let from = out.points.len();
        out.points.push(self.at.map(|v| v as f32));
        out.paths.push(Path { from, to: usize::MAX, width: self.width.unwrap_or(0.0), height, part: self.part, tool: self.tool });
    }

    /// Nothing is drawn from here on.
    fn end(&mut self, out: &mut Lines) {
        if let Some(p) = out.paths.last_mut().filter(|p| p.to == usize::MAX) {
            p.to = out.points.len();
            if p.width == 0.0 {
                // as wide as what was fed makes a line of this height, with its round sides
                let area = self.taken * self.filament / self.long.max(1e-6);
                let h = p.height as f64;
                let w = area / h + h * (1.0 - std::f64::consts::FRAC_PI_4);
                p.width = if out.cuts { 0.0 } else { (w as f32).clamp(0.1, 3.0) };
            }
        }
        (self.taken, self.long) = (0.0, 0.0);
    }

    /// `G2` and `G3` around a middle that is given from the start (I, J), or by its distance (R).
    fn arc(&mut self, to: [f64; 3], [i, j, r]: [Option<f64>; 3], out: &mut Lines) {
        let [x, y, z] = self.at;
        let right = self.motion == 2;
        let (mx, my) = match r {
            Some(r) if i.is_none() && j.is_none() => {
                let (dx, dy) = (to[0] - x, to[1] - y);
                let far = dx.hypot(dy).max(1e-9);
                let side = (r * r - far * far / 4.0).max(0.0).sqrt() / far * if right == (r > 0.0) { 1.0 } else { -1.0 };
                (x + dx / 2.0 + dy * side, y + dy / 2.0 - dx * side)
            }
            _ => (x + i.unwrap_or(0.0), y + j.unwrap_or(0.0)),
        };
        let radius = (x - mx).hypot(y - my);
        let (a, b) = ((y - my).atan2(x - mx), (to[1] - my).atan2(to[0] - mx));
        let full = std::f64::consts::TAU;
        let mut turn = if right { a - b } else { b - a }.rem_euclid(full);
        // (back to where it starts: once around)
        if turn < 1e-6 || full - turn < 1e-6 {
            turn = if (to[0] - x).hypot(to[1] - y) < 1e-4 { full } else { 0.0 };
        }
        // so many pieces that none is further than a hundredth of a millimetre from the arc
        let each = 2.0 * (1.0 - 0.01 / radius.max(0.02)).acos();
        let n = ((turn / each).ceil() as usize).clamp(1, 360);
        self.long += (radius * turn).hypot(to[2] - z);
        for k in 1..n {
            let t = k as f64 / n as f64;
            let at = a + if right { -turn } else { turn } * t;
            out.points.push([mx + radius * at.cos(), my + radius * at.sin(), z + (to[2] - z) * t].map(|v| v as f32));
        }
        out.points.push(to.map(|v| v as f32));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The bodies
// ---------------------------------------------------------------------------------------------------------------------

impl Lines {
    fn bodies(mut self, max: u64, near: &Near) -> Result<Found, Error> {
        let cancel = near.cancel;
        // where the slicer says what each line is, the printer's own ones are no part of the model
        if self.paths.iter().any(|p| !matches!(p.part, Part::None | Part::Custom)) {
            self.paths.retain(|p| !matches!(p.part, Part::None | Part::Custom));
        }
        let pieces = |paths: &[Path]| paths.iter().map(|p| p.to - p.from - 1).sum::<usize>();
        if pieces(&self.paths) > MANY && self.paths.iter().any(|p| matches!(p.part, Part::Outer)) {
            self.paths.retain(|p| !p.part.hidden());
        }
        if (pieces(&self.paths) * 8 + self.paths.len() * 4) as u64 > max / 36 {
            return Err(Error::TooBig);
        }
        if self.cuts {
            // (a cut has no thickness: enough to be seen)
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in &self.points {
                for k in 0..3 {
                    (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
                }
            }
            let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max);
            self.paths.iter_mut().for_each(|p| (p.width, p.height) = (size * 0.004, size * 0.004));
        }
        let first = self.paths.first().map(|p| p.tool);
        let several = self.paths.iter().any(|p| Some(p.tool) != first);
        let typed = self.paths.iter().any(|p| p.part != Part::None);
        // (the tools are few: asked for once each)
        let mut tools: Vec<(u32, u32)> = Vec::new();
        for p in &self.paths {
            if (several || !typed) && !tools.iter().any(|t| t.0 == p.tool) {
                let named = self.filaments.get(p.tool as usize).copied().filter(|c| *c != PLAIN);
                tools.push((p.tool, named.unwrap_or_else(|| if several { near.unnamed(p.tool + 1) } else { PLAIN })));
            }
        }
        let colour = |p: &Path| tools.iter().find(|t| t.0 == p.tool).map_or(p.part.colour(), |t| t.1);
        let runs: Vec<(Vec<Tri>, Vec<u32>)> = self
            .paths
            .par_chunks(256)
            .map(|run| {
                let (mut tris, mut colours) = (Vec::new(), Vec::new());
                if !cancel.load(Ordering::Relaxed) {
                    tris.reserve_exact(pieces(run) * 8 + run.len() * 4);
                    for p in run {
                        body(&self.points[p.from..p.to], p.width, p.height, &mut tris);
                        colours.resize(tris.len(), colour(p));
                    }
                }
                (tris, colours)
            })
            .collect();
        going(cancel)?;
        drop((self.points, self.paths));
        let all = runs.iter().map(|r| r.0.len()).sum();
        let (mut tris, mut colours) = (Vec::with_capacity(all), Vec::with_capacity(all));
        for (t, c) in runs {
            tris.extend(t);
            colours.extend(c);
        }
        if colours.iter().all(|c| *c == PLAIN) {
            colours = Vec::new();
        }
        Ok((tris, colours, all))
    }
}

/// One line as a body with four sides: an edge to the left and to the right, one above and one below. WHY not round: at the size of a
/// print nobody sees it, and it would be twice the triangles; and with an edge above, lines side by side still show as lines.
fn body(at: &[[f32; 3]], width: f32, height: f32, tris: &mut Vec<Tri>) {
    let (w, h) = (width * 0.5, height * 0.5);
    // to the left of each piece (one straight up keeps that of the piece before it)
    let mut left = [0.0, 1.0];
    let mut side = |a: &[f32; 3], b: &[f32; 3]| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let far = dx.hypot(dy);
        if far > 1e-6 {
            left = [-dy / far, dx / far];
        }
        left
    };
    let ring = |p: &[f32; 3], l: [f32; 2]| {
        let z = p[2] - h;
        [[p[0] + l[0] * w, p[1] + l[1] * w, z], [p[0], p[1], p[2]], [p[0] - l[0] * w, p[1] - l[1] * w, z], [p[0], p[1], z - h]]
    };
    let Some((mut here, mut start)) = at.get(1).map(|b| side(&at[0], b)).map(|l| (l, ring(&at[0], l))) else { return };
    // (each end is closed)
    tris.extend([[start[0], start[2], start[1]], [start[0], start[3], start[2]]]);
    for i in 1..at.len() {
        let next = at.get(i + 1).map_or(here, |b| side(&at[i], b));
        let sum = [here[0] + next[0], here[1] + next[1]];
        // 1 + the cosine of the turn; in a sharp one both pieces end for themselves, or the corner would be a long spike
        let close = 1.0 + here[0] * next[0] + here[1] * next[1];
        let (end, after) = if close > 0.6 {
            let r = ring(&at[i], [sum[0] / close, sum[1] / close]);
            (r, r)
        } else {
            (ring(&at[i], here), ring(&at[i], next))
        };
        for k in 0..4 {
            let n = (k + 1) % 4;
            tris.extend([[start[k], end[n], end[k]], [start[k], start[n], end[n]]]);
        }
        (here, start) = (next, after);
        if i + 1 == at.len() {
            tris.extend([[end[0], end[1], end[2]], [end[0], end[2], end[3]]]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Prusa's binary G-code
// ---------------------------------------------------------------------------------------------------------------------

struct Block<'a> {
    kind: u16,
    packing: u16,
    size: usize,
    /// How the text is written; of a picture its format.
    code: u16,
    data: &'a [u8],
}

/// The file's blocks, as far as they are whole.
fn blocks(data: &[u8]) -> impl Iterator<Item = Block<'_>> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize);
    let check = if u16_at(8) == Some(1) { 4 } else { 0 };
    let mut at = 10;
    std::iter::from_fn(move || {
        let (kind, packing, size) = (u16_at(at)?, u16_at(at + 2)?, u32_at(at + 4)?);
        let (len, head) = if packing == 0 { (size, 8) } else { (u32_at(at + 8)?, 12) };
        // (a picture also says its width and height)
        let more = if kind == PICTURE { 6 } else { 2 };
        let code = u16_at(at + head)?;
        let from = at + head + more;
        let data = data.get(from..from.checked_add(len)?)?;
        at = from + len + check;
        Some(Block { kind, packing, size, code, data })
    })
}

/// The text of a binary file.
pub fn text(data: &[u8]) -> Option<Vec<u8>> {
    unpacked(data, &Near::new(None, &AtomicBool::new(false), crate::source::MOST)).ok()
}

const TEXT: u16 = 1;
const SETTINGS: u16 = 2;
const PICTURE: u16 = 5;

/// The text of a binary file, its filaments' colours first.
fn unpacked(data: &[u8], near: &Near) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    for b in blocks(data) {
        if !matches!(b.kind, TEXT | SETTINGS) {
            continue;
        }
        near.take(b.size)?;
        let raw = match b.packing {
            0 => b.data.to_vec(),
            1 => {
                let mut raw = Vec::new();
                flate2::read::ZlibDecoder::new(b.data).take(b.size as u64).read_to_end(&mut raw).map_err(broken)?;
                raw
            }
            2 => heatshrink(b.data, 11, b.size),
            3 => heatshrink(b.data, 12, b.size),
            _ => return Err(Error::Unsupported),
        };
        if b.kind == SETTINGS {
            for l in raw.split(|b| *b == b'\n').filter(|l| memmem::find(l, b"_colour").is_some()) {
                out.extend(b"; ");
                out.extend(l);
                out.push(b'\n');
            }
        } else if b.code == 0 {
            out.extend(raw);
        } else {
            meatpack(&raw, &mut out);
        }
    }
    Ok(out)
}

/// Heatshrink, a small LZSS for small machines: bits, the highest first. `1` and a byte, or `0`, how far back (`window` bits) and how
/// many bytes from there (4 bits).
fn heatshrink(data: &[u8], window: u32, size: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(size.min(data.len().saturating_mul(16)));
    let (mut held, mut have) = (0u64, 0u32);
    let mut from = data.iter();
    while out.len() < size {
        while have <= 48 {
            let Some(b) = from.next() else { break };
            held = held << 8 | *b as u64;
            have += 8;
        }
        let mut bits = |n: u32| {
            have = have.checked_sub(n)?;
            Some((held >> have) as usize & ((1 << n) - 1))
        };
        let Some(tag) = bits(1) else { break };
        if tag == 1 {
            let Some(b) = bits(8) else { break };
            out.push(b as u8);
        } else {
            let (Some(back), Some(count)) = (bits(window), bits(4)) else { break };
            for _ in 0..=count {
                // (before the start there are zeros)
                out.push(out.len().checked_sub(back + 1).map_or(0, |i| out[i]));
            }
        }
    }
    out.truncate(size);
    out
}

/// MeatPack: the fifteen characters G-code is mostly made of take half a byte each, the lower half first; `15` says that the
/// character comes as a whole byte after this one. Two bytes 255 begin a command.
fn meatpack(data: &[u8], out: &mut Vec<u8>) {
    let (mut packs, mut no_spaces) = (false, false);
    let (mut full, mut command) = (0, false);
    // (whole characters still to come, and the one that goes after the first of them)
    let (mut wait, mut then) = (0, 0u8);
    out.reserve(data.len() * 2);
    let mut one = |b: u8, packs: bool, no_spaces: bool| {
        if !packs {
            return out.push(b);
        }
        if wait > 0 {
            out.push(b);
            if then > 0 {
                out.push(then);
                then = 0;
            }
            wait -= 1;
            return;
        }
        let letter = |n: u8| match n {
            0..=9 => b'0' + n,
            10 => b'.',
            11 if no_spaces => b'E',
            11 => b' ',
            12 => b'\n',
            13 => b'G',
            14 => b'X',
            _ => 0,
        };
        match (letter(b & 15), letter(b >> 4)) {
            (0, 0) => wait = 2,
            (0, second) => (wait, then) = (1, second),
            (b'\n', _) => out.push(b'\n'),
            (first, 0) => {
                out.push(first);
                wait = 1;
            }
            (first, second) => out.extend([first, second]),
        }
    };
    for &b in data {
        if b == 255 {
            if full > 0 {
                (command, full) = (true, 0);
            } else {
                full = 1;
            }
        } else if command {
            command = false;
            match b {
                251 => packs = true,
                250 | 249 => packs = false,
                247 => no_spaces = true,
                246 => no_spaces = false,
                _ => {}
            }
        } else {
            if full > 0 {
                one(255, packs, no_spaces);
                full = 0;
            }
            one(b, packs, no_spaces);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The picture the slicer puts into it
// ---------------------------------------------------------------------------------------------------------------------

/// The largest picture at the start of the file, which is all that is read of it.
pub fn saved_picture(file: impl Read) -> Option<image::DynamicImage> {
    let mut data = Vec::new();
    file.take(2 << 20).read_to_end(&mut data).ok()?;
    let shown = |data: &[u8]| {
        let mut reader = image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format().ok()?;
        let mut limits = image::Limits::default();
        (limits.max_image_width, limits.max_image_height, limits.max_alloc) = (Some(4096), Some(4096), Some(128 << 20));
        reader.limits(limits);
        reader.decode().ok()
    };
    if data.starts_with(BINARY) {
        return blocks(&data).take_while(|b| b.kind != TEXT).filter(|b| b.kind == PICTURE).filter_map(|b| shown(b.data)).max_by_key(|p| p.width());
    }
    // `; thumbnail begin 300x300 12345`, lines of base64, `; thumbnail end` (also `thumbnail_JPG`)
    let mut found: Vec<Vec<u8>> = Vec::new();
    let mut open: Option<Vec<u8>> = None;
    for l in data.split(|b| *b == b'\n') {
        let Some(l) = l.trim_ascii().strip_prefix(b";").map(<[u8]>::trim_ascii) else { continue };
        if l.starts_with(b"thumbnail") {
            let has = |w: &[u8]| memmem::find(l, w).is_some();
            if has(b" begin") {
                open = Some(Vec::new());
            } else if has(b" end") {
                found.extend(open.take());
            }
        } else if let Some(o) = &mut open {
            o.extend(l);
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.len()));
    found.iter().find_map(|f| shown(&base64(f)))
}

fn base64(text: &[u8]) -> Vec<u8> {
    let (mut held, mut have) = (0u32, 0);
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    for b in text {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        held = held << 6 | v as u32;
        have += 6;
        if have >= 8 {
            have -= 8;
            out.push((held >> have) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(text: &[u8]) -> Result<Found, Error> {
        super::read(text, &Near::new(None, &AtomicBool::new(false), 1 << 30), 1 << 30)
    }

    fn lines(text: &str) -> Lines {
        let l = Lines::read(text.as_bytes(), false, &AtomicBool::new(false)).unwrap();
        assert!(l.paths.iter().all(|p| p.to > p.from + 1 && p.to <= l.points.len()));
        l
    }

    fn ends(l: &Lines) -> Vec<(Vec<[f32; 3]>, Part, u32)> {
        l.paths.iter().map(|p| (l.points[p.from..p.to].to_vec(), p.part, p.tool)).collect()
    }

    fn size(tris: &[Tri]) -> [f32; 3] {
        let all = |k: usize| tris.iter().flatten().map(move |p| p[k]);
        std::array::from_fn(|k| all(k).fold(f32::MIN, f32::max) - all(k).fold(f32::MAX, f32::min))
    }

    #[test]
    fn a_line_is_where_filament_is_fed() {
        // the filament counted on from the start, taken back before a move, and set to nothing on the way
        let whole = lines(";TYPE:Perimeter\nG1 Z.2 F900\nG1 X10 Y10\nG1 X20 Y10 E1 ; a side\nG1X20Y20E2\nG1 E1\nG1 X0 Y0\nG1 E2\nG92 E0\nT1\nG1 X5 Y0 E.5*71\n");
        let want = vec![(vec![[10.0, 10.0, 0.2], [20.0, 10.0, 0.2], [20.0, 20.0, 0.2]], Part::Inner, 0), (vec![[0.0, 0.0, 0.2], [5.0, 0.0, 0.2]], Part::Inner, 1)];
        assert_eq!(ends(&whole), want);
        // the same in steps, in Bambu's words, with lines numbered
        let steps = lines("; FEATURE: Inner wall\nM83\nG90\nN1 G1 Z.2 F900\nN2 G0 X10 Y10\nG91\nG1 X10 E1\nG1 Y10 E1\nG1 E-1\nG90\nG1 X0 Y0\nG1 E1\nM1020 S1\nG1 X5 Y0 E.5\nM204 X5 E5\nM106 S255\nT1000\n");
        assert_eq!(ends(&steps), want);
        // inches
        assert_eq!(ends(&lines("G20\nM83\nG1 X1 E1\n"))[0].0[1], [25.4, 0.0, 0.0]);
        // words that begin like an axis or a tool
        assert!(lines("M83\nEXCLUDE_OBJECT_DEFINE NAME=X1 CENTER=1,2\nTIMELAPSE_TAKE_FRAME\nM201 X1000 Y1000 E5000\nG10 X5 E5\nG92.1 X5\n").paths.is_empty());
    }

    #[test]
    fn a_line_is_as_wide_and_high_as_the_slicer_says_or_the_filament_makes_it() {
        let l = lines("M83\n;TYPE:Skirt\n;HEIGHT:0.3\n;WIDTH:0.7\nG1 Z.3\nG1 X10 E1\n;WIDTH:0.5\nG1 X20 E1\n");
        assert_eq!(l.paths.iter().map(|p| (p.width, p.height)).collect::<Vec<_>>(), [(0.7, 0.3), (0.5, 0.3)]);
        // 10 mm of a line 0.4 wide and 0.2 high; the second layer is 0.25 high
        let e = |h: f64| 10.0 * (0.4 - h * (1.0 - std::f64::consts::FRAC_PI_4)) * h / FILAMENT;
        let l = lines(&format!("M83\nG1 Z.2\nG1 X10 E{:.5}\nG1 Z1\nG1 X0 Z.45\nG1 X10 E{:.5}\n", e(0.2), e(0.25)));
        assert!(l.paths.iter().zip([0.2, 0.25]).all(|(p, h)| (p.width - 0.4).abs() < 1e-3 && (p.height - h).abs() < 1e-4), "{:?}", l.paths[1].width);
        let (tris, _, n) = open(b"M83\nG1 Z.2\n;WIDTH:0.4\nG1 X10 E1\n").unwrap();
        assert!(n == 12 && tris.len() == 12, "{n}");
        assert!(size(&tris).iter().zip([10.0, 0.4, 0.2]).all(|(a, b)| (a - b).abs() < 1e-5), "{:?}", size(&tris));
    }

    #[test]
    fn a_body_is_closed_and_its_sides_look_outward() {
        let mut tris = Vec::new();
        // around a corner, back on itself, and up
        body(&[[0.0, 0.0, 1.0], [5.0, 0.0, 1.0], [5.0, 5.0, 1.0], [5.0, 1.0, 1.0], [5.0, 1.0, 3.0]], 0.4, 0.2, &mut tris);
        assert_eq!(tris.len(), 4 * 8 + 4);
        let straight = &mut Vec::new();
        body(&[[0.0, 0.0, 1.0], [5.0, 0.0, 1.0], [8.0, 1.0, 1.0]], 0.4, 0.2, straight);
        // the volume by its sides is right only when all of them look outward and none is missing
        let volume: f32 = straight.iter().map(|[a, b, c]| (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0).sum();
        let want = 0.04 * (5.0 + 10f32.sqrt());
        assert!((volume - want).abs() < want * 0.02, "{volume} {want}");
    }

    #[test]
    fn arcs() {
        let far = |l: &Lines, m: [f32; 2]| l.points.iter().map(|p| (p[0] - m[0]).hypot(p[1] - m[1])).fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)));
        // a quarter to the left, by its middle and by its radius, the same to the right, and once around
        for (t, m, low) in [
            ("G1 X10 Y0\nG3 X0 Y10 I-10 J0 E1", [0.0, 0.0], [0.0, 0.0]),
            ("G1 X10 Y0\nG3 X0 Y10 R10 E1", [0.0, 0.0], [0.0, 0.0]),
            ("G1 X0 Y10\nG2 X10 Y0 J-10 E1", [0.0, 0.0], [0.0, 0.0]),
            ("G1 X0 Y10\nG2 X10 Y0 R10 E1", [0.0, 0.0], [0.0, 0.0]),
            ("G1 X10 Y0\nG3 X0 Y10 R-10 E1", [10.0, 10.0], [0.0, 0.0]),
            ("G1 X10 Y0\nG2 I-10 E1", [0.0, 0.0], [-10.0, -10.0]),
        ] {
            let l = lines(&format!("M83\n{t}\n"));
            let (a, b) = far(&l, m);
            assert!((a - 10.0).abs() < 1e-3 && (b - 10.0).abs() < 1e-3 && l.points.len() > 15, "{t}: {a} {b} {}", l.points.len());
            let min: [f32; 2] = std::array::from_fn(|k| l.points.iter().map(|p| p[k]).fold(f32::MAX, f32::min));
            assert!((min[0] - low[0]).abs() < 0.1 && (min[1] - low[1]).abs() < 0.1, "{t}: {min:?}");
        }
    }

    #[test]
    fn the_colours_are_the_filaments_or_the_parts() {
        let of = |t: &str| {
            let mut c = open(t.as_bytes()).unwrap().1;
            c.dedup();
            c
        };
        let print = "M83\nG1 X50 E9 ; cleans the nozzle\n;TYPE:Custom\nG1 X60 E1\n;TYPE:External perimeter\nG1 Y10 E1\n;TYPE:Internal infill\nG1 X0 E1\n";
        let colours = "; extruder_colour = #FF0000;\"\"\n; filament_colour = #111111;#0000FF\n";
        assert_eq!(of(print), [Part::Outer.colour(), Part::Infill.colour()]);
        assert_eq!(of(&format!("{print}{colours}")), [Part::Outer.colour(), Part::Infill.colour()]);
        assert_eq!(of(&format!("{print}T1\nG1 X5 E1\n{colours}")), [0xff0000, 0x0000ff]);
        // no parts: the one filament's, or none
        assert_eq!(of(&format!("M83\nG1 X5 E1\n{colours}")), [0xff0000]);
        assert!(of("M83\nG1 X5 E1\n").is_empty());
        for (n, p) in [("WALL-OUTER", Part::Outer), ("WALL-INNER", Part::Inner), ("SUPPORT-INTERFACE", Part::Interface), ("Overhang perimeter", Part::Overhang), ("Internal solid infill", Part::Solid), ("Sparse infill", Part::Infill), ("Top surface", Part::Top), ("Prime tower", Part::Tower), ("Skirt/Brim", Part::Skirt)] {
            assert_eq!(Part::of(n.as_bytes()), p, "{n}");
        }
    }

    #[test]
    fn a_mills_file_shows_its_cuts() {
        let text = b"%\n(a pocket)\nG90 G17 G21\nT1 M6\nG0 X0 Y0 Z5\nG1 Z-1 F100\nX10\nY10\nG0 Z5\nX100 Y100\nM30\n%\n";
        assert!(is_gcode_head(text));
        let (tris, colours, _) = open(text).unwrap();
        assert!(tris.len() == 3 * 8 + 4 && colours.is_empty());
        assert!(size(&tris).iter().zip([10.0, 10.0, 6.0]).all(|(a, b)| (a - b).abs() < 0.3), "{:?}", size(&tris));
    }

    #[test]
    fn what_is_g_code() {
        for t in ["; generated by a slicer\n\nM104 S200\nG28\n", "%\nO1000\nN10 G0 X1\nN20 G1 X2\n", "START_PRINT BED=60\nG1 X1\n", ";1\n;2\n;3\n;4\n;5\n", "g1 x5 y5\n"] {
            assert!(is_gcode_head(t.as_bytes()), "{t}");
        }
        for t in ["", "CDF\x01\0\0\0\0", "netcdf data {\n dimensions:\n  x = 5;\n}\n", "gap> G := Group((1,2));\nfor i in G do\n", "Grammar\nXylophone\n"] {
            assert!(!is_gcode_head(t.as_bytes()), "{t}");
        }
    }

    #[test]
    fn broken_and_endless_files_end() {
        let good = b"M83\nG1 Z.2\nG1 X10 E1\nG3 X0 Y10 I-10 J0 E1\nT1\nG1 X5 E1\n";
        for i in 0..good.len() {
            for b in [0, b'9', b'-', b'E', b'.', 255] {
                let mut t = good.to_vec();
                t[i] = b;
                let _ = open(&t);
                let _ = open(&t[..i]);
            }
        }
        for t in ["G1 X1e999 E1", "G2 X1 Y1 R0 E1\nG2 I0 J0 E1\nG2 E5", "G1 X99999999999999999999999 E1", "G2 X5 Y5 I99999 J99999 E1", "M1020 S"] {
            let _ = open(format!("M83\n{t}\n").as_bytes());
        }
        assert!(matches!(super::read(good, &Near::new(None, &AtomicBool::new(false), 100), 100), Err(Error::TooBig)));
    }

    /// (packs as Prusa's own tool does, without the compression)
    fn packed(text: &[u8]) -> Vec<u8> {
        let mut out = vec![255, 255, 251];
        let code = |b: u8| b"0123456789. \nGX".iter().position(|c| *c == b).unwrap_or(15) as u8;
        let mut at = text.iter().copied().peekable();
        while let Some(a) = at.next() {
            // (nothing shares a byte with the end of a line)
            let b = if a == b'\n' { b'\n' } else { at.next().unwrap_or(b'\n') };
            out.push(code(a) | code(b) << 4);
            out.extend([a, b].iter().filter(|c| code(**c) == 15));
        }
        out
    }

    #[test]
    fn a_binary_file_is_the_same_text() {
        let text = b"M83\nG1 Z.2 F7800\nG1 X10.25 Y3 E1.5\nG1 X11 Y4 E.25\n";
        let mut back = Vec::new();
        meatpack(&packed(text), &mut back);
        assert_eq!(String::from_utf8_lossy(&back), String::from_utf8_lossy(text));
        // `abab...`: two bytes as they are, then twelve from two back
        let bits = [(1, 1), (b'a' as u32, 8), (1, 1), (b'b' as u32, 8), (0, 1), (1, 11), (11, 4)];
        let all: String = bits.iter().map(|(v, n)| format!("{v:0n$b}", n = *n)).collect();
        let bytes: Vec<u8> = all.as_bytes().chunks(8).map(|c| u8::from_str_radix(&format!("{:0<8}", std::str::from_utf8(c).unwrap()), 2).unwrap()).collect();
        assert_eq!(heatshrink(&bytes, 11, 14), b"ababababababab");

        let mut file = b"GCDE\x01\0\0\0\x01\0".to_vec();
        for (kind, code, data) in [(SETTINGS, 0u16, b"filament_colour=#00FF00\n".to_vec()), (TEXT, 1, packed(text))] {
            file.extend([kind.to_le_bytes(), [0, 0]].concat());
            file.extend((data.len() as u32).to_le_bytes());
            file.extend(code.to_le_bytes());
            file.extend(data);
            file.extend([0; 4]);
        }
        assert!(is_gcode_head(&file));
        let (tris, colours, _) = open(&file).unwrap();
        assert_eq!(tris, open(text).unwrap().0);
        assert!(!colours.is_empty() && colours.iter().all(|c| *c == 0x00ff00));
        for i in 0..file.len() {
            let mut f = file.clone();
            f[i] ^= 0x55;
            let _ = open(&f);
            let _ = open(&f[..i]);
        }
    }

    #[test]
    fn the_picture_of_the_print() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(30, 20, image::Rgba([1, 2, 3, 255])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        const SET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let text: Vec<u8> = png.get_ref().chunks(3).flat_map(|c| {
            let v = c.iter().fold(0u32, |a, b| a << 8 | *b as u32) << (8 * (3 - c.len()));
            (0..=c.len()).map(move |k| SET[(v >> (18 - 6 * k)) as usize & 63])
        }).collect();
        let mut file = b"; thumbnail begin 1x1 4\n; AAAA\n; thumbnail end\n;\n; thumbnail begin 30x20 99\n".to_vec();
        text.chunks(78).for_each(|l| file.extend([b"; ", l, b"\r\n"].concat()));
        file.extend(b"; thumbnail end\nG28\n");
        let p = saved_picture(&file[..]).unwrap();
        assert_eq!((p.width(), p.height(), p.into_rgba8().get_pixel(3, 3).0), (30, 20, [1, 2, 3, 255]));
        assert!(saved_picture(&b"G28\n"[..]).is_none());
    }
}
