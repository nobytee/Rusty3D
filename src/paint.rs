//! The colours of a model. The drawing knows one colour a triangle and nothing else, so a triangle whose colour changes across it (a
//! picture on it, a colour of its own at each corner) is cut into smaller ones here.

use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use rayon::prelude::*;

use crate::parse::{finite, joined, triangulate};
use crate::space::V;
use crate::{Error, PLAIN, Tri};

/// How many more triangles pictures and colour gradients may add to a model.
pub const FINE: usize = 1_500_000;

/// What a file has: its triangles, a colour for each (or none at all), and how many triangles there are in the file itself.
pub type Found = (Vec<Tri>, Vec<u32>, usize);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tile {
    Wrap,
    Mirror,
    Clamp,
}

#[derive(Clone)]
pub struct Picture {
    pub image: Arc<image::RgbaImage>,
    pub tile: [Tile; 2],
    /// Its see-through places count as holes. Off where a format does not mean them: many pictures have an empty alpha by accident.
    pub holes: bool,
}

impl Picture {
    /// The colour at a place on it, (0, 0) at the lower left; `None` where the picture is see-through.
    fn at(&self, uv: [f32; 2]) -> Option<u32> {
        let [u, v] = std::array::from_fn(|k| match self.tile[k] {
            Tile::Wrap => uv[k] - uv[k].floor(),
            Tile::Mirror => 1.0 - (uv[k].rem_euclid(2.0) - 1.0).abs(),
            Tile::Clamp => uv[k].clamp(0.0, 1.0),
        });
        let (w, h) = self.image.dimensions();
        let [r, g, b, a] = self.image.get_pixel(((u * w as f32) as u32).min(w - 1), (((1.0 - v) * h as f32) as u32).min(h - 1)).0;
        (a >= 128 || !self.holes).then_some(rgb([r, g, b]))
    }

    /// Into how many steps a triangle's sides are cut so that a piece is about three of the picture's pixels wide.
    fn steps(&self, uv: &[[f32; 2]; 3]) -> f32 {
        let (w, h) = self.image.dimensions();
        let long = (0..3).map(|i| {
            let (a, b) = (uv[i], uv[(i + 1) % 3]);
            ((a[0] - b[0]) * w as f32).hypot((a[1] - b[1]) * h as f32)
        });
        (long.fold(0.0, f32::max) / 3.0).clamp(1.0, 512.0)
    }
}

/// A picture as small as the drawing needs it. One that cannot be read leaves its triangles without it. (`name`: a TGA file does not
/// say what it is.)
pub fn decode(data: &[u8], name: &str) -> Option<Arc<image::RgbaImage>> {
    const SIDE: u32 = 1024;
    let mut limits = image::Limits::default();
    (limits.max_image_width, limits.max_image_height, limits.max_alloc) = (Some(16_384), Some(16_384), Some(1 << 30));
    let mut reader = image::ImageReader::new(Cursor::new(data)).with_guessed_format().ok()?;
    if reader.format().is_none() {
        reader.set_format(image::ImageFormat::from_path(name).ok()?);
    }
    reader.limits(limits);
    let img = reader.decode().ok()?;
    let img = if img.width().max(img.height()) > SIDE { img.thumbnail(SIDE, SIDE) } else { img };
    (img.width() > 0 && img.height() > 0).then(|| Arc::new(img.to_rgba8()))
}

pub fn rgb([r, g, b]: [u8; 3]) -> u32 {
    (r as u32) << 16 | (g as u32) << 8 | b as u32
}

/// A colour from parts between 0 and 1.
pub fn rgb_of(c: [f32; 3]) -> u32 {
    rgb(c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8))
}

/// One colour seen through another, as a picture on a coloured ground is.
fn times(a: u32, b: u32) -> u32 {
    let part = |k: u32| ((a >> k & 0xff) * (b >> k & 0xff) + 127) / 255 << k;
    match (a, b) {
        (PLAIN, c) | (c, PLAIN) => c,
        _ => part(16) | part(8) | part(0),
    }
}

/// A colour between two, or three, by how much there is of each.
pub fn mixed(parts: impl Iterator<Item = (u32, f32)>) -> u32 {
    let (mut sum, mut all) = ([0.0f32; 3], 0.0);
    for (c, w) in parts.filter(|(c, _)| *c != PLAIN) {
        (0..3).for_each(|k| sum[k] += (c >> (16 - 8 * k) & 0xff) as f32 * w);
        all += w;
    }
    if all > 0.0 { sum.iter().fold(0, |c, v| c << 8 | (v / all + 0.5) as u32 & 0xff) } else { PLAIN }
}

/// Cuts a triangle into `n` x `n` alike; `f` gets each and how much of the three corners its middle has.
fn cut(t: &Tri, n: usize, mut f: impl FnMut(Tri, [f32; 3])) {
    let share = |i: usize, j: usize| [(n - i - j) as f32 / n as f32, i as f32 / n as f32, j as f32 / n as f32];
    let mut one = |c: [(usize, usize); 3]| {
        let s = c.map(|(i, j)| share(i, j));
        let tri = s.map(|s| std::array::from_fn(|k| t[0][k] * s[0] + t[1][k] * s[1] + t[2][k] * s[2]));
        f(tri, std::array::from_fn(|k| (s[0][k] + s[1][k] + s[2][k]) / 3.0));
    };
    for i in 0..n {
        for j in 0..n - i {
            one([(i, j), (i + 1, j), (i, j + 1)]);
            if i + j + 1 < n {
                one([(i + 1, j), (i + 1, j + 1), (i, j + 1)]);
            }
        }
    }
}

/// Into how many steps the sides of a triangle with these colours at its corners are to be cut: one for each 16 of 255 the colour
/// changes from corner to corner.
fn steps(l: [u32; 3]) -> usize {
    let far = |a: u32, b: u32| (0..3).map(|k| (a >> (8 * k) & 0xff).abs_diff(b >> (8 * k) & 0xff)).max().unwrap_or(0);
    (far(l[0], l[1]).max(far(l[1], l[2])).max(far(l[2], l[0])) as usize).div_ceil(16).max(1)
}

/// The one colour of a triangle that is not cut.
fn whole(l: [u32; 3]) -> u32 {
    if l[0] == l[1] && l[1] == l[2] { l[0] } else { mixed(l.iter().map(|c| (*c, 1.0))) }
}

/// A triangle with a colour at each corner, in as many pieces as the change of colour needs.
pub fn graded(tri: &Tri, l: [u32; 3], fine_left: &mut usize, mut push: impl FnMut(Tri, u32)) {
    let n = steps(l);
    if n == 1 || n * n > *fine_left {
        push(*tri, whole(l));
        return;
    }
    *fine_left -= n * n;
    cut(tri, n, |t, s| push(t, mixed(l.iter().copied().zip(s))));
}

/// What one thread has made of its run of a file: the triangles in their order, and those of them whose colour changes across them.
///
/// WHY these are not cut at once: how many more triangles there may be ([`FINE`]) goes by the order in the file, and a model must look
/// the same however many threads read it. So what is cut is said for all runs in one go, by [`settle`]; the work itself is shared.
#[derive(Default)]
pub struct Run {
    pub tris: Vec<Tri>,
    pub colours: Vec<u32>,
    pub pictured: Vec<Pictured>,
    /// How many triangles they were in the file.
    pub count: usize,
    /// Which of `tris`, the colours at its corners, and into how many steps it is cut.
    graded: Vec<(u32, [u32; 3], u32)>,
}

impl Run {
    pub fn len(&self) -> usize {
        self.tris.len() + self.pictured.len()
    }

    pub fn reserve(&mut self, n: usize) {
        self.tris.reserve(n);
        self.colours.reserve(n);
    }

    pub fn push(&mut self, t: Tri, colour: u32) {
        self.tris.push(t);
        self.colours.push(colour);
    }

    /// One with a colour at each corner.
    pub fn graded(&mut self, t: Tri, l: [u32; 3]) {
        let n = steps(l);
        if n > 1 {
            self.graded.push((self.tris.len() as u32, l, n as u32));
        }
        self.push(t, whole(l));
    }

    /// A face with any number of corners.
    pub fn face(&mut self, at: &[V], skin: Skin) {
        faced(at, &skin, |tri, look| {
            self.count += 1;
            match look {
                Ok(l) => self.graded(tri, l),
                Err(p) => self.pictured.push(p),
            }
        });
    }

    /// With the triangles in pieces that are to be.
    fn cut(self) -> (Vec<Tri>, Vec<u32>) {
        let more: usize = self.graded.iter().map(|g| (g.2 * g.2) as usize - 1).sum();
        if more == 0 {
            return (self.tris, self.colours);
        }
        let (mut tris, mut colours) = (Vec::with_capacity(self.tris.len() + more), Vec::with_capacity(self.tris.len() + more));
        let mut from = 0;
        for (i, l, n) in self.graded.iter().filter(|g| g.2 > 1) {
            let i = *i as usize;
            tris.extend_from_slice(&self.tris[from..i]);
            colours.extend_from_slice(&self.colours[from..i]);
            cut(&self.tris[i], *n as usize, |t, s| {
                tris.push(t);
                colours.push(mixed(l.iter().copied().zip(s)));
            });
            from = i + 1;
        }
        tris.extend_from_slice(&self.tris[from..]);
        colours.extend_from_slice(&self.colours[from..]);
        (tris, colours)
    }
}

/// Puts what the threads made behind what is there. Gives how many triangles these were in the file.
pub fn settle(mut runs: Vec<Run>, fine_left: &mut usize, max: usize, cancel: &AtomicBool, tris: &mut Vec<Tri>, colours: &mut Vec<u32>, pictured: &mut Vec<Pictured>) -> Result<usize, Error> {
    let mut all = tris.len() + pictured.len();
    let mut count = 0;
    for r in &mut runs {
        (all, count) = (all + r.len(), count + r.count);
        for (.., n) in &mut r.graded {
            let pieces = (*n * *n) as usize;
            if pieces > *fine_left {
                *n = 1;
            } else {
                *fine_left -= pieces;
                all += pieces - 1;
            }
        }
        pictured.append(&mut r.pictured);
    }
    if all > max {
        return Err(Error::TooBig);
    }
    let (t, c): (Vec<_>, Vec<_>) = runs.into_par_iter().map(|r| if cancel.load(Ordering::Relaxed) { Default::default() } else { r.cut() }).unzip();
    crate::going(cancel)?;
    let (t, c) = rayon::join(|| joined(t, cancel), || joined(c, cancel));
    crate::going(cancel)?;
    if tris.is_empty() {
        (*tris, *colours) = (t, c);
    } else {
        tris.extend_from_slice(&t);
        colours.extend_from_slice(&c);
    }
    Ok(count)
}

/// How much the threads that read one model may still make together. (A file can say much with few bytes: the triangles have to stop
/// before all of it is made, not after.)
pub struct Room<'a> {
    left: AtomicI64,
    cancel: &'a AtomicBool,
}

impl<'a> Room<'a> {
    pub fn new(left: usize, cancel: &'a AtomicBool) -> Self {
        Room { left: AtomicI64::new(left.try_into().unwrap_or(i64::MAX)), cancel }
    }

    /// `n` more triangles are made; an error when the reader has to stop.
    pub fn take(&self, n: usize) -> Result<(), Error> {
        crate::going(self.cancel)?;
        let n = n as i64;
        if self.left.fetch_sub(n, Ordering::Relaxed) < n { Err(Error::TooBig) } else { Ok(()) }
    }
}

/// A triangle with a picture on it. They wait until all are known: how finely they are cut depends on how many there are.
pub struct Pictured {
    pub tri: Tri,
    pub uv: [[f32; 2]; 3],
    pub picture: Picture,
    /// The colour where the picture is see-through; `None`: a hole.
    pub under: Option<u32>,
    /// The picture is seen through this colour ([`PLAIN`]: as it is).
    pub tint: u32,
}

/// (`cancel`: once set, the rest is left out)
pub fn lay(pictured: Vec<Pictured>, fine_left: &mut usize, cancel: &AtomicBool, tris: &mut Vec<Tri>, colours: &mut Vec<u32>) {
    let all: f64 = pictured.iter().map(|p| (p.picture.steps(&p.uv) as f64).powi(2)).sum();
    let less = (*fine_left as f64 / all.max(1.0)).sqrt().min(1.0) as f32;
    let laid: Vec<(Vec<Tri>, Vec<u32>, usize)> = pictured
        .par_chunks(256)
        .map(|run| {
            let (mut tris, mut colours, mut used) = (Vec::new(), Vec::new(), 0);
            for p in run.iter().take_while(|_| !cancel.load(Ordering::Relaxed)) {
                let n = ((p.picture.steps(&p.uv) * less) as usize).max(1);
                used += n * n;
                cut(&p.tri, n, |t, s| {
                    let c = p.picture.at(std::array::from_fn(|k| (0..3).map(|c| p.uv[c][k] * s[c]).sum()));
                    if let Some(c) = c.map(|c| times(c, p.tint)).or(p.under) {
                        tris.push(t);
                        colours.push(c);
                    }
                });
            }
            (tris, colours, used)
        })
        .collect();
    for (t, c, used) in laid {
        tris.extend_from_slice(&t);
        colours.extend_from_slice(&c);
        *fine_left = fine_left.saturating_sub(used);
    }
}

/// What a face looks like. The lists have one entry for each of its corners.
#[derive(Clone, Copy)]
pub struct Skin<'a> {
    pub colour: u32,
    pub corners: Option<&'a [u32]>,
    pub picture: Option<(&'a Picture, &'a [[f32; 2]])>,
}

impl Skin<'_> {
    pub fn plain(colour: u32) -> Self {
        Skin { colour, corners: None, picture: None }
    }
}

/// The triangles of a face, each with the colours at its corners or with its picture.
fn faced(at: &[V], skin: &Skin, mut f: impl FnMut(Tri, Result<[u32; 3], Pictured>)) {
    if at.len() < 3 {
        return;
    }
    triangulate(at, |i| {
        let tri = i.map(|i| at[i]);
        if !finite(&tri) {
            return;
        }
        let look = match skin.picture {
            Some((picture, uv)) => {
                let under = (!picture.holes).then_some(skin.colour);
                Err(Pictured { tri, uv: i.map(|i| uv[i]), picture: picture.clone(), under, tint: skin.colour })
            }
            None => Ok(skin.corners.map_or([skin.colour; 3], |c| i.map(|i| times(c[i], skin.colour)))),
        };
        f(tri, look);
    });
}

/// Where the readers put their faces.
pub struct Canvas<'a> {
    tris: Vec<Tri>,
    /// One for each triangle; or shorter, and all from there on are [`PLAIN`]: see [`Canvas::colour_all`].
    colours: Vec<u32>,
    count: usize,
    fine_left: usize,
    max: usize,
    cancel: &'a AtomicBool,
    pictured: Vec<Pictured>,
}

impl<'a> Canvas<'a> {
    /// `max`: the most the triangles may take as a binary STL file.
    pub fn new(max: u64, cancel: &'a AtomicBool) -> Self {
        Canvas { tris: Vec::new(), colours: Vec::new(), count: 0, fine_left: FINE, max: (max / 36) as usize, cancel, pictured: Vec::new() }
    }

    /// A face with any number of corners. An error when the reader has to stop: the model is too big, or not wanted any more.
    pub fn face(&mut self, at: &[V], skin: Skin) -> Result<(), Error> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if self.tris.len() + self.pictured.len() > self.max {
            return Err(Error::TooBig);
        }
        self.colour_all();
        faced(at, &skin, |tri, look| {
            self.count += 1;
            match look {
                Ok(l) => graded(&tri, l, &mut self.fine_left, |t, c| {
                    self.tris.push(t);
                    self.colours.push(c);
                }),
                Err(p) => self.pictured.push(p),
            }
        });
        Ok(())
    }

    /// Makes the list of colours as long as that of the triangles.
    fn colour_all(&mut self) {
        if self.colours.len() < self.tris.len() {
            self.colours.resize(self.tris.len(), PLAIN);
        }
    }

    /// What the threads made of a file they read side by side.
    pub fn runs(&mut self, runs: Vec<Run>) -> Result<(), Error> {
        self.colour_all();
        self.count += settle(runs, &mut self.fine_left, self.max, self.cancel, &mut self.tris, &mut self.colours, &mut self.pictured)?;
        Ok(())
    }

    /// How many more triangles it holds.
    pub fn room(&self) -> usize {
        self.max.saturating_sub(self.tris.len() + self.pictured.len())
    }

    /// Many triangles of one colour each, made side by side; `one` gives each its corners (`None`: it has none).
    pub fn many(&mut self, n: usize, colour: u32, one: impl Fn(usize) -> Option<Tri> + Sync) -> Result<(), Error> {
        const RUN: usize = 1 << 12;
        if self.tris.len() + self.pictured.len() + n > self.max {
            return Err(Error::TooBig);
        }
        let (cancel, had) = (self.cancel, self.tris.len());
        // (straight into their place, as nearly always all of them are good; the others are taken out afterwards)
        let broken = AtomicBool::new(false);
        self.tris.par_extend((0..n).into_par_iter().with_min_len(RUN).map(|i| match one(i) {
            _ if cancel.load(Ordering::Relaxed) => [[0.0; 3]; 3],
            Some(t) if finite(&t) => t,
            _ => {
                broken.store(true, Ordering::Relaxed);
                [[f32::NAN; 3]; 3]
            }
        }));
        crate::going(cancel)?;
        if broken.into_inner() {
            let mut to = had;
            for i in had..self.tris.len() {
                if finite(&self.tris[i]) {
                    self.tris[to] = self.tris[i];
                    to += 1;
                }
            }
            self.tris.truncate(to);
        }
        let all = self.tris.len() - had;
        // (a model without colours has no list of them in the end: none is made then)
        if colour != PLAIN {
            self.colours.resize(had, PLAIN);
            self.colours.par_extend((0..all).into_par_iter().with_min_len(RUN).map(|_| colour));
        }
        self.count += all;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Found, Error> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if !self.pictured.is_empty() || !self.colours.is_empty() {
            self.colour_all();
        }
        lay(self.pictured, &mut self.fine_left, self.cancel, &mut self.tris, &mut self.colours);
        crate::going(self.cancel)?;
        // (a model without any colour is drawn as an STL is)
        if self.colours.par_iter().with_min_len(1 << 14).all(|c| *c == PLAIN) {
            self.colours = Vec::new();
        }
        Ok((self.tris, self.colours, self.count))
    }
}
