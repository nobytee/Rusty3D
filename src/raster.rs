//! Draws a model's triangles into a picture: a depth buffer, one flat shade a triangle, spread over all processor cores.
//!
//! Two steps. First the triangles are turned to the view and sorted into strips of the picture, those that hit no sample at all
//! (most of a dense scan seen from afar) dropping out on the way. Then every strip is drawn by one thread with its own part of the
//! depth buffer, so nothing is locked and the picture is the same on any number of cores.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::{Mesh, PLAIN, Tri, aside};

/// Which axis of the file points up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Up {
    Y,
    Z,
}

impl Up {
    pub fn other(self) -> Up {
        match self {
            Up::Y => Up::Z,
            Up::Z => Up::Y,
        }
    }
}

/// How the model is looked at: always from outside, turned around its middle. Zooming narrows the view rather than going nearer, so
/// no triangle ever comes behind the eye.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub up: Up,
    /// Around the upright axis, in radians.
    pub yaw: f32,
    /// From above (positive) or below, in radians; straight up and down at most.
    pub pitch: f32,
    pub zoom: f32,
    /// The model's middle on the picture, from the picture's middle, in parts of its shorter side.
    pub pan: [f32; 2],
}

/// The eye's distance from the middle, in radii.
const DISTANCE: f32 = 4.0;
const MIN_ZOOM: f32 = 0.2;
const MAX_ZOOM: f32 = 60.0;

impl Camera {
    pub fn new(up: Up) -> Camera {
        Camera { up, yaw: 0.6, pitch: 0.45, zoom: 1.0, pan: [0.0; 2] }
    }

    /// The first look, from the front and a little above, as large as the picture allows.
    pub fn framed(mesh: &Mesh, width: u32, height: u32) -> Camera {
        let mut cam = Camera::new(mesh.up);
        cam.frame(mesh, width, height);
        cam
    }

    /// Zoom and place so that the model fills the picture, seen from where it is seen now.
    pub fn frame(&mut self, mesh: &Mesh, width: u32, height: u32) {
        aside(|| self.frame_here(mesh, width, height));
    }

    fn frame_here(&mut self, mesh: &Mesh, width: u32, height: u32) {
        const FILL: f32 = 0.9;
        self.zoom = 1.0;
        self.pan = [0.0; 2];
        let view = View::new(mesh, self, width, height);
        const NONE: [f32; 4] = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let b = mesh
            .tris
            .par_chunks(1 << 14)
            .map(|run| {
                run.iter().flatten().fold(NONE, |b, p| {
                    let [x, y, _] = view.project(view.turn(*p));
                    [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
                })
            })
            .reduce(|| NONE, |a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
        let (w, h) = (width as f32, height as f32);
        let zoom = (w * FILL / (b[2] - b[0]).max(1e-3)).min(h * FILL / (b[3] - b[1]).max(1e-3)).clamp(MIN_ZOOM, MAX_ZOOM);
        let side = w.min(h);
        self.pan = [-((b[0] + b[2]) / 2.0 - w / 2.0) * zoom / side, -((b[1] + b[3]) / 2.0 - h / 2.0) * zoom / side];
        self.zoom = zoom;
    }

    /// Turns the model under the hand: `dx`, `dy` in parts of the picture's shorter side.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        use std::f32::consts::{FRAC_PI_2, PI, TAU};
        self.yaw = (self.yaw - dx * PI).rem_euclid(TAU);
        self.pitch = (self.pitch + dy * PI).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// Zooms by `factor` and keeps the place under the pointer where it is (`at`, from the picture's middle, in parts of its
    /// shorter side).
    pub fn zoom_at(&mut self, factor: f32, at: [f32; 2]) {
        let zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let k = zoom / self.zoom;
        self.zoom = zoom;
        self.pan = [at[0] - (at[0] - self.pan[0]) * k, at[1] - (at[1] - self.pan[1]) * k];
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    /// One sample a pixel: while the model is being turned.
    Fast,
    /// Four samples a pixel: smooth edges.
    Fine,
}

/// Straight-alpha BGRA, top row first: what the windows and the thumbnails take.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

struct View {
    mid: [f32; 3],
    /// Right, up, and away from the eye.
    axes: [[f32; 3]; 3],
    away: f32,
    scale: f32,
    centre: [f32; 2],
}

impl View {
    fn new(mesh: &Mesh, cam: &Camera, width: u32, height: u32) -> View {
        let (ys, yc) = cam.yaw.sin_cos();
        let (ps, pc) = cam.pitch.sin_cos();
        let side = width.min(height) as f32;
        let world = [[yc, ys, 0.0], [-ys * ps, yc * ps, pc], [-ys * pc, yc * pc, -ps]];
        // a Y-up file: its (x, y, z) stands as (x, -z, y)
        let axes = world.map(|a| match cam.up {
            Up::Z => a,
            Up::Y => [a[0], a[2], -a[1]],
        });
        View {
            mid: mesh.mid(),
            axes,
            away: DISTANCE * mesh.radius,
            // at zoom 1 the ball around the model fits
            scale: side * 0.5 * (DISTANCE * DISTANCE - 1.0).sqrt() * cam.zoom,
            centre: [width as f32 * 0.5 + cam.pan[0] * side, height as f32 * 0.5 + cam.pan[1] * side],
        }
    }

    fn turn(&self, p: [f32; 3]) -> [f32; 3] {
        let d: [f32; 3] = std::array::from_fn(|k| p[k] - self.mid[k]);
        let [r, u, f] = self.axes.map(|a| a[0] * d[0] + a[1] * d[1] + a[2] * d[2]);
        [r, u, f + self.away]
    }

    /// Across, down, and one part in the distance (larger is nearer; it is what runs straight over a flat triangle on the screen).
    fn project(&self, v: [f32; 3]) -> [f32; 3] {
        let near = 1.0 / v[2];
        [self.centre[0] + v[0] * near * self.scale, self.centre[1] - v[1] * near * self.scale, near * self.away]
    }
}

/// A triangle on the screen, waiting in a strip.
#[derive(Clone, Copy)]
struct Flat {
    x: [f32; 3],
    y: [f32; 3],
    near: [f32; 3],
    colour: u32,
}

const STRIP: usize = 64;
/// No model reaches this: `near` is about 1.
const NOTHING: f32 = 0.0;

/// Draws the model on a transparent ground.
pub fn render(mesh: &Mesh, cam: &Camera, width: u32, height: u32, quality: Quality) -> Picture {
    render_until(mesh, cam, width, height, quality, &AtomicBool::new(false)).unwrap_or(Picture { width: 0, height: 0, data: Vec::new() })
}

/// The same, but given up once `stop` is set: the smooth picture of a very large model takes a good part of a second, and a hand that
/// begins to turn it meanwhile does not wait for that.
pub fn render_until(mesh: &Mesh, cam: &Camera, width: u32, height: u32, quality: Quality, stop: &AtomicBool) -> Option<Picture> {
    aside(|| render_here(mesh, cam, width, height, quality, stop))
}

fn render_here(mesh: &Mesh, cam: &Camera, width: u32, height: u32, quality: Quality, stop: &AtomicBool) -> Option<Picture> {
    let go = || !stop.load(Ordering::Relaxed);
    let (width, height) = (width.clamp(1, 8192), height.clamp(1, 8192));
    // (four samples of a very large window would take more memory than the model)
    let n = if quality == Quality::Fine && (width as u64) * (height as u64) <= 12_000_000 { 2 } else { 1 };
    let (w, h) = ((width * n) as usize, (height * n) as usize);
    let view = View::new(mesh, cam, w as u32, h as u32);

    let ink = Ink::new();
    let strips = h.div_ceil(STRIP);
    let run = (mesh.tris.len() / (rayon::current_num_threads() * 4)).clamp(1 << 12, 1 << 16);
    let sorted: Vec<Vec<Vec<Flat>>> = mesh
        .tris
        .par_chunks(run)
        .enumerate()
        .map(|(i, tris)| go().then(|| sort(tris, mesh.colours.get(i * run..).unwrap_or_default(), &view, &ink, w, h, strips)))
        .collect::<Option<_>>()?;

    let mut depth = vec![NOTHING; w * h];
    let mut colour = vec![0u32; w * h];
    depth.par_chunks_mut(w * STRIP).zip(colour.par_chunks_mut(w * STRIP)).enumerate().for_each(|(s, (depth, colour))| {
        for run in sorted.iter().take_while(|_| go()) {
            run[s].iter().for_each(|t| draw(t, w, s * STRIP, depth, colour));
        }
    });
    if !go() {
        return None;
    }

    let mut data = vec![0u8; (width * height * 4) as usize];
    data.par_chunks_mut(width as usize * 4 * 16).enumerate().for_each(|(i, rows)| {
        for (j, row) in rows.chunks_mut(width as usize * 4).enumerate() {
            let y = i * 16 + j;
            if n == 1 {
                row.chunks_exact_mut(4).zip(&colour[y * w..]).for_each(|(out, c)| out.copy_from_slice(&c.to_le_bytes()));
            } else {
                let (a, b) = colour[2 * y * w..(2 * y + 2) * w].split_at(w);
                for ((out, a), b) in row.chunks_exact_mut(4).zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
                    out.copy_from_slice(&mean([a[0], a[1], b[0], b[1]]));
                }
            }
        }
    });
    Some(Picture { width, height, data })
}

/// Four samples as one pixel: the colour of those that hit something, as solid as many as there are.
fn mean(samples: [u32; 4]) -> [u8; 4] {
    if samples[0] == samples[1] && samples[1] == samples[2] && samples[2] == samples[3] {
        return samples[0].to_le_bytes();
    }
    let mut sum = [0u32; 3];
    let mut hit = 0;
    for s in samples.iter().filter(|s| **s != 0) {
        let c = s.to_le_bytes();
        (0..3).for_each(|k| sum[k] += c[k] as u32);
        hit += 1;
    }
    let c = sum.map(|v| ((v + hit / 2) / hit) as u8);
    [c[0], c[1], c[2], (hit * 255 / 4) as u8]
}

/// Turns a run of triangles to the view and puts each into the strips it touches.
fn sort(tris: &[Tri], colours: &[u32], view: &View, ink: &Ink, w: usize, h: usize, strips: usize) -> Vec<Vec<Flat>> {
    let mut out: Vec<Vec<Flat>> = (0..strips).map(|_| Vec::new()).collect();
    let (wf, hf) = (w as f32, h as f32);
    for (i, t) in tris.iter().enumerate() {
        let v = t.map(|p| view.turn(p));
        let p = v.map(|v| {
            let [x, y, near] = view.project(v);
            // on a grid of sixteenths, where the edge test below is exact: two triangles that share an edge leave no gap between them
            [(x * 16.0).round() / 16.0, (y * 16.0).round() / 16.0, near]
        });
        let x = [p[0][0], p[1][0], p[2][0]];
        let y = [p[0][1], p[1][1], p[2][1]];
        let (x0, x1) = (x[0].min(x[1]).min(x[2]), x[0].max(x[1]).max(x[2]));
        let (y0, y1) = (y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]));
        // the samples are at the middles of the pixels: a triangle between them is not seen
        if (x0 - 0.5).ceil().max(0.0) > (x1 - 0.5).floor().min(wf - 1.0) {
            continue;
        }
        let (top, bottom) = ((y0 - 0.5).ceil().max(0.0), (y1 - 0.5).floor().min(hf - 1.0));
        // (written so that a number that is none is left out as well)
        if !(top <= bottom) {
            continue;
        }
        let flat = Flat { x, y, near: [p[0][2], p[1][2], p[2][2]], colour: shade(&v, colours.get(i).copied().unwrap_or(PLAIN), ink) };
        for s in &mut out[top as usize / STRIP..=bottom as usize / STRIP] {
            s.push(flat);
        }
    }
    out
}

/// Tables: a power for each triangle adds up in a dense model.
struct Ink {
    /// Light to a byte of colour, brightened in the dark parts as a screen wants it.
    tone: [u8; 1024],
    /// The way back: how much light a byte of the file's colour throws back. (Black throws back a little too, or a black model would
    /// have no shape, and all of them a little more than they are given, as most of a body does not face the light.)
    light: [f32; 256],
}

impl Ink {
    fn new() -> Ink {
        Ink {
            tone: std::array::from_fn(|i| ((i as f32 / 1023.0).powf(1.0 / 1.35) * 255.0) as u8),
            light: std::array::from_fn(|i| 0.03 + 1.12 * (i as f32 / 255.0).powf(1.35)),
        }
    }
}

/// The triangle's one colour, lit from beside the eye. Both sides are lit alike: many files have some triangles the wrong way round.
fn shade(v: &[[f32; 3]; 3], own: u32, ink: &Ink) -> u32 {
    let e = |i: usize| -> [f32; 3] { std::array::from_fn(|k| v[i][k] - v[0][k]) };
    let (a, b) = (e(1), e(2));
    let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let len = dot(n, n).sqrt();
    let toward = if dot(n, v[0]) > 0.0 { -1.0 } else { 1.0 };
    // (one with no area has no direction: as if it faced the eye)
    let n = if len > 0.0 { n.map(|c| c * toward / len) } else { [0.0, 0.0, -1.0] };

    // each a direction to a light, of length 1: from the upper left, a weaker one from the right, and the first one's gleam
    let key = dot(n, [-0.417, 0.644, -0.641]).max(0.0);
    let fill = dot(n, [0.862, 0.123, -0.492]).max(0.0);
    let gleam = dot(n, [-0.230, 0.356, -0.906]).max(0.0).powi(24);
    let sky = 0.5 + 0.5 * n[1];
    let light = 0.16 + 0.14 * sky + 0.62 * key + 0.20 * fill;
    // blue, green, red
    let own = if own == PLAIN { [0.86f32, 0.78, 0.70] } else { [own, own >> 8, own >> 16].map(|c| ink.light[(c & 0xff) as usize]) };
    let c = own.map(|c| ink.tone[(((c * light + 0.10 * gleam) * 1023.0) as usize).min(1023)] as u32);
    0xff00_0000 | c[2] << 16 | c[1] << 8 | c[0]
}

/// Draws one triangle into a strip that begins at row `first`.
fn draw(t: &Flat, w: usize, first: usize, depth: &mut [f32], colour: &mut [u32]) {
    let mut x = t.x.map(f64::from);
    let mut y = t.y.map(f64::from);
    let mut near = t.near.map(f64::from);
    let mut area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    if area == 0.0 {
        return;
    }
    if area < 0.0 {
        x.swap(1, 2);
        y.swap(1, 2);
        near.swap(1, 2);
        area = -area;
    }
    let least = |v: &[f64; 3]| (v[0].min(v[1]).min(v[2]) - 0.5).ceil();
    let most = |v: &[f64; 3]| (v[0].max(v[1]).max(v[2]) - 0.5).floor();
    let rows = depth.len() / w;
    let left = least(&x).max(0.0) as usize;
    let right = most(&x).min(w as f64 - 1.0) as usize;
    let top = least(&y).max(first as f64) as usize;
    let bottom = most(&y).min((first + rows) as f64 - 1.0) as usize;

    // for each edge how far inside a sample is (0 on it), at the first sample and by how much it changes a step right and down
    let (sx, sy) = (left as f64 + 0.5, top as f64 + 0.5);
    let edge = |a: usize, b: usize| {
        let (dx, dy) = (x[b] - x[a], y[b] - y[a]);
        (dx * (sy - y[a]) - dy * (sx - x[a]), -dy, dx)
    };
    let mut e = [edge(1, 2), edge(2, 0), edge(0, 1)];
    let (k1, k2) = ((near[1] - near[0]) / area, (near[2] - near[0]) / area);
    let step = (e[1].1 * k1 + e[2].1 * k2) as f32;

    if right - left < 6 {
        // a small one, as nearly all are in a scan: asking each sample is quicker than working out where each row begins
        let across = (e[0].1, e[1].1, e[2].1);
        for r in top..=bottom {
            let row = (r - first) * w + left;
            let (mut a, mut b, mut c) = (e[0].0, e[1].0, e[2].0);
            for (d, px) in depth[row..=row + right - left].iter_mut().zip(&mut colour[row..=row + right - left]) {
                if a >= 0.0 && b >= 0.0 && c >= 0.0 {
                    let z = (near[0] + b * k1 + c * k2) as f32;
                    if z > *d {
                        (*d, *px) = (z, t.colour);
                    }
                }
                (a, b, c) = (a + across.0, b + across.1, c + across.2);
            }
            for (at, _, down) in &mut e {
                *at += *down;
            }
        }
        return;
    }
    for r in top..=bottom {
        // where the row enters and leaves the triangle
        let (mut from, mut to) = (0.0f64, (right - left) as f64);
        for (at, across, _) in &e {
            if *across > 0.0 {
                from = from.max((-at / across).ceil());
            } else if *across < 0.0 {
                to = to.min((at / -across).floor());
            } else if *at < 0.0 {
                to = -1.0;
            }
        }
        if from <= to {
            let at = (near[0] + (e[1].0 + e[1].1 * from) * k1 + (e[2].0 + e[2].1 * from) * k2) as f32;
            let row = (r - first) * w + left;
            let span = row + from as usize..row + to as usize + 1;
            for (i, (d, c)) in depth[span.clone()].iter_mut().zip(&mut colour[span]).enumerate() {
                let z = at + step * i as f32;
                let nearer = z > *d;
                *d = if nearer { z } else { *d };
                *c = if nearer { t.colour } else { *c };
            }
        }
        for (at, _, down) in &mut e {
            *at += *down;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box from its corners, twelve triangles.
    fn cuboid(size: [f32; 3], up: Up) -> Mesh {
        let p = |i: usize| -> [f32; 3] { std::array::from_fn(|k| if i >> k & 1 == 1 { size[k] } else { 0.0 }) };
        let sides = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
        let tris = sides.iter().flat_map(|s| [[p(s[0]), p(s[1]), p(s[2])], [p(s[0]), p(s[2]), p(s[3])]]).collect();
        Mesh::new(tris, up).unwrap()
    }

    /// The box of the pixels that are not empty: left, top, right, bottom.
    fn drawn(p: &Picture) -> [u32; 4] {
        let mut b = [u32::MAX, u32::MAX, 0, 0];
        for (i, px) in p.data.chunks_exact(4).enumerate() {
            if px[3] > 0 {
                let (x, y) = (i as u32 % p.width, i as u32 / p.width);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
        b
    }

    #[test]
    fn the_first_look_fills_the_picture_whatever_its_shape() {
        for size in [[1.0, 1.0, 1.0], [100.0, 1.0, 1.0], [0.001, 0.002, 0.05], [1.0, 300.0, 20.0], [1.0, 1.0, 0.0]] {
            for (w, h) in [(200, 200), (400, 120), (90, 300)] {
                let m = cuboid(size, Up::Z);
                let b = drawn(&render(&m, &Camera::framed(&m, w, h), w, h, Quality::Fine));
                let fill = ((b[2] - b[0]) as f32 / w as f32).max((b[3] - b[1]) as f32 / h as f32);
                assert!((0.86..=0.93).contains(&fill), "{size:?} in {w}x{h}: {b:?}");
                // in the middle, as far from one side as from the other
                assert!((b[0] as i32 - (w as i32 - 1 - b[2] as i32)).abs() <= 2 && (b[1] as i32 - (h as i32 - 1 - b[3] as i32)).abs() <= 2, "{b:?}");
            }
        }
    }

    #[test]
    fn a_tall_model_stands_upright_in_both_kinds_of_file() {
        for (size, up) in [([1.0, 1.0, 5.0], Up::Z), ([1.0, 5.0, 1.0], Up::Y)] {
            let m = cuboid(size, up);
            let b = drawn(&render(&m, &Camera::framed(&m, 300, 300), 300, 300, Quality::Fast));
            assert!(b[3] - b[1] > 2 * (b[2] - b[0]), "{up:?}: {b:?}");
        }
    }

    /// A closed body has no hole: from no side does the ground show through between two triangles that share an edge.
    #[test]
    fn no_gap_between_triangles() {
        let m = {
            // a ball of 2 x 48 x 24 triangles
            let (n, k) = (48, 24);
            let p = |i: usize, j: usize| {
                let (a, b) = (i as f32 / n as f32 * std::f32::consts::TAU, j as f32 / k as f32 * std::f32::consts::PI);
                [b.sin() * a.cos(), b.sin() * a.sin(), b.cos()]
            };
            let tris = (0..n).flat_map(|i| (0..k).flat_map(move |j| [[p(i, j), p(i + 1, j), p(i, j + 1)], [p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)]])).collect();
            Mesh::new(tris, Up::Z).unwrap()
        };
        for i in 0..12 {
            let mut cam = Camera::framed(&m, 211, 211);
            cam.orbit(i as f32 * 0.17, i as f32 * 0.09 - 0.5);
            let p = render(&m, &cam, 211, 211, Quality::Fast);
            for y in 0..211 {
                let row: Vec<bool> = (0..211).map(|x| p.data[(y * 211 + x) * 4 + 3] > 0).collect();
                let turns = row.windows(2).filter(|w| w[0] != w[1]).count();
                assert!(turns <= 2, "row {y} of view {i} has a hole");
            }
        }
    }

    #[test]
    fn what_is_in_front_hides_what_is_behind() {
        // two sheets facing the front, the one nearer to it (smaller y) smaller; both ways round in the file
        let sheet = |y: f32, r: f32| [[[-r, y, -r], [r, y, -r], [r, y, r]], [[-r, y, -r], [r, y, r], [-r, y, r]]];
        let tilted = [[-0.5, -1.0, -0.5], [0.5, -1.2, -0.5], [0.0, -1.0, 0.5]];
        let mut tris = sheet(1.0, 1.0).to_vec();
        tris.push(tilted);
        let mut cam = Camera::new(Up::Z);
        (cam.yaw, cam.pitch) = (0.0, 0.0);
        let one = render(&Mesh::new(tris.clone(), Up::Z).unwrap(), &cam, 101, 101, Quality::Fast);
        tris.reverse();
        let other = render(&Mesh::new(tris, Up::Z).unwrap(), &cam, 101, 101, Quality::Fast);
        assert_eq!(one.data, other.data);
        let at = |x: usize, y: usize| &one.data[(y * 101 + x) * 4..][..4];
        assert_ne!(at(50, 50), at(28, 72), "the triangle in front has a shade of its own");
    }

    /// Each side of a box in a colour of its own: the picture has that colour there, whole and as the coarse stand-in.
    #[test]
    fn a_coloured_model_is_drawn_in_its_colours() {
        let mut m = cuboid([1.0, 1.0, 1.0], Up::Z);
        // (below, above, front, back, left, right)
        m.colours = [0x000000, 0xffffff, 0xff0000, 0x00ff00, 0x0000ff, PLAIN].iter().flat_map(|c| [*c; 2]).collect();
        for m in [&m, &m.coarse()] {
            let mut cam = Camera::new(Up::Z);
            let mut seen = |yaw: f32, pitch: f32| {
                (cam.yaw, cam.pitch) = (yaw, pitch);
                let p = render(m, &cam, 41, 41, Quality::Fine);
                let c = &p.data[(20 * 41 + 20) * 4..][..4];
                [c[2], c[1], c[0]].map(i32::from)
            };
            use std::f32::consts::{FRAC_PI_2, PI};
            let ([r, g, b], [r2, g2, b2]) = (seen(0.0, 0.0), seen(PI, 0.0));
            assert!(r > 150 && g < 60 && b < 60 && g2 > 150 && r2 < 60 && b2 < 60, "{:?} {:?}", [r, g, b], [r2, g2, b2]);
            let sides = [seen(FRAC_PI_2, 0.0), seen(-FRAC_PI_2, 0.0)];
            assert!(sides.iter().any(|[r, _, b]| *b > 150 && *r < 60) && sides.iter().any(|[r, g, b]| r < g && g < b && *r > 100), "{sides:?}");
            let (above, below) = (seen(0.0, FRAC_PI_2), seen(0.0, -FRAC_PI_2));
            assert!(above.iter().all(|c| *c > 180) && below.iter().all(|c| (1..90).contains(c)), "{above:?} {below:?}");
        }
    }

    #[test]
    fn zooming_keeps_the_place_under_the_pointer() {
        let m = cuboid([1.0, 2.0, 3.0], Up::Z);
        let mut cam = Camera::framed(&m, 400, 400);
        let corner = |cam: &Camera| {
            let v = View::new(&m, cam, 400, 400);
            v.project(v.turn([1.0, 2.0, 3.0]))
        };
        let before = corner(&cam);
        cam.zoom_at(3.0, [(before[0] - 200.0) / 400.0, (before[1] - 200.0) / 400.0]);
        let after = corner(&cam);
        assert!((before[0] - after[0]).abs() < 0.01 && (before[1] - after[1]).abs() < 0.01);
        cam.zoom_at(1e9, [0.0; 2]);
        // far in, most of the model lies outside: nothing breaks
        render(&m, &cam, 64, 64, Quality::Fine);
        cam.zoom_at(0.0, [5.0, -5.0]);
        render(&m, &cam, 1, 1, Quality::Fine);
    }
}
