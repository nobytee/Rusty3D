//! Draws a model's triangles into a picture: a depth buffer, spread over all processor cores.
//!
//! Three steps. First the triangles are turned to the view and sorted into strips of the picture, those that hit no sample at all
//! (most of a dense scan seen from afar) dropping out on the way. Then every strip is drawn by one thread with its own part of the
//! depth buffer, so nothing is locked and the picture is the same on any number of cores. Only which triangle is seen where is kept;
//! the light is worked out last, once for each pixel, so it costs the same for a model of a hundred triangles and one of millions.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use crate::points::Points;
use crate::{Body, Mesh, PLAIN, Tri, aside, splats};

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
        let with = |b: [f32; 4], p: &[f32; 3]| {
            let [x, y, _] = view.project(view.turn(*p));
            [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
        };
        let both = |a: [f32; 4], b: [f32; 4]| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
        let b = match &mesh.body {
            Body::Triangles => mesh.tris.par_chunks(1 << 14).map(|run| run.iter().flatten().fold(NONE, with)).reduce(|| NONE, both),
            Body::Points(c) => {
                let inside = |p: &&[f32; 3]| (0..3).all(|k| (mesh.min[k]..=mesh.max[k]).contains(&p[k]));
                c.dots.par_chunks(1 << 14).map(|run| run.iter().map(|d| &d.0).filter(inside).fold(NONE, with)).reduce(|| NONE, both)
            }
            _ => (0..8).map(|i| std::array::from_fn(|k| if i >> k & 1 == 1 { mesh.max[k] } else { mesh.min[k] })).fold(NONE, |b, p| with(b, &p)),
        };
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

pub(crate) struct View {
    pub mid: [f32; 3],
    /// Right, up, and away from the eye.
    pub axes: [[f32; 3]; 3],
    /// How far the eye is from the middle.
    pub away: f32,
    pub scale: f32,
    pub centre: [f32; 2],
}

impl View {
    pub fn new(mesh: &Mesh, cam: &Camera, width: u32, height: u32) -> View {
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

    pub fn turn(&self, p: [f32; 3]) -> [f32; 3] {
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

/// A triangle on the screen, waiting in a strip: its corners in sixteenths of a pixel, where the edge test is exact (two triangles that
/// share an edge leave no gap between them), and which one it is.
#[derive(Clone, Copy)]
struct Flat {
    x: [i32; 3],
    y: [i32; 3],
    near: [f32; 3],
    id: u32,
}

const STRIP: usize = 32;
/// No model reaches this: `near` is about 1.
const NOTHING: f32 = 0.0;

/// What a picture is made in. It stays with the model: fresh memory for each picture takes the system as long as drawing it.
#[derive(Default)]
pub(crate) struct Scratch {
    sorted: Vec<Vec<Vec<Flat>>>,
    depth: Vec<f32>,
    /// Which triangle is seen there, + 1.
    seen: Vec<u32>,
    /// For points: how near, and behind that the colour. The larger of two such numbers is the nearer one, whichever thread
    /// comes first, so nothing is locked and the picture is always the same.
    dots: Vec<AtomicU64>,
    splats: splats::Scratch,
}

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
    // (millions of points are finer than the pixels: smooth edges add nothing there, and take their time)
    let dense = match &mesh.body {
        Body::Points(p) => p.dots.len() > 2_500_000,
        // (these have no edges at all)
        Body::Splats(_) | Body::Fog(_) => true,
        Body::Triangles => false,
    };
    let n = if quality == Quality::Fine && !dense && (width as u64) * (height as u64) <= 12_000_000 { 2 } else { 1 };
    let (w, h) = ((width * n) as usize, (height * n) as usize);
    let view = View::new(mesh, cam, w as u32, h as u32);

    // (two pictures of one model at the same time: the second one works in memory of its own)
    let kept = || mesh.scratch.lock().unwrap_or_else(|e| e.into_inner());
    let mut scratch = kept().take().unwrap_or_default();
    let other = match &mesh.body {
        Body::Points(points) => Some(cloud(points, &view, (w, h), n as usize, quality, &mut scratch, &go)),
        Body::Splats(splats) => Some(splats.draw(&view, (w, h), quality, &mut scratch.splats, &go)),
        Body::Fog(fog) => Some(fog.draw(&view, (w, h), quality, &go)),
        Body::Triangles => None,
    };
    if let Some(picture) = other {
        *kept() = Some(scratch);
        return picture.map(|data| Picture { width, height, data });
    }
    let Scratch { sorted, depth, seen, .. } = &mut scratch;

    let strips = h.div_ceil(STRIP);
    let run = (mesh.tris.len() / (rayon::current_num_threads() * 4)).clamp(1 << 12, 1 << 16);
    sorted.resize_with(mesh.tris.len().div_ceil(run), Vec::new);
    mesh.tris.par_chunks(run).zip(sorted.par_iter_mut()).enumerate().for_each(|(i, (tris, out))| {
        out.resize_with(strips, Vec::new);
        out.iter_mut().for_each(Vec::clear);
        if go() {
            sort(tris, (i * run) as u32, &view, w, h, out);
        }
    });

    depth.resize(w * h, NOTHING);
    seen.resize(w * h, 0);
    depth.par_chunks_mut(w * STRIP).zip(seen.par_chunks_mut(w * STRIP)).with_max_len(1).enumerate().for_each(|(s, (depth, seen))| {
        depth.fill(NOTHING);
        seen.fill(0);
        for run in sorted.iter().take_while(|_| go()) {
            run[s].iter().for_each(|t| draw(t, w, s * STRIP, depth, seen));
        }
    });

    let picture = go().then(|| {
        let ink = Ink::new();
        let hollow = Hollow::new(w, h, n as usize, view.scale);
        let (n, row) = (n as usize, width as usize * 4);
        let mut data = vec![0u8; row * height as usize];
        data.par_chunks_mut(row * 8).enumerate().for_each(|(i, rows)| {
            let mut faces = Faces::new(mesh, &view, &ink);
            for (j, row) in rows.chunks_mut(row).enumerate() {
                let y = (i * 8 + j) * n;
                let mut before = None;
                for (x, out) in row.chunks_exact_mut(4).enumerate() {
                    let (x, at) = (x * n, y * w + x * n);
                    let ids = if n == 1 { [seen[at]; 4] } else { [seen[at], seen[at + 1], seen[at + w], seen[at + w + 1]] };
                    if ids == [0; 4] {
                        continue;
                    }
                    // (from a sample that shows the model)
                    let k = ids.iter().position(|id| *id != 0).unwrap_or(0);
                    let dark = hollow.at(depth, x + k % 2, y + k / 2, &mut before);
                    let c = if ids == [ids[0]; 4] {
                        let half = n as f32 * 0.5;
                        faces.colour(ids[0], x as f32 + half, y as f32 + half, dark)
                    } else {
                        mean(std::array::from_fn(|k| if ids[k] == 0 { 0 } else { faces.colour(ids[k], (x + k % 2) as f32 + 0.5, (y + k / 2) as f32 + 0.5, dark) }))
                    };
                    out.copy_from_slice(&c.to_le_bytes());
                }
            }
        });
        Picture { width, height, data }
    });
    *kept() = Some(scratch);
    picture
}

/// Draws a cloud: each point as a dot that reaches to the next one, darker where something close by stands in front of it. (Points have no
/// side that faces the light; the edges make the shape.)
fn cloud(points: &Points, view: &View, (w, h): (usize, usize), n: usize, quality: Quality, scratch: &mut Scratch, go: &(impl Fn() -> bool + Sync)) -> Option<Vec<u8>> {
    const RUN: usize = 1 << 12;
    /// While it is turned, no more than so many.
    const MOVING: usize = 2_500_000;
    let step = if quality == Quality::Fast { points.dots.len().div_ceil(MOVING) } else { 1 };
    // (fewer points reach farther)
    let apart = points.apart * (step as f32).sqrt() * 0.85;
    let Scratch { dots, depth, .. } = scratch;
    dots.resize_with(w * h, AtomicU64::default);
    dots.par_chunks_mut(1 << 14).for_each(|d| d.iter_mut().for_each(|d| *d.get_mut() = 0));
    let dots = &dots[..];
    let put = |at: usize, v: u64| {
        // (looking is much quicker than writing, and most are behind another one)
        if dots[at].load(Ordering::Relaxed) < v {
            dots[at].fetch_max(v, Ordering::Relaxed);
        }
    };
    points.dots.par_chunks(RUN * step).for_each(|run| {
        if !go() {
            return;
        }
        for j in 0..run.len().div_ceil(step) {
            // (one of each few, not always the same of them: scanners write in lines, and these would come out as stripes)
            let i = (j * step + if step > 1 { (j.wrapping_mul(0x9E37_79B9) >> 16) % step } else { 0 }).min(run.len() - 1);
            let v = view.turn(run[i].0);
            if v[2] < view.away * 0.05 {
                continue;
            }
            let [x, y, near] = view.project(v);
            let (wide, high) = (w as f32, h as f32);
            let far = (apart * view.scale / v[2]).min(24.0 * n as f32);
            if !(x > -far && y > -far && x < wide + far && y < high + far) {
                continue;
            }
            let v = (near.to_bits() as u64) << 32 | (run[i].1 | 0xff00_0000) as u64;
            if far < 0.75 {
                if x >= 0.0 && y >= 0.0 && x < wide && y < high {
                    put(y as usize * w + x as usize, v);
                }
                continue;
            }
            let rows = ((y - far + 0.5).max(0.0) as usize)..((y + far + 0.5).max(0.0) as usize).min(h);
            for row in rows {
                let dy = row as f32 + 0.5 - y;
                let half = (far * far - dy * dy).max(0.25).sqrt();
                let (a, b) = ((x - half + 0.5).max(0.0) as usize, ((x + half + 0.5).max(0.0) as usize).min(w));
                (a..b).for_each(|c| put(row * w + c, v));
            }
        }
    });
    if !go() {
        return None;
    }
    depth.resize(w * h, NOTHING);
    depth.par_chunks_mut(1 << 14).zip(dots.par_chunks(1 << 14)).for_each(|(to, from)| to.iter_mut().zip(from).for_each(|(to, from)| *to = f32::from_bits((from.load(Ordering::Relaxed) >> 32) as u32)));
    let depth = &depth[..];
    let hollow = Hollow::new(w, h, n, view.scale);
    let row = w / n * 4;
    let mut data = vec![0u8; row * (h / n)];
    data.par_chunks_mut(row * 8).enumerate().for_each(|(i, rows)| {
        for (j, row) in rows.chunks_mut(row).enumerate() {
            let y = (i * 8 + j) * n;
            let mut before = None;
            for (x, out) in row.chunks_exact_mut(4).enumerate() {
                let x = x * n;
                let (mut sum, mut hit, mut first) = ([0f32; 3], 0, None);
                for k in 0..n * n {
                    let at = (y + k / n) * w + x + k % n;
                    let c = dots[at].load(Ordering::Relaxed) as u32;
                    if c > 0 {
                        let c = c.to_le_bytes();
                        (0..3).for_each(|k| sum[k] += c[k] as f32);
                        hit += 1;
                        first.get_or_insert((x + k % n, y + k / n));
                    }
                }
                let Some((sx, sy)) = first else { continue };
                // (a rough surface like a wood has hollows everywhere: half of it, or it would be night there)
                let dark = (0.45 + 0.55 * hollow.at(depth, sx, sy, &mut before)) * rimmed(depth, w, h, sx, sy, n, view.scale);
                (0..3).for_each(|k| out[k] = (sum[k] / hit as f32 * dark).min(255.0) as u8);
                out[3] = (hit * 255 / (n * n)) as u8;
            }
        }
    });
    Some(data)
}

/// How much of the light is left at a place whose neighbours are nearer.
#[inline(always)]
fn rimmed(depth: &[f32], w: usize, h: usize, x: usize, y: usize, n: usize, scale: f32) -> f32 {
    let far = 2 * n;
    if x < far || y < far || x + far >= w || y + far >= h {
        return 1.0;
    }
    let at = y * w + x;
    let here = depth[at];
    let mut sum = 0.0;
    for (step, one) in [(far, 1.0), (n, 0.7)] {
        for i in [at - step, at + step, at - step * w, at + step * w] {
            // (as a slope: how much deeper for each pixel to the side)
            sum += ((depth[i] - here) / here * scale / step as f32 - 0.6).clamp(0.0, 3.0) * one;
        }
    }
    1.0 / (1.0 + sum * 0.08)
}

/// Four samples as one pixel: the colour of those that hit something, as solid as many as there are.
fn mean(samples: [u32; 4]) -> u32 {
    let mut sum = [0u32; 3];
    let mut hit = 0;
    for s in samples.iter().filter(|s| **s != 0) {
        let c = s.to_le_bytes();
        (0..3).for_each(|k| sum[k] += c[k] as u32);
        hit += 1;
    }
    let c = sum.map(|v| ((v + hit / 2) / hit) as u8);
    u32::from_le_bytes([c[0], c[1], c[2], (hit * 255 / 4) as u8])
}

/// The first and the last sample between two places, in sixteenths: the samples are at the middles of the pixels.
#[inline(always)]
fn samples(low: i32, high: i32, most: i32) -> (i32, i32) {
    (((low + 7) >> 4).max(0), ((high - 8) >> 4).min(most))
}

/// Turns a run of triangles to the view and puts each into the strips it touches. Those that hit no sample at all drop out (nearly all of
/// a dense scan seen from afar), so the work until then is done for many at once, in loops the compiler makes one instruction for
/// several of.
fn sort(tris: &[Tri], first: u32, view: &View, w: usize, h: usize, out: &mut [Vec<Flat>]) {
    const MANY: usize = 64;
    // (a number this much larger has no room for fractions: adding it rounds, and what is behind the point is gone)
    const ROUND: f32 = 12_582_912.0;
    // no place farther than this fits; it is many windows away
    const FAR: f32 = 2_000_000.0;
    let (wide, high) = (w as i32 - 1, h as i32 - 1);
    let grid = |v: f32| (v + ROUND).to_bits() as i32 - ROUND.to_bits() as i32;
    let least = |a: f32, b: f32| if a < b { a } else { b };
    let most = |a: f32, b: f32| if a > b { a } else { b };

    let (mut x, mut y, mut near) = ([[0i32; MANY]; 3], [[0i32; MANY]; 3], [[0f32; MANY]; 3]);
    let mut kept = [false; MANY];
    for (b, batch) in tris.chunks(MANY).enumerate() {
        let n = batch.len();
        let mut far = 0f32;
        for k in 0..3 {
            let mut p = [[0f32; MANY]; 3];
            for (i, t) in batch.iter().enumerate() {
                (p[0][i], p[1][i], p[2][i]) = (t[k][0] - view.mid[0], t[k][1] - view.mid[1], t[k][2] - view.mid[2]);
            }
            let [px, py, pz] = &p;
            let turned = |i: usize, a: &[f32; 3]| a[0] * px[i] + a[1] * py[i] + a[2] * pz[i];
            for i in 0..MANY {
                let one = 1.0 / (turned(i, &view.axes[2]) + view.away);
                let across = (view.centre[0] + turned(i, &view.axes[0]) * one * view.scale) * 16.0;
                let down = (view.centre[1] - turned(i, &view.axes[1]) * one * view.scale) * 16.0;
                far = most(far, most(across.abs(), down.abs()));
                x[k][i] = grid(most(-FAR, least(FAR, across)));
                y[k][i] = grid(most(-FAR, least(FAR, down)));
                near[k][i] = one * view.away;
            }
        }
        for i in 0..MANY {
            let (x0, x1) = (x[0][i].min(x[1][i]).min(x[2][i]), x[0][i].max(x[1][i]).max(x[2][i]));
            let (y0, y1) = (y[0][i].min(y[1][i]).min(y[2][i]), y[0][i].max(y[1][i]).max(y[2][i]));
            let ((l, r), (t, b)) = (samples(x0, x1, wide), samples(y0, y1, high));
            kept[i] = (l <= r) & (t <= b);
        }
        for i in (0..n).filter(|i| kept[*i]) {
            let id = first + (b * MANY + i) as u32;
            let mut flat = Flat { x: [x[0][i], x[1][i], x[2][i]], y: [y[0][i], y[1][i], y[2][i]], near: [near[0][i], near[1][i], near[2][i]], id };
            if far > FAR {
                // (zoomed in until the model is many times the window: those that reach out so far are cut at its rim)
                if !clipped(&batch[i], view, &mut flat, wide, high, out) {
                    continue;
                }
            }
            put(flat, wide, high, out);
        }
    }
}

/// Into the strips, unless it goes past the only sample its box has.
#[inline(always)]
fn put(flat: Flat, wide: i32, high: i32, out: &mut [Vec<Flat>]) {
    let Flat { x, y, .. } = flat;
    let (left, right) = samples(x[0].min(x[1]).min(x[2]), x[0].max(x[1]).max(x[2]), wide);
    let (top, bottom) = samples(y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]), high);
    if left > right || top > bottom {
        return;
    }
    if left == right && top == bottom {
        let (sx, sy) = (left * 16 + 8, top * 16 + 8);
        let edge = |a: usize, b: usize| (x[b] - x[a]) as i64 * (sy - y[a]) as i64 - (y[b] - y[a]) as i64 * (sx - x[a]) as i64;
        let e = [edge(0, 1), edge(1, 2), edge(2, 0)];
        if e.iter().any(|v| *v < 0) && e.iter().any(|v| *v > 0) {
            return;
        }
    }
    for s in &mut out[top as usize / STRIP..=bottom as usize / STRIP] {
        s.push(flat);
    }
}

/// A triangle with a corner too far away for the grid: it is cut to a frame around the window, and what is left goes into the strips as
/// a fan. `true`: it was not one of them, and goes there as it is.
fn clipped(t: &Tri, view: &View, flat: &mut Flat, wide: i32, high: i32, out: &mut [Vec<Flat>]) -> bool {
    const FRAME: f64 = 60_000.0;
    let p = t.map(|p| view.project(view.turn(p)).map(f64::from));
    if p.iter().all(|p| p[0].abs() <= FRAME && p[1].abs() <= FRAME) {
        return true;
    }
    let mut left = p.to_vec();
    for (k, side) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)] {
        let mut now = Vec::with_capacity(left.len() + 1);
        for i in 0..left.len() {
            let (a, b) = (left[i], left[(i + 1) % left.len()]);
            let (da, db) = (FRAME - a[k] * side, FRAME - b[k] * side);
            if da >= 0.0 {
                now.push(a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                now.push(std::array::from_fn(|j| a[j] + (b[j] - a[j]) * (da / (da - db))));
            }
        }
        left = now;
    }
    for i in 2..left.len() {
        let c = [left[0], left[i - 1], left[i]];
        let grid = |k: usize| c.map(|p| (p[k] * 16.0).round() as i32);
        put(Flat { x: grid(0), y: grid(1), near: c.map(|p| p[2] as f32), id: flat.id }, wide, high, out);
    }
    false
}

/// Tables: a power for each pixel adds up.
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

    fn own(&self, colour: u32) -> [f32; 3] {
        // blue, green, red
        if colour == PLAIN { [0.86f32, 0.78, 0.70] } else { [colour, colour >> 8, colour >> 16].map(|c| self.light[(c & 0xff) as usize]) }
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// How bright a place is that faces `n` (right, up, away from the eye), and how much it gleams.
#[inline(always)]
fn lit(n: [f32; 3]) -> (f32, f32) {
    // each a direction to a light, of length 1: from the upper left, a weaker one from the right, and the first one's gleam
    let key = dot(n, [-0.417, 0.644, -0.641]).max(0.0);
    let fill = dot(n, [0.862, 0.123, -0.492]).max(0.0);
    let gleam = dot(n, [-0.230, 0.356, -0.906]).max(0.0);
    // (to the power of 24)
    let g3 = gleam * gleam * gleam;
    let g6 = g3 * g3;
    let g12 = g6 * g6;
    (0.16 + 0.14 * (0.5 + 0.5 * n[1]) + 0.62 * key + 0.20 * fill, 0.10 * g12 * g12)
}

/// `dark`: how much of the light gets there.
#[inline(always)]
fn inked(ink: &Ink, own: [f32; 3], (light, gleam): (f32, f32), dark: f32) -> u32 {
    let c = own.map(|c| ink.tone[(((c * light + gleam) * dark * 1023.0) as usize).min(1023)] as u32);
    0xff00_0000 | c[2] << 16 | c[1] << 8 | c[0]
}

/// A triangle that is seen, ready to give the colour of its pixels.
#[derive(Clone, Copy)]
struct Face {
    id: u32,
    own: [f32; 3],
    /// The light on all of it, if it is flat.
    flat: Option<(f32, f32)>,
    /// Which way it faces at its corners, and what says how near a pixel is to each.
    corners: [[f32; 3]; 3],
    at: [f32; 2],
    share: [[f32; 2]; 2],
}

/// The triangles met last: a pixel mostly shows the one its neighbour shows.
struct Faces<'a> {
    mesh: &'a Mesh,
    round: Option<&'a [crate::round::Corners]>,
    view: &'a View,
    ink: &'a Ink,
    kept: Vec<Face>,
}

impl<'a> Faces<'a> {
    const KEPT: usize = 256;

    fn new(mesh: &'a Mesh, view: &'a View, ink: &'a Ink) -> Self {
        let none = Face { id: 0, own: [0.0; 3], flat: None, corners: [[0.0; 3]; 3], at: [0.0; 2], share: [[0.0; 2]; 2] };
        Faces { mesh, round: mesh.round.get().map(|r| &r[..]).filter(|r| r.len() == mesh.tris.len()), view, ink, kept: vec![none; Self::KEPT] }
    }

    #[inline(always)]
    fn colour(&mut self, id: u32, x: f32, y: f32, dark: f32) -> u32 {
        let k = id as usize % Self::KEPT;
        if self.kept[k].id != id {
            self.kept[k] = self.face(id);
        }
        let f = &self.kept[k];
        let light = f.flat.unwrap_or_else(|| {
            let d = [x - f.at[0], y - f.at[1]];
            let b = (d[0] * f.share[0][0] + d[1] * f.share[0][1]).clamp(0.0, 1.0);
            let c = (d[0] * f.share[1][0] + d[1] * f.share[1][1]).clamp(0.0, 1.0 - b);
            let n: [f32; 3] = std::array::from_fn(|k| f.corners[0][k] * (1.0 - b - c) + f.corners[1][k] * b + f.corners[2][k] * c);
            let one = 1.0 / dot(n, n).sqrt().max(1e-6);
            lit(n.map(|v| v * one))
        });
        inked(self.ink, f.own, light, dark)
    }

    #[cold]
    fn face(&self, id: u32) -> Face {
        let i = id as usize - 1;
        let v = self.mesh.tris[i].map(|p| self.view.turn(p));
        let own = self.ink.own(self.mesh.colours.get(i).copied().unwrap_or(PLAIN));
        let e = |i: usize| -> [f32; 3] { std::array::from_fn(|k| v[i][k] - v[0][k]) };
        let (a, b) = (e(1), e(2));
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let len = dot(n, n).sqrt();
        // Both sides are lit alike: many files have some triangles the wrong way round.
        let toward = if dot(n, v[0]) > 0.0 { -1.0 } else { 1.0 };
        // (one with no area has no direction: as if it faced the eye)
        let n = if len > 0.0 { n.map(|c| c * toward / len) } else { [0.0, 0.0, -1.0] };
        let mut face = Face { id, own, flat: Some(lit(n)), corners: [n; 3], at: [0.0; 2], share: [[0.0; 2]; 2] };
        let Some(round) = self.round else { return face };
        let corners = crate::round::unpack(&round[i]);
        let p = v.map(|v| self.view.project(v));
        let (b, c) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
        let area = b[0] * c[1] - b[1] * c[0];
        if area.abs() < 1e-6 {
            return face;
        }
        face.corners = corners.map(|c| match c {
            Some(c) => {
                let c = self.view.axes.map(|a| dot(a, c));
                // (the same side of the triangle as is seen)
                if dot(c, n) < 0.0 { c.map(|v| -v) } else { c }
            }
            None => n,
        });
        // (a flat one costs nothing for each pixel)
        if face.corners.iter().all(|c| dot(*c, n) > 0.99999) {
            return face;
        }
        face.at = [p[0][0], p[0][1]];
        face.share = [[c[1] / area, -c[0] / area], [-b[1] / area, b[0] / area]];
        face.flat = None;
        face
    }
}

/// How much light reaches a place: less in a groove and beside something that stands in front of it, a little more on an edge. It is
/// read from the depths around it, two opposite places at a time, so that a slope alone changes nothing.
struct Hollow {
    /// How far to the side and down, how far in the list, and one part in how many pixels that is.
    pairs: [[(isize, isize, isize, f32); 4]; 4],
    w: usize,
    h: usize,
    rim: usize,
    scale: f32,
    /// What is farther in front or behind than this (a part of the distance) has nothing to do with the place.
    deep: f32,
}

impl Hollow {
    fn new(w: usize, h: usize, n: usize, scale: f32) -> Hollow {
        let reach = ((w.min(h)) as f32 * 0.024).max(3.0 * n as f32);
        // Sixteen directions, each at a distance of its own: a few that are all as far would show each edge again as a step in the light.
        // A pixel asks four of them and the three beside it the other twelve; the eye takes the mean.
        let pairs = std::array::from_fn(|set| {
            std::array::from_fn(|i| {
                let j = i * 4 + set;
                let far = (reach * ((j as f32 + 0.7) / 16.0).powf(1.2)).max(n as f32);
                let (s, c) = (j as f32 * 2.399_963).sin_cos();
                let (x, y) = ((c * far).round() as isize, (s * far).round() as isize);
                (x, y, y * w as isize + x, 1.0 / ((x * x + y * y) as f32).sqrt().max(1.0))
            })
        });
        Hollow { pairs, w, h, rim: reach.ceil() as usize + 1, scale, deep: 2.5 * reach / scale }
    }

    /// `before`: what the place to the left has found, and at which depth.
    #[inline(always)]
    fn at(&self, depth: &[f32], x: usize, y: usize, before: &mut Option<(f32, f32)>) -> f32 {
        let at = y * self.w + x;
        let here = depth[at];
        let inside = x >= self.rim && y >= self.rim && x + self.rim < self.w && y + self.rim < self.h;
        let mut sum = 0.0;
        for &(dx, dy, step, part) in &self.pairs[(x & 1) | (y & 1) << 1] {
            if !inside {
                let out = |v: usize, d: isize, end: usize| v < d.unsigned_abs() || v + d.unsigned_abs() >= end;
                if out(x, dx, self.w) || out(y, dy, self.h) {
                    continue;
                }
            }
            let (a, b) = (depth[at.wrapping_add_signed(step)], depth[at.wrapping_add_signed(-step)]);
            // (the ground is neither near nor far; and one side alone would make a groove of each slope that ends there)
            if a == NOTHING || b == NOTHING {
                continue;
            }
            // how much nearer than here, in parts of the distance
            let (a, b) = ((a - here) / a, (b - here) / b);
            let far = a.abs().max(b.abs()) / self.deep;
            if far >= 1.0 {
                continue;
            }
            let slant = (a - b) * 0.5 * part * self.scale;
            let bend = (a + b) * part * self.scale / (1.0 + slant * slant);
            // (the small bends between the flat pieces of a round shape are not to be seen)
            sum += (bend.abs() - 0.2).clamp(0.0, 0.9).copysign(bend) * (1.0 - far * far);
        }
        let own = sum * 0.25;
        let sum = match before {
            Some((d, s)) if (*d - here).abs() < self.deep * 0.25 * here => own * 0.4 + *s * 0.6,
            _ => own,
        };
        *before = Some((here, sum));
        if sum > 0.0 { 1.0 - (sum * 1.6).min(0.6) } else { 1.0 - (sum * 0.25).max(-0.12) }
    }
}

/// Draws one triangle into a strip that begins at row `first`.
fn draw(t: &Flat, w: usize, first: usize, depth: &mut [f32], seen: &mut [u32]) {
    let (mut x, mut y, mut near) = (t.x, t.y, t.near);
    let cross = |x: &[i32; 3], y: &[i32; 3]| (x[1] - x[0]) as i64 * (y[2] - y[0]) as i64 - (x[2] - x[0]) as i64 * (y[1] - y[0]) as i64;
    let mut area = cross(&x, &y);
    if area == 0 {
        return;
    }
    if area < 0 {
        x.swap(1, 2);
        y.swap(1, 2);
        near.swap(1, 2);
        area = -area;
    }
    let rows = depth.len() / w;
    let (left, right) = samples(x[0].min(x[1]).min(x[2]), x[0].max(x[1]).max(x[2]), w as i32 - 1);
    let (top, bottom) = samples(y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]), (first + rows) as i32 - 1);
    let top = top.max(first as i32);
    if left > right || top > bottom {
        return;
    }

    // for each edge how far inside a sample is (0 on it), at the first sample and by how much it changes a step right and down
    let (sx, sy) = (left * 16 + 8, top * 16 + 8);
    let edge = |a: usize, b: usize| {
        let (dx, dy) = ((x[b] - x[a]) as i64, (y[b] - y[a]) as i64);
        (dx * (sy - y[a]) as i64 - dy * (sx - x[a]) as i64, -dy * 16, dx * 16)
    };
    let mut e = [edge(1, 2), edge(2, 0), edge(0, 1)];
    let one = 1.0 / area as f64;
    let (k1, k2) = ((near[1] - near[0]) as f64 * one, (near[2] - near[0]) as f64 * one);
    let from = near[0] as f64;
    let (left, wide) = (left as usize, (right - left) as usize);

    if wide < 6 {
        // a small one, as nearly all are in a scan: asking each sample is quicker than working out where each row begins
        let (k1, k2, from) = (k1 as f32, k2 as f32, near[0]);
        for r in top as usize..=bottom as usize {
            let row = (r - first) * w + left;
            let (mut a, mut b, mut c) = (e[0].0, e[1].0, e[2].0);
            for (d, px) in depth[row..=row + wide].iter_mut().zip(&mut seen[row..=row + wide]) {
                if (a | b | c) >= 0 {
                    let z = from + b as f32 * k1 + c as f32 * k2;
                    if z > *d {
                        (*d, *px) = (z, t.id + 1);
                    }
                }
                (a, b, c) = (a + e[0].1, b + e[1].1, c + e[2].1);
            }
            e.iter_mut().for_each(|(at, _, down)| *at += *down);
        }
        return;
    }
    let step = (e[1].1 as f64 * k1 + e[2].1 as f64 * k2) as f32;
    for r in top as usize..=bottom as usize {
        // where the row enters and leaves the triangle
        let (mut a, mut b) = (0i64, wide as i64);
        for (at, across, _) in &e {
            match across.signum() {
                1 if *at < 0 => a = a.max((-*at + *across - 1) / *across),
                -1 => b = b.min(if *at < 0 { -1 } else { *at / -*across }),
                0 if *at < 0 => b = -1,
                _ => {}
            }
        }
        if a <= b {
            let z0 = (from + (e[1].0 + e[1].1 * a) as f64 * k1 + (e[2].0 + e[2].1 * a) as f64 * k2) as f32;
            let row = (r - first) * w + left;
            let span = row + a as usize..row + b as usize + 1;
            for (i, (d, c)) in depth[span.clone()].iter_mut().zip(&mut seen[span]).enumerate() {
                let z = z0 + step * i as f32;
                let nearer = z > *d;
                *d = if nearer { z } else { *d };
                *c = if nearer { t.id + 1 } else { *c };
            }
        }
        e.iter_mut().for_each(|(at, _, down)| *at += *down);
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
