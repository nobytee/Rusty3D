//! Smoke, fire and clouds: a grid that says how much of it there is, looked through. How much light comes to each place is found out once,
//! when the file is read; so it takes no more time while the cloud is turned.

use rayon::prelude::*;

use crate::near::Near;
use crate::raster::{Quality, View};
use crate::space::V;
use crate::vdb::{Cell, Grid, Leaf, Map};
use crate::{Error, Up, going};

/// The most cells of a grid. Of a larger one 2 x 2 x 2 places, or 4 x 4 x 4, become one.
const CELLS: usize = 48_000_000;
/// The side of a block that is known to be empty or not.
const BLOCK: usize = 8;

/// Which places of the file each cell has.
pub struct Lattice {
    /// The first place, at the edge of a leaf.
    low: Cell,
    shift: u32,
    /// With one empty cell on every side: nobody has to look whether a neighbour is there.
    n: [usize; 3],
}

impl Lattice {
    pub fn over([low, high]: [Cell; 2]) -> Lattice {
        let mut shift = 0;
        loop {
            // (as many places as a leaf has, or as a cell when that is more: so each leaf is in one layer)
            let step = 8i64 << 3u32.max(shift).saturating_sub(3);
            let from = low.map(|v| (v as i64).div_euclid(step) * step);
            let n: [usize; 3] = std::array::from_fn(|k| ((high[k] as i64 - from[k]) as usize).div_ceil(1 << shift) + 2);
            if n.iter().try_fold(1usize, |a, v| a.checked_mul(*v)).is_some_and(|n| n <= CELLS) {
                return Lattice { low: from.map(|v| v as i32), shift, n };
            }
            shift += 1;
        }
    }

    pub fn cells(&self) -> usize {
        self.n.iter().product()
    }
}

/// A grid of numbers; 0 to 255 for how much there is, by its root: thin smoke needs the finer steps.
struct Level {
    n: [usize; 3],
    smoke: Vec<u8>,
    /// Empty: there is none.
    fire: Vec<u8>,
    /// For each block whether there is anything in it or right beside it.
    full: Vec<bool>,
    blocks: [usize; 3],
}

pub struct Fog {
    /// The second one has half as many cells along each side, for while it turns.
    levels: Vec<Level>,
    light: Light,
    /// From a place in the scene to the cell of the first level: rows, and what is added.
    to: [[f32; 3]; 3],
    add: [f64; 3],
    /// How much of the light a full cell keeps, for each unit of length in the scene.
    thick: f32,
    /// The length of a cell in the scene.
    cell: f32,
    /// The longest side.
    side: f32,
    hot: bool,
}

/// How much light comes to a place: straight from the lamp, and from all around. One for each 4 x 4 x 4 cells.
struct Light {
    n: [usize; 3],
    each: Vec<[u8; 2]>,
}

const COARSE: usize = 4;

impl Fog {
    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &[u8], smoke: Option<&Grid>, fire: Option<&Grid>, hot: bool, on: Lattice, map: Map, up: Up, near: &Near) -> Result<Fog, Error> {
        let smoke = smoke.map_or_else(|| Ok(vec![0; if fire.is_some() { on.cells() } else { 0 }]), |g| filled(d, g, &on, near))?;
        let fire = fire.map_or(Ok(Vec::new()), |g| filled(d, g, &on, near))?;
        let first = Level::new(on.n, smoke, fire);
        near.go_on()?;
        let second = first.half();
        near.go_on()?;
        // the other way round: from the scene to the grid
        let a = map.axes;
        let cross = |p: [f64; 3], q: [f64; 3]| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
        let rows = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
        let all: f64 = (0..3).map(|k| a[0][k] * rows[0][k]).sum();
        if !(all.abs() > 0.0 && all.is_finite()) {
            return Err(Error::Unsupported);
        }
        let wide = (1u64 << on.shift) as f64;
        let rows = rows.map(|r| r.map(|v| v / all / wide));
        let add = std::array::from_fn(|k| {
            let start: f64 = (0..3).map(|i| rows[k][i] * map.start[i]).sum();
            // (the middle of the places that are one cell, and the empty cell in front)
            1.0 - start - (on.low[k] as f64 + (wide - 1.0) / 2.0) / wide
        });
        let long = |v: [f64; 3]| v.iter().map(|v| v * v).sum::<f64>().sqrt() * wide;
        let sizes: [f64; 3] = std::array::from_fn(|k| long(a[k]));
        let side = (0..3).map(|k| sizes[k] * (on.n[k] - 2) as f64).fold(0.0, f64::max);
        // (one that is flat as paper has cells a thousand times as wide as they are thick: a ray has no end of steps through these)
        let thin = sizes.iter().fold(f64::INFINITY, |a, b| a.min(*b));
        let cell = thin.max(side / 1000.0);
        if !(1e-30..1e30).contains(&side) || thin < side * 1e-7 {
            return Err(Error::Unsupported);
        }
        // (what the numbers in the file mean differs from program to program: here the thickest of it lets nothing through on a small
        // part of the way)
        let thick = (36.0 / side) as f32;
        // the lamp: from above, from the left and a little from the front
        let lamp = match up {
            Up::Z => [-0.45f64, -0.5, 0.75],
            Up::Y => [-0.45, 0.75, 0.5],
        };
        let sky = match up {
            Up::Z => [[0.0f64, 0.0, 1.0], [0.8, 0.3, 0.5], [-0.3, 0.8, 0.5], [0.3, -0.8, 0.5], [-0.8, -0.3, 0.5], [0.0, 0.0, -1.0]],
            Up::Y => [[0.0, 1.0, 0.0], [0.8, 0.5, 0.3], [-0.3, 0.5, 0.8], [0.3, 0.5, -0.8], [-0.8, 0.5, -0.3], [0.0, -1.0, 0.0]],
        };
        let along = |way: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| (0..3).map(|i| rows[k][i] * way[i]).sum()) };
        let light = Light::new(&first, along(lamp), sky.map(along), thick);
        near.go_on()?;
        Ok(Fog { levels: vec![first, second], light, to: rows.map(|r| r.map(|v| v as f32)), add, thick, cell: cell as f32, side: side as f32, hot })
    }
}

/// How much there is in each cell.
fn filled(d: &[u8], g: &Grid, on: &Lattice, near: &Near) -> Result<Vec<u8>, Error> {
    let cancel = near.cancel;
    // The largest number: that of some leaves from everywhere. (To look at all of them first would be to read the file twice.)
    let step = (g.leaves.len() / 4096).max(1);
    let some: Vec<&Leaf> = g.leaves.iter().step_by(step).collect();
    let mut tops: Vec<f32> = some
        .par_chunks(64)
        .flat_map_iter(|leaves| {
            let mut tops = Vec::with_capacity(leaves.len());
            g.each_leaf(d, leaves, |_, v| tops.push(v.iter().copied().filter(|v| v.is_finite()).fold(0.0, f32::max)));
            tops
        })
        .chain(g.tiles.par_iter().filter(|t| t.value.is_finite()).map(|t| t.value))
        .collect();
    near.go_on()?;
    tops.sort_unstable_by(f32::total_cmp);
    // (a single place that is a thousand times as thick as all others does not make them invisible)
    let top = tops.get(tops.len().saturating_sub(1 + tops.len() / 200)).copied().unwrap_or(0.0).max(1e-30);
    let one = 1.0 / top;
    let [nx, ny, nz] = on.n;
    let shift = on.shift;
    // Layers as deep as a leaf: each leaf is in one, so each thread has its own.
    let deep = (8usize >> shift).max(1);
    let layers = (nx - 2).div_ceil(deep);
    let mut lists: Vec<Vec<&Leaf>> = vec![Vec::new(); layers];
    let at = |v: i32, k: usize| (v as i64 - on.low[k] as i64) >> shift;
    for leaf in &g.leaves {
        if let Some(l) = usize::try_from(at(leaf.at[0], 0)).ok().and_then(|x| lists.get_mut(x / deep)) {
            l.push(leaf);
        }
    }
    let share = 1.0 / (1u64 << (3 * shift)) as f32;
    let mut out = vec![0u8; on.cells()];
    out[ny * nz..][..(nx - 2) * ny * nz].par_chunks_mut(deep * ny * nz).zip(&lists).enumerate().with_max_len(1).try_for_each_init(Vec::new, |sums: &mut Vec<f32>, (l, (out, leaves))| {
        going(cancel)?;
        let first = (l * deep) as i64;
        let inside = |v: i64, n: usize| (0..n as i64 - 2).contains(&v);
        let code = |v: f32| ((v * one).clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8;
        if shift == 0 {
            for t in &g.tiles {
                each_run(t.at, t.side, on, first, deep, |from, n, _| out[from..from + n].fill(code(t.value)));
            }
            g.each_leaf(d, leaves, |leaf, v| {
                let c: [i64; 3] = std::array::from_fn(|k| at(leaf.at[k], k));
                for x in 0..8usize {
                    for y in 0..8usize {
                        let (px, py) = (c[0] - first + x as i64, c[1] + y as i64);
                        if !(inside(py, ny) && (0..deep as i64).contains(&px)) || (px as usize + 1) * ny * nz > out.len() {
                            continue;
                        }
                        let row = &mut out[(px as usize * ny + py as usize + 1) * nz..][..nz];
                        for z in 0..8usize {
                            let i = x << 6 | y << 3 | z;
                            let pz = c[2] + z as i64;
                            if leaf.mask[i / 64] >> (i % 64) & 1 == 1 && inside(pz, nz) {
                                row[pz as usize + 1] = code(v[i]);
                            }
                        }
                    }
                }
            });
            return Ok(());
        }
        sums.clear();
        sums.resize(out.len(), 0.0);
        for t in &g.tiles {
            each_run(t.at, t.side, on, first, deep, |from, n, part| sums[from..from + n].iter_mut().for_each(|s| *s += t.value * part));
        }
        g.each_leaf(d, leaves, |leaf, v| {
            for (i, v) in v.iter().enumerate().filter(|(i, v)| leaf.mask[i / 64] >> (i % 64) & 1 == 1 && v.is_finite()) {
                let c = [i >> 6, i >> 3 & 7, i & 7];
                let c: [i64; 3] = std::array::from_fn(|k| at(leaf.at[k] + c[k] as i32, k));
                if inside(c[1], ny) && inside(c[2], nz) {
                    let i = (((c[0] - first) as usize * ny) + c[1] as usize + 1) * nz + c[2] as usize + 1;
                    if let Some(s) = sums.get_mut(i) {
                        *s += v * share;
                    }
                }
            }
        });
        out.iter_mut().zip(sums.iter()).filter(|(_, s)| **s > 0.0).for_each(|(o, s)| *o = code(*s));
        Ok::<_, Error>(())
    })?;
    Ok(out)
}

/// The rows of cells of a box of places in one layer: where each begins, how long it is, and which part of a cell the box fills.
fn each_run(at: Cell, side: i32, on: &Lattice, first: i64, deep: usize, mut each: impl FnMut(usize, usize, f32)) {
    let wide = 1i64 << on.shift;
    let range = |k: usize, low: i64, high: i64| {
        let from = at[k] as i64 - on.low[k] as i64;
        ((from.div_euclid(wide)).max(low), ((from + side as i64 + wide - 1).div_euclid(wide)).min(high))
    };
    let part = (side as f32 / wide as f32).min(1.0).powi(3);
    let [_, ny, nz] = on.n;
    let (x, y, z) = (range(0, first, first + deep as i64), range(1, 0, ny as i64 - 2), range(2, 0, nz as i64 - 2));
    if z.0 >= z.1 {
        return;
    }
    for x in x.0..x.1.min(on.n[0] as i64 - 2) {
        for y in y.0..y.1 {
            each((((x - first) as usize * ny) + y as usize + 1) * nz + z.0 as usize + 1, (z.1 - z.0) as usize, part);
        }
    }
}

impl Level {
    fn new(n: [usize; 3], smoke: Vec<u8>, fire: Vec<u8>) -> Level {
        let blocks = n.map(|n| n.div_ceil(BLOCK));
        let [bx, by, bz] = blocks;
        let own: Vec<bool> = (0..bx * by * bz)
            .into_par_iter()
            .map(|b| {
                let c = [b / bz / by, b / bz % by, b % bz].map(|c| c * BLOCK);
                let ends: [usize; 3] = std::array::from_fn(|k| (c[k] + BLOCK).min(n[k]));
                (c[0]..ends[0]).any(|x| {
                    (c[1]..ends[1]).any(|y| {
                        let row = (x * n[1] + y) * n[2];
                        [&smoke, &fire].iter().filter(|g| !g.is_empty()).any(|g| g[row + c[2]..row + ends[2]].iter().any(|v| *v > 0))
                    })
                })
            })
            .collect();
        let near = |v: usize, n: usize| v.saturating_sub(1)..(v + 2).min(n);
        let full = (0..own.len()).into_par_iter().map(|b| near(b / bz / by, bx).any(|x| near(b / bz % by, by).any(|y| near(b % bz, bz).any(|z| own[(x * by + y) * bz + z])))).collect();
        Level { n, smoke, fire, full, blocks }
    }

    /// Cells twice as wide.
    fn half(&self) -> Level {
        let [nx, ny, nz] = self.n;
        // (the empty ones at the edge stay what they are)
        let n = self.n.map(|n| (n - 2).div_ceil(2) + 2);
        let made = |from: &Vec<u8>| {
            let mut out = vec![0u8; if from.is_empty() { 0 } else { n[0] * n[1] * n[2] }];
            if from.is_empty() {
                return out;
            }
            out.par_chunks_mut(n[1] * n[2]).enumerate().filter(|(x, _)| (1..n[0] - 1).contains(x)).for_each(|(x, out)| {
                for y in 1..n[1] - 1 {
                    let rows = [0, 1, 2, 3].map(|k| ((x * 2 - 1 + (k >> 1)).min(nx - 1) * ny + (y * 2 - 1 + (k & 1)).min(ny - 1)) * nz);
                    for (z, out) in out[y * n[2]..][..n[2]].iter_mut().enumerate().take(n[2] - 1).skip(1) {
                        let (a, b) = (z * 2 - 1, (z * 2).min(nz - 1));
                        *out = (rows.iter().map(|r| from[r + a] as u32 + from[r + b] as u32).sum::<u32>() / 8) as u8;
                    }
                }
            });
            out
        };
        Level::new(n, made(&self.smoke), made(&self.fire))
    }
}

impl Light {
    /// `lamp`, `sky`: ways to the light, in cells for each unit of length.
    fn new(level: &Level, lamp: [f64; 3], sky: [[f64; 3]; 6], thick: f32) -> Light {
        let n = level.n.map(|n| n.div_ceil(COARSE) + 1);
        // how much there is around each of the coarse places
        let mut there = vec![0f32; n[0] * n[1] * n[2]];
        there.par_chunks_mut(n[1] * n[2]).enumerate().for_each(|(x, out)| {
            for (i, out) in out.iter_mut().enumerate() {
                let c = [x, i / n[2], i % n[2]].map(|c| c * COARSE);
                let mut sum = 0u32;
                let ends: [usize; 3] = std::array::from_fn(|k| (c[k] + COARSE / 2).min(level.n[k]));
                for x in c[0].saturating_sub(COARSE / 2)..ends[0] {
                    for y in c[1].saturating_sub(COARSE / 2)..ends[1] {
                        let row = (x * level.n[1] + y) * level.n[2];
                        let (from, to) = (c[2].saturating_sub(COARSE / 2), ends[2]);
                        if from < to {
                            sum += level.smoke[row + from..row + to].iter().map(|v| (*v as u32).pow(2)).sum::<u32>();
                        }
                    }
                }
                *out = sum as f32 / (COARSE.pow(3) as f32 * 65_025.0);
            }
        });
        // (light that is scattered comes farther than what goes straight)
        let all: Vec<Vec<f32>> = std::iter::once((lamp, 0.55)).chain(sky.map(|s| (s, 0.3))).collect::<Vec<_>>().into_par_iter().map(|(way, part)| swept(&there, n, way, thick * part)).collect();
        let each = (0..there.len())
            .into_par_iter()
            .map(|i| {
                let sky: f32 = all[1..].iter().zip([0.3, 0.16, 0.16, 0.16, 0.16, 0.06]).map(|(s, part)| s[i] * part).sum();
                [(all[0][i] * 255.0) as u8, (sky * 255.0) as u8]
            })
            .collect();
        Light { n, each }
    }

    /// The light at a cell of the first level.
    #[inline(always)]
    fn at(&self, p: [f32; 3]) -> [f32; 2] {
        let p = p.map(|v| (v * (1.0 / COARSE as f32)).max(0.0));
        let i: [usize; 3] = std::array::from_fn(|k| (p[k] as usize).min(self.n[k] - 2));
        let f: [f32; 3] = std::array::from_fn(|k| p[k] - i[k] as f32);
        let row = (i[0] * self.n[1] + i[1]) * self.n[2] + i[2];
        let line = |at: usize| {
            let (a, b) = (self.each[at], self.each[at + 1]);
            [0, 1].map(|k| a[k] as f32 + (b[k] as f32 - a[k] as f32) * f[2])
        };
        let mix = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let next = self.n[1] * self.n[2];
        mix(mix(line(row), line(row + self.n[2]), f[1]), mix(line(row + next), line(row + next + self.n[2]), f[1]), f[0])
    }
}

/// How much light is left at each place when it comes from one side: layer by layer, each from the one before it.
fn swept(there: &[f32], n: [usize; 3], way: [f64; 3], thick: f32) -> Vec<f32> {
    // the axis that it goes along most, in coarse cells
    let k = (0..3).fold(0, |a, b| if way[b].abs() > way[a].abs() { b } else { a });
    let (a, b) = ((k + 1) % 3, (k + 2) % 3);
    let one = 1.0 / way[k].abs();
    let (da, db) = ((way[a] * one) as f32, (way[b] * one) as f32);
    // (the length of the way from one layer to the next, in the scene)
    let long = one as f32 * COARSE as f32;
    let step = [n[1] * n[2], n[2], 1];
    let mut out = vec![1f32; there.len()];
    let (na, nb) = (n[a], n[b]);
    let (mut before, mut now) = (vec![1f32; na * nb], vec![1f32; na * nb]);
    for i in 0..n[k] {
        let layer = if way[k] > 0.0 { n[k] - 1 - i } else { i };
        let base = layer * step[k];
        for ia in 0..na {
            for ib in 0..nb {
                // where it came through the layer before
                let (x, y) = ((ia as f32 + da).clamp(0.0, (na - 1) as f32), (ib as f32 + db).clamp(0.0, (nb - 1) as f32));
                let (xi, yi) = ((x as usize).min(na.max(2) - 2), (y as usize).min(nb.max(2) - 2));
                let (fx, fy) = (x - xi as f32, y - yi as f32);
                let row = &before[xi * nb + yi..];
                let next = row.get(nb..).unwrap_or(row);
                let get = |r: &[f32], j: usize| r.get(j).copied().unwrap_or(1.0);
                let p = get(row, 0) + (get(row, 1) - get(row, 0)) * fy;
                let q = get(next, 0) + (get(next, 1) - get(next, 0)) * fy;
                let at = base + ia * step[a] + ib * step[b];
                let tau = there[at] * thick * long;
                // (e^-x, as near as light needs it)
                let left = 1.0 / (1.0 + tau * (1.0 + tau * (0.5 + tau * 0.1666)));
                let come = (p + (q - p) * fx) * left;
                now[ia * nb + ib] = come;
                out[at] = come;
            }
        }
        std::mem::swap(&mut before, &mut now);
    }
    out
}

/// The parts of light a picture has, as a screen shows them.
fn shown(v: f32) -> f32 {
    // (soft at the bright end)
    let v = v.max(0.0);
    (v * 1.25 / (1.0 + v * 0.25)).min(1.0).sqrt() * 255.0
}

impl Fog {
    pub fn draw(&self, view: &View, (w, h): (usize, usize), quality: Quality, go: &(impl Fn() -> bool + Sync)) -> Option<Vec<u8>> {
        // (smoke is soft: while it turns, a quarter of the pixels and cells twice as wide are enough)
        let fast = quality == Quality::Fast;
        // (and where a cell is many pixels wide there is nothing between them that half as many would not show)
        let cell = self.cell * if fast { 2.0 } else { 1.0 } * view.scale / view.away.max(1e-9);
        let mut small = if fast { 2 } else { 1 } + (cell > if fast { 7.0 } else { 3.5 }) as usize;
        while (w / small) * (h / small) > if fast { 400_000 } else { 2_400_000 } {
            small += 1;
        }
        let level = &self.levels[fast as usize];
        let wide = if fast { 2.0 } else { 1.0 };
        let look = Look::new(self, level, wide);
        let (sw, sh) = (w.div_ceil(small), h.div_ceil(small));
        // the eye and the way of a pixel, in cells of the first level
        let turn = |v: V| -> V { std::array::from_fn(|k| (0..3).map(|i| self.to[k][i] * v[i]).sum()) };
        let mid: V = std::array::from_fn(|k| ((0..3).map(|i| self.to[k][i] as f64 * view.mid[i] as f64).sum::<f64>() + self.add[k]) as f32);
        let [right, up, ahead] = view.axes.map(turn);
        let eye: V = std::array::from_fn(|k| mid[k] - ahead[k] * view.away);
        let one = 1.0 / view.scale;
        let mut pixels = vec![[0u8; 4]; sw * sh];
        pixels.par_chunks_mut(sw * 4).with_max_len(1).enumerate().for_each(|(r, rows)| {
            if !go() {
                return;
            }
            for (i, out) in rows.iter_mut().enumerate() {
                let (x, y) = (i % sw, r * 4 + i / sw);
                let px = ((x * small) as f32 + small as f32 * 0.5 - view.centre[0]) * one;
                let py = ((y * small) as f32 + small as f32 * 0.5 - view.centre[1]) * one;
                let way: V = std::array::from_fn(|k| ahead[k] + right[k] * px - up[k] * py);
                // (the length of the way in the scene: its three parts there are at right angles)
                let long = (1.0 + px * px + py * py).sqrt();
                // each ray begins at another part of a step: what would be rings becomes a fine grain
                let late = ((x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77)).wrapping_mul(0xC2B2_AE3D) >> 24;
                *out = look.along(eye, way.map(|v| v / long), late as f32 / 256.0);
            }
        });
        if !go() {
            return None;
        }
        let mut data = vec![0u8; w * h * 4];
        if small == 1 {
            data.par_chunks_mut(w * 4).zip(pixels.par_chunks(sw)).for_each(|(to, from)| to.chunks_exact_mut(4).zip(from).for_each(|(to, from)| to.copy_from_slice(from)));
            return Some(data);
        }
        // between the pixels of the small picture, by how much of each there is
        data.par_chunks_mut(w * 4).with_min_len(8).enumerate().for_each(|(y, out)| {
            let place = |v: usize, n: usize| {
                let v = ((v as f32 + 0.5) / small as f32 - 0.5).clamp(0.0, (n - 1) as f32);
                let i = (v as usize).min(n.saturating_sub(2));
                (i, (i + 1).min(n - 1), v - i as f32)
            };
            let (a, b, fy) = place(y, sh);
            let (above, below) = (&pixels[a * sw..][..sw], &pixels[b * sw..][..sw]);
            for (x, out) in out.chunks_exact_mut(4).enumerate() {
                let (l, r, fx) = place(x, sw);
                let four = [above[l], above[r], below[l], below[r]];
                if four.iter().all(|p| p[3] == 0) {
                    continue;
                }
                let parts = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
                let mut sum = [0f32; 4];
                for (p, part) in four.iter().zip(parts) {
                    let solid = p[3] as f32 * part;
                    (0..3).for_each(|k| sum[k] += p[k] as f32 * solid);
                    sum[3] += solid;
                }
                let one = 1.0 / sum[3].max(1e-6);
                (0..3).for_each(|k| out[k] = (sum[k] * one + 0.5) as u8);
                out[3] = (sum[3] + 0.5) as u8;
            }
        });
        Some(data)
    }
}

/// What a ray needs, worked out once for a picture.
struct Look<'a> {
    level: &'a Level,
    light: &'a Light,
    /// How long a step is, in the scene.
    step: f32,
    /// Cells of the first level in one of this level.
    wide: f32,
    /// For each of 256 amounts how much of what is behind a step of it covers.
    covers: [f32; 256],
    /// The light a step of fire gives.
    burns: [V; 256],
}

impl<'a> Look<'a> {
    fn new(fog: &'a Fog, level: &'a Level, wide: f32) -> Look<'a> {
        // (a grid of few cells has pixels far smaller than these: finer steps, or its edges are grain)
        let step = (fog.cell * wide).min(fog.side * wide / 250.0);
        // (the numbers are roots: see `Level`)
        let there = |i: usize| (i as f32 / 255.0).powi(2);
        let covers = std::array::from_fn(|i| 1.0 - (-there(i) * fog.thick * step).exp());
        let burns = std::array::from_fn(|i| {
            // (of a temperature only the upper part glows)
            let v = if fog.hot { ((there(i) - 0.3) / 0.7).max(0.0) } else { there(i) };
            let much = v * step * fog.thick * 0.55;
            // from a dark red over orange to a light yellow
            [much * (0.6 + v * 1.4), much * (0.12 + v * 0.95), much * (0.015 + v * v * 0.55)]
        });
        Look { level, light: &fog.light, step, wide, covers, burns }
    }

    /// The colour of a ray, in cells of the first level: `way` for each unit of length.
    fn along(&self, eye: V, way: V, late: f32) -> [u8; 4] {
        let level = self.level;
        // to this level: its first cell in use is where the first two of the first level are
        let own = |v: f32| if self.wide > 1.0 { v * 0.5 + 0.25 } else { v };
        let (from, by) = (eye.map(own), way.map(|v| v / self.wide));
        // through the box
        let (mut t, mut end) = (0f32, f32::INFINITY);
        for k in 0..3 {
            let (low, high) = (0.01, level.n[k] as f32 - 1.01);
            if by[k].abs() < 1e-12 {
                if from[k] < low || from[k] > high {
                    return [0; 4];
                }
                continue;
            }
            let (a, b) = ((low - from[k]) / by[k], (high - from[k]) / by[k]);
            t = t.max(a.min(b));
            end = end.min(a.max(b));
        }
        let back = by.map(|v| if v.abs() < 1e-12 { f32::INFINITY } else { 1.0 / v });
        // (counted from where it comes in: from an eye that is far away a step would be too small to change the number)
        let (eye, from): (V, V) = (std::array::from_fn(|k| eye[k] + way[k] * t), std::array::from_fn(|k| from[k] + by[k] * t));
        end -= t;
        if !end.is_finite() {
            return [0; 4];
        }
        t = late * self.step;
        let (mut left, mut sum) = (1f32, [0f32; 3]);
        let next = [level.n[1] * level.n[2], level.n[2]];
        let fire = !level.fire.is_empty();
        // (the light has far larger cells than the smoke: it is looked up at every second step)
        let (mut lit, mut old) = ([0f32; 2], true);
        while t < end {
            let p: V = std::array::from_fn(|k| from[k] + by[k] * t);
            let i: [usize; 3] = std::array::from_fn(|k| (p[k].max(0.0) as usize).min(level.n[k] - 2));
            let b = i.map(|v| v / BLOCK);
            if !level.full[(b[0] * level.blocks[1] + b[1]) * level.blocks[2] + b[2]] {
                // to the end of the empty block, in whole steps
                let mut out = f32::INFINITY;
                for k in 0..3 {
                    let wall = if by[k] > 0.0 { (b[k] + 1) * BLOCK } else { b[k] * BLOCK } as f32;
                    let way = (wall - from[k]) * back[k];
                    if way.is_finite() {
                        out = out.min(way);
                    }
                }
                t += (((out - t) / self.step).ceil()).max(1.0) * self.step;
                continue;
            }
            let f: V = std::array::from_fn(|k| p[k] - i[k] as f32);
            let row = i[0] * next[0] + i[1] * next[1] + i[2];
            let much = |g: &[u8]| {
                let line = |at: usize| {
                    let two = &g[at..at + 2];
                    two[0] as f32 + (two[1] as f32 - two[0] as f32) * f[2]
                };
                let (a, b) = (line(row), line(row + next[1]));
                let (c, d) = (line(row + next[0]), line(row + next[0] + next[1]));
                let (a, c) = (a + (b - a) * f[1], c + (d - c) * f[1]);
                a + (c - a) * f[0]
            };
            t += self.step;
            let smoke = much(&level.smoke);
            if fire {
                let glow = self.burns[much(&level.fire) as usize & 255];
                (0..3).for_each(|k| sum[k] += glow[k] * left);
            }
            if smoke < 1.0 {
                old = true;
                continue;
            }
            let part = self.covers[smoke as usize & 255] * left;
            if old {
                lit = self.light.at(std::array::from_fn(|k| eye[k] + way[k] * t));
            }
            old = !old;
            let [lamp, sky] = lit;
            let (lamp, sky) = (lamp * (0.62 / 255.0), sky * (0.3 / 255.0));
            // (the lamp is a little warm, the sky a little blue)
            sum[0] += part * (lamp + sky * 0.9);
            sum[1] += part * (lamp * 0.97 + sky * 0.97);
            sum[2] += part * (lamp * 0.92 + sky * 1.1);
            left -= part;
            if left < 0.012 {
                left = 0.0;
                break;
            }
        }
        // (fire is seen where nothing is in front of the ground too)
        let solid = (1.0 - left).max(sum.iter().fold(0.0, |a, v| f32::max(a, *v)).min(1.0));
        if solid < 0.003 {
            return [0; 4];
        }
        let [r, g, b] = sum.map(|v| shown(v / solid) as u8);
        [b, g, r, (solid * 255.0 + 0.5) as u8]
    }
}
