//! A body as a modelling program keeps it, faces of any number of corners over shared points, and what such a program does to it before
//! it is seen: the mirrored half, the rows of copies, the smoothing of a coarse cage.

use std::collections::HashMap;

use crate::Error;
use crate::near::Near;
use crate::paint::mixed;
use crate::space::{Place, V, both, put, undone};

/// No step below makes more faces of one body than this.
const MOST: usize = 1 << 20;

#[derive(Clone, Default)]
pub struct Shape {
    pub points: Vec<V>,
    /// The points of all faces, one face after the other.
    pub corners: Vec<u32>,
    /// Where each face ends in `corners`.
    pub ends: Vec<u32>,
    /// One for each face; empty: all have the first.
    pub materials: Vec<u16>,
    /// One for each corner, or none at all.
    pub uv: Vec<[f32; 2]>,
    pub colours: Vec<u32>,
    /// Edges that stay sharp when the body is smoothed, by their points (the smaller first), and for how many steps.
    pub sharp: HashMap<(u32, u32), f32>,
}

fn edge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn mean<const N: usize>(all: impl Iterator<Item = [f32; N]>) -> [f32; N] {
    let (mut sum, mut n) = ([0.0; N], 0.0f32);
    for v in all {
        (0..N).for_each(|k| sum[k] += v[k]);
        n += 1.0;
    }
    sum.map(|v| v / n.max(1.0))
}

fn between<const N: usize>(a: [f32; N], b: [f32; N], t: f32) -> [f32; N] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

impl Shape {
    /// The corners of a face, as places in `corners`.
    pub fn face(&self, i: usize) -> std::ops::Range<usize> {
        let from = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        from..self.ends[i] as usize
    }

    /// Whether every number in it leads somewhere. (What a file says is not to be trusted; the steps below do.)
    pub fn sound(&self) -> bool {
        let n = self.corners.len();
        self.ends.windows(2).all(|w| w[0] <= w[1])
            && self.ends.last().is_none_or(|e| *e as usize == n)
            && self.corners.iter().all(|c| (*c as usize) < self.points.len())
            && [self.uv.len(), self.colours.len()].iter().all(|l| *l == 0 || *l == n)
            && (self.materials.is_empty() || self.materials.len() == self.ends.len())
    }

    fn material(&self, face: usize) -> u16 {
        self.materials.get(face).copied().unwrap_or(0)
    }

    /// A second one on the other side of a plane, grown together where they meet. `to`: from the body to where the plane stands
    /// through the middle.
    pub fn mirrored(&mut self, axis: usize, to: Option<&Place>, grow_together: Option<f32>) {
        if self.ends.len() * 2 > MOST {
            return;
        }
        let back = to.and_then(undone);
        let over = |p: V| {
            let mut q = to.filter(|_| back.is_some()).map_or(p, |t| put(t, p));
            q[axis] = -q[axis];
            back.as_ref().map_or(q, |b| put(b, q))
        };
        let other: Vec<u32> = (0..self.points.len())
            .map(|i| {
                let (p, q) = (self.points[i], over(self.points[i]));
                let far = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>().sqrt();
                if grow_together.is_some_and(|t| far <= t) {
                    self.points[i] = between(p, q, 0.5);
                    return i as u32;
                }
                self.points.push(q);
                self.points.len() as u32 - 1
            })
            .collect();
        let sharp: Vec<_> = self.sharp.iter().map(|((a, b), s)| (edge(other[*a as usize], other[*b as usize]), *s)).collect();
        self.sharp.extend(sharp);
        for f in 0..self.ends.len() {
            // (the other way round: it still looks outwards)
            for c in self.face(f).rev() {
                self.corners.push(other[self.corners[c] as usize]);
                if !self.uv.is_empty() {
                    self.uv.push(self.uv[c]);
                }
                if !self.colours.is_empty() {
                    self.colours.push(self.colours[c]);
                }
            }
            self.ends.push(self.corners.len() as u32);
        }
        self.materials.extend_from_within(..);
    }

    /// `n` of them in all, each by one more `step` from the first.
    pub fn repeated(&mut self, n: usize, step: &Place) {
        let one = self.clone();
        let mut at = *step;
        for _ in 1..n.min(MOST / one.ends.len().max(1)) {
            let (point, corner) = (self.points.len() as u32, self.corners.len() as u32);
            self.points.extend(one.points.iter().map(|p| put(&at, *p)));
            self.corners.extend(one.corners.iter().map(|c| c + point));
            self.ends.extend(one.ends.iter().map(|e| e + corner));
            self.materials.extend_from_slice(&one.materials);
            self.uv.extend_from_slice(&one.uv);
            self.colours.extend_from_slice(&one.colours);
            self.sharp.extend(one.sharp.iter().map(|((a, b), s)| ((a + point, b + point), *s)));
            at = both(&at, step);
        }
    }

    pub fn size(&self) -> V {
        std::array::from_fn(|k| {
            let (least, most) = self.points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| (a.min(p[k]), b.max(p[k])));
            (most - least).max(0.0)
        })
    }

    /// Smoothed after Catmull and Clark `steps` times: each face becomes as many as it has corners. (`round` off: only cut, not
    /// smoothed.)
    pub fn smoothed(mut self, steps: usize, round: bool, near: &Near) -> Result<Shape, Error> {
        for _ in 0..steps {
            near.go_on()?;
            if self.corners.len() > MOST {
                break;
            }
            self = self.smoothed_once(round);
        }
        Ok(self)
    }

    fn smoothed_once(self, round: bool) -> Shape {
        #[derive(Clone)]
        struct Edge {
            ends: (u32, u32),
            faces: u32,
            middles: V,
        }
        let faces = self.ends.len();
        let middles: Vec<V> = (0..faces).map(|f| mean(self.face(f).map(|c| self.points[self.corners[c] as usize]))).collect();
        let mut known: HashMap<(u32, u32), u32> = HashMap::with_capacity(self.corners.len());
        let mut edges: Vec<Edge> = Vec::with_capacity(self.corners.len());
        // (the edge from each corner to the next)
        let mut of = vec![0u32; self.corners.len()];
        for f in 0..faces {
            let r = self.face(f);
            for c in r.clone() {
                let next = if c + 1 == r.end { r.start } else { c + 1 };
                let ends = edge(self.corners[c], self.corners[next]);
                let i = *known.entry(ends).or_insert_with(|| {
                    edges.push(Edge { ends, faces: 0, middles: [0.0; 3] });
                    edges.len() as u32 - 1
                });
                of[c] = i;
                let e = &mut edges[i as usize];
                e.faces += 1;
                (0..3).for_each(|k| e.middles[k] += middles[f][k]);
            }
        }
        // how much of an edge is sharp: the border of a sheet is, and what the user marked
        let sharp = |e: &Edge| if e.faces != 2 { f32::INFINITY } else { self.sharp.get(&e.ends).copied().unwrap_or(0.0) };
        let n = self.points.len();
        let half = |e: &Edge| between(self.points[e.ends.0 as usize], self.points[e.ends.1 as usize], 0.5);
        let on_edge = |e: &Edge| {
            let h = half(e);
            let soft: V = std::array::from_fn(|k| (h[k] * 2.0 + e.middles[k]) / 4.0);
            if round { between(soft, h, sharp(e).min(1.0)) } else { h }
        };

        #[derive(Clone, Default)]
        struct Around {
            faces: f32,
            middles: V,
            edges: f32,
            halves: V,
            sharp: u32,
            how_sharp: f32,
            along: V,
        }
        let mut points = self.points.clone();
        if round {
            let mut around = vec![Around::default(); n];
            for f in 0..faces {
                for c in self.face(f) {
                    let a = &mut around[self.corners[c] as usize];
                    a.faces += 1.0;
                    (0..3).for_each(|k| a.middles[k] += middles[f][k]);
                }
            }
            for e in &edges {
                let (h, s) = (half(e), sharp(e));
                for (p, other) in [e.ends, (e.ends.1, e.ends.0)] {
                    let a = &mut around[p as usize];
                    a.edges += 1.0;
                    (0..3).for_each(|k| a.halves[k] += h[k]);
                    if s > 0.0 {
                        a.sharp += 1;
                        a.how_sharp += s.min(1.0);
                        (0..3).for_each(|k| a.along[k] += self.points[other as usize][k]);
                    }
                }
            }
            for (p, a) in points.iter_mut().zip(&around).filter(|(_, a)| a.faces > 0.0) {
                let soft: V = std::array::from_fn(|k| (a.middles[k] / a.faces + 2.0 * a.halves[k] / a.edges + (a.edges - 3.0) * p[k]) / a.edges);
                *p = match a.sharp {
                    0 | 1 => soft,
                    2 => between(soft, std::array::from_fn(|k| p[k] * 0.75 + a.along[k] * 0.125), a.how_sharp / 2.0),
                    n => between(soft, *p, a.how_sharp / n as f32),
                };
            }
        }
        points.extend(edges.iter().map(on_edge));
        points.extend_from_slice(&middles);
        let (first_edge, first_middle) = (n as u32, (n + edges.len()) as u32);

        let quads = self.corners.len();
        let mut out = Shape { points, corners: Vec::with_capacity(4 * quads), ends: (1..=quads as u32).map(|i| i * 4).collect(), ..Shape::default() };
        for f in 0..faces {
            let r = self.face(f);
            let uv = (!self.uv.is_empty()).then(|| mean(r.clone().map(|c| self.uv[c])));
            let colour = (!self.colours.is_empty()).then(|| mixed(r.clone().map(|c| (self.colours[c], 1.0))));
            for c in r.clone() {
                let before = if c == r.start { r.end - 1 } else { c - 1 };
                let next = if c + 1 == r.end { r.start } else { c + 1 };
                out.corners.extend([self.corners[c], first_edge + of[c], first_middle + f as u32, first_edge + of[before]]);
                if let Some(m) = uv {
                    let u = &self.uv;
                    out.uv.extend([u[c], between(u[c], u[next], 0.5), m, between(u[c], u[before], 0.5)]);
                }
                if let Some(m) = colour {
                    let two = |a: usize, b: usize| mixed([(self.colours[a], 1.0), (self.colours[b], 1.0)].into_iter());
                    out.colours.extend([self.colours[c], two(c, next), m, two(c, before)]);
                }
            }
            if !self.materials.is_empty() {
                out.materials.resize(out.materials.len() + r.len(), self.material(f));
            }
        }
        for (i, e) in edges.iter().enumerate() {
            if let Some(s) = self.sharp.get(&e.ends).filter(|s| **s > 1.0) {
                let m = first_edge + i as u32;
                out.sharp.insert(edge(e.ends.0, m), s - 1.0);
                out.sharp.insert(edge(e.ends.1, m), s - 1.0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::space::moved;

    fn cube() -> Shape {
        Shape {
            points: (0..8).map(|i| std::array::from_fn(|k| if i >> k & 1 == 1 { 1.0 } else { -1.0 })).collect(),
            corners: vec![0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5],
            ends: (1..=6).map(|i| i * 4).collect(),
            ..Shape::default()
        }
    }

    #[test]
    fn a_smoothed_cube_is_nearly_a_ball() {
        let go = AtomicBool::new(false);
        let near = Near::new(None, &go, 0);
        let s = cube().smoothed(3, true, &near).unwrap();
        assert!(s.sound());
        assert_eq!((s.ends.len(), s.points.len()), (6 * 64, 6 * 64 + 2));
        let far: Vec<f32> = s.points.iter().map(|p| p.iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
        assert!(far.iter().all(|r| (0.8..1.05).contains(r)), "{far:?}");
        // all of its edges marked sharp: it stays a cube
        let mut hard = cube();
        for f in 0..6 {
            let r = hard.face(f);
            for c in r.clone() {
                let next = if c + 1 == r.end { r.start } else { c + 1 };
                hard.sharp.insert(edge(hard.corners[c], hard.corners[next]), 10.0);
            }
        }
        let s = hard.smoothed(2, true, &near).unwrap();
        assert!(s.points.iter().all(|p| p.iter().any(|v| v.abs() == 1.0)) && s.size() == [2.0; 3]);
        // only cut
        assert_eq!(cube().smoothed(2, false, &near).unwrap().size(), [2.0; 3]);
    }

    #[test]
    fn a_mirrored_half_grows_together_and_copies_stand_in_a_row() {
        let mut half = Shape { points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], corners: vec![0, 1, 2, 3], ends: vec![4], uv: vec![[0.0; 2]; 4], materials: vec![3], ..Shape::default() };
        let mut row = half.clone();
        half.mirrored(0, None, Some(0.001));
        assert!(half.sound());
        assert_eq!((half.points.len(), half.ends.len(), half.size()), (6, 2, [2.0, 1.0, 0.0]));
        assert_eq!(half.materials, [3, 3]);
        // around another place
        let mut far = row.clone();
        far.mirrored(0, Some(&moved([-5.0, 0.0, 0.0])), None);
        assert_eq!((far.points.len(), far.points[5]), (8, [9.0, 0.0, 0.0]));
        row.repeated(4, &moved([2.0, 0.0, 0.0]));
        assert!(row.sound());
        assert_eq!((row.ends.len(), row.size()), (4, [7.0, 1.0, 0.0]));
    }
}
