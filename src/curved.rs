//! Curved faces to triangles: what a CAD file has instead of them. A face is a piece of a surface (a cylinder, a spline...) with edges
//! that are curves in space. The edges are drawn as points first, once for both faces that meet there, so that nothing gapes between
//! the two; then the face is laid flat in the two numbers its surface is counted by, cut there, and put back on the surface.

use std::f64::consts::{PI, TAU};

use crate::cut::{At, FAR, cut};

pub type P = [f64; 3];
type Uv = [f64; 2];

pub fn add(a: P, b: P) -> P {
    std::array::from_fn(|k| a[k] + b[k])
}
pub fn sub(a: P, b: P) -> P {
    std::array::from_fn(|k| a[k] - b[k])
}
pub fn times(a: P, f: f64) -> P {
    a.map(|v| v * f)
}
pub fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn long(a: P) -> f64 {
    dot(a, a).sqrt()
}
/// (none for one of no length)
pub fn unit(a: P) -> Option<P> {
    let l = long(a);
    (l > 1e-300 && l.is_finite()).then(|| times(a, 1.0 / l))
}

/// A place with three directions at right angles.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub p: P,
    pub x: P,
    pub y: P,
    pub z: P,
}

pub const ORIGIN: Frame = Frame { p: [0.0; 3], x: [1.0, 0.0, 0.0], y: [0.0, 1.0, 0.0], z: [0.0, 0.0, 1.0] };

impl Frame {
    /// `x` is only about where that direction goes, and may be missing.
    pub fn new(p: P, z: Option<P>, x: Option<P>) -> Frame {
        let z = z.and_then(unit).unwrap_or(ORIGIN.z);
        let level = |x: P| unit(sub(x, times(z, dot(x, z)))).filter(|_| long(cross(x, z)) > 1e-9 * long(x));
        let x = x.and_then(level).or_else(|| level(ORIGIN.x)).or_else(|| level(ORIGIN.y)).unwrap_or(ORIGIN.x);
        Frame { p, x, y: cross(z, x), z }
    }

    pub fn at(&self, a: P) -> P {
        std::array::from_fn(|k| self.p[k] + a[0] * self.x[k] + a[1] * self.y[k] + a[2] * self.z[k])
    }

    pub fn of(&self, p: P) -> P {
        let d = sub(p, self.p);
        [dot(d, self.x), dot(d, self.y), dot(d, self.z)]
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Splines
// ---------------------------------------------------------------------------------------------------------------------

const MOST: usize = 26;

/// One direction of a spline.
#[derive(Clone, Debug)]
pub struct Knots {
    deg: usize,
    all: Vec<f64>,
    n: usize,
}

impl Knots {
    /// `n` points; `None` when the numbers do not fit together.
    pub fn new(deg: usize, n: usize, all: Vec<f64>) -> Option<Knots> {
        let fits = (1..MOST - 1).contains(&deg) && n > deg && all.len() == n + deg + 1;
        (fits && all.windows(2).all(|w| w[0] <= w[1]) && all[deg] < all[n]).then_some(Knots { deg, all, n })
    }

    fn range(&self) -> [f64; 2] {
        [self.all[self.deg], self.all[self.n]]
    }

    /// The places where one piece of the spline ends and the next begins.
    fn ends(&self) -> Vec<f64> {
        let mut e = self.all[self.deg..=self.n].to_vec();
        e.dedup();
        e
    }

    /// The first point that counts at `t`, how much each does, and how that changes.
    fn at(&self, t: f64) -> (usize, [f64; MOST], [f64; MOST]) {
        let (p, k) = (self.deg, &self.all);
        let [a, b] = self.range();
        let t = t.clamp(a, b);
        let s = k.partition_point(|v| *v <= t).clamp(p + 1, self.n) - 1;
        let (mut n, mut d) = ([0.0; MOST], [0.0; MOST]);
        n[0] = 1.0;
        for q in 1..=p {
            if q == p {
                // (from those of one degree less)
                for i in 0..=p {
                    let part = |i: usize, v: f64| {
                        let w = k[s - p + i + p] - k[s - p + i];
                        if w > 0.0 { v / w } else { 0.0 }
                    };
                    let before = if i > 0 { part(i, n[i - 1]) } else { 0.0 };
                    let after = if i < p { part(i + 1, n[i]) } else { 0.0 };
                    d[i] = p as f64 * (before - after);
                }
            }
            let mut saved = 0.0;
            for r in 0..q {
                let (right, left) = (k[s + r + 1] - t, t - k[s + 1 + r - q]);
                let v = n[r] / (right + left);
                n[r] = saved + right * v;
                saved = left * v;
            }
            n[q] = saved;
        }
        (s - p, n, d)
    }
}

/// Points carry their weight: (x w, y w, z w, w).
pub type Weighted = [f64; 4];

fn flat(h: Weighted, d: Weighted) -> P {
    std::array::from_fn(|k| (d[k] - h[k] / h[3] * d[3]) / h[3])
}

fn sum(n: &[f64], points: impl Iterator<Item = Weighted>) -> Weighted {
    n.iter().zip(points).fold([0.0; 4], |s, (n, p)| std::array::from_fn(|k| s[k] + n * p[k]))
}

// ---------------------------------------------------------------------------------------------------------------------
// Curves
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Curve {
    Line(P, P),
    /// A circle, or an ellipse: its two radii.
    Round(Frame, [f64; 2]),
    Parabola(Frame, f64),
    Hyperbola(Frame, [f64; 2]),
    Spline(Knots, Vec<Weighted>),
}

/// How finely curves are drawn: no farther from the true one than this, and turning no more at once.
#[derive(Clone, Copy)]
pub struct Fine {
    pub off: f64,
}

const LEAST_TURN: f64 = PI / 45.0;
const MOST_TURN: f64 = PI / 12.0;

impl Fine {
    /// Into how many steps a turn around a radius is cut.
    fn steps(&self, turn: f64, radius: f64) -> usize {
        let one = 2.0 * (1.0 - self.off / radius.abs().max(self.off)).clamp(-1.0, 1.0).acos();
        ((turn.abs() / one.clamp(LEAST_TURN, MOST_TURN) - 1e-6).ceil() as usize).max(1)
    }
}

impl Curve {
    pub fn at(&self, t: f64) -> P {
        match self {
            Curve::Line(p, d) => add(*p, times(*d, t)),
            Curve::Round(f, r) => f.at([r[0] * t.cos(), r[1] * t.sin(), 0.0]),
            Curve::Parabola(f, l) => f.at([l * t * t, 2.0 * l * t, 0.0]),
            Curve::Hyperbola(f, r) => f.at([r[0] * t.cosh(), r[1] * t.sinh(), 0.0]),
            Curve::Spline(k, c) => {
                let (i, n, _) = k.at(t);
                let h = sum(&n[..=k.deg], c[i..].iter().copied());
                [h[0] / h[3], h[1] / h[3], h[2] / h[3]]
            }
        }
    }

    /// From where to where it goes, and whether it ends where it began. (None for one without an end.)
    fn range(&self) -> Option<([f64; 2], bool)> {
        match self {
            Curve::Round(..) => Some(([0.0, TAU], true)),
            Curve::Spline(k, c) => {
                let r = k.range();
                let size = c.iter().fold(0.0f64, |s, p| s.max(long(sub([p[0] / p[3], p[1] / p[3], p[2] / p[3]], self.at(r[0])))));
                Some((r, long(sub(self.at(r[0]), self.at(r[1]))) <= size * 1e-6))
            }
            _ => None,
        }
    }

    /// Places that follow it closely enough, both ends included.
    fn places(&self, from: f64, to: f64, fine: Fine) -> Vec<f64> {
        let even = |n: usize| (0..=n).map(|i| from + (to - from) * i as f64 / n as f64).collect();
        match self {
            Curve::Line(..) => vec![from, to],
            Curve::Round(_, r) => even(fine.steps(to - from, r[0].max(r[1]))),
            Curve::Parabola(..) | Curve::Hyperbola(..) => even(32),
            Curve::Spline(k, _) => {
                let (lo, hi) = (from.min(to), from.max(to));
                let mut ends = vec![lo];
                ends.extend(k.ends().into_iter().filter(|t| *t > lo && *t < hi));
                ends.push(hi);
                let mut out = vec![lo];
                let first = if k.deg == 1 { 1 } else { 2 };
                for w in ends.windows(2) {
                    for i in 0..first {
                        let t = |i: usize| w[0] + (w[1] - w[0]) * i as f64 / first as f64;
                        self.halve(t(i), t(i + 1), fine, if k.deg == 1 { 0 } else { 5 }, &mut out);
                    }
                }
                if from > to {
                    out.reverse();
                }
                out
            }
        }
    }

    fn halve(&self, a: f64, b: f64, fine: Fine, left: u32, out: &mut Vec<f64>) {
        let m = (a + b) / 2.0;
        if left > 0 {
            let [pa, pm, pb] = [a, m, b].map(|t| self.at(t));
            let (u, v) = (sub(pm, pa), sub(pb, pm));
            let (off, size) = (long(sub(times(add(pa, pb), 0.5), pm)), long(u) + long(v));
            let turn = long(cross(u, v)).atan2(dot(u, v));
            if size > fine.off && (off > fine.off || turn > MOST_TURN || (turn > 2.0 * LEAST_TURN && off > fine.off / 8.0)) {
                self.halve(a, m, fine, left - 1, out);
                self.halve(m, b, fine, left - 1, out);
                return;
            }
        }
        out.push(b);
    }

    /// The place on it that is nearest to a point (what `seen` leaves of both is compared).
    fn nearest(&self, seen: &impl Fn(P) -> P, p: P, table: &[(f64, P)]) -> f64 {
        let p = seen(p);
        let far = |q: P| long(sub(q, p));
        let mut starts: Vec<f64> = Vec::new();
        if let Curve::Line(o, d) = self {
            // (seen from an axis, a straight line has two sides)
            let (a, b) = (seen(*o), sub(seen(add(*o, *d)), seen(*o)));
            starts.extend([dot(sub(p, a), b) / dot(b, b).max(1e-300), 0.0]);
            starts.extend((0..3).filter(|k| b[*k].abs() > 1e-9 * long(b)).map(|k| (p[k] - a[k]) / b[k]));
        } else if let Some(near) = (0..table.len()).min_by(|a, b| far(table[*a].1).total_cmp(&far(table[*b].1))) {
            starts.push(table[near].0);
        }
        let range = self.range();
        let mut best = (f64::INFINITY, 0.0);
        for mut t in starts {
            let h = match range {
                Some((r, _)) => (r[1] - r[0]) * 1e-6,
                None => 1e-6 * t.abs().max(1.0),
            };
            for _ in 0..10 {
                let (q, d) = (seen(self.at(t)), times(sub(seen(self.at(t + h)), seen(self.at(t - h))), 0.5 / h));
                // (at an end of a spline only one side is there)
                let d = match range {
                    Some((r, _)) if !matches!(self, Curve::Round(..)) && (t - h < r[0] || t + h > r[1]) => times(d, 2.0),
                    _ => d,
                };
                let step = dot(sub(p, q), d) / dot(d, d).max(1e-300);
                let next = match range {
                    Some((r, _)) if !matches!(self, Curve::Round(..)) => (t + step).clamp(r[0], r[1]),
                    _ => t + step,
                };
                let done = (next - t).abs() < h * 1e-3;
                if next.is_finite() {
                    t = next;
                }
                if done {
                    break;
                }
            }
            let f = far(seen(self.at(t)));
            if f < best.0 * 0.999 {
                best = (f, t);
            }
        }
        best.1
    }

    fn table(&self, seen: &impl Fn(P) -> P) -> Vec<(f64, P)> {
        let Some((r, _)) = self.range() else { return Vec::new() };
        let n = match self {
            Curve::Spline(k, _) => (k.ends().len() * 4 * k.deg).clamp(16, 600),
            _ => 48,
        };
        (0..=n).map(|i| r[0] + (r[1] - r[0]) * i as f64 / n as f64).map(|t| (t, seen(self.at(t)))).collect()
    }

    /// The points of the part of it that goes from `a` to `b`, both included; `along`: the way it is counted.
    pub fn between(&self, a: P, b: P, same: bool, along: bool, fine: Fine) -> Vec<P> {
        let (from, to) = match self {
            Curve::Line(..) => return vec![a, b],
            Curve::Round(f, r) => {
                let t = |p: P| {
                    let q = f.of(p);
                    (q[1] / r[1]).atan2(q[0] / r[0])
                };
                let (from, to) = (t(a), t(b));
                let turn = if along { to - from } else { from - to }.rem_euclid(TAU);
                // (two places so close that it is a matter of rounding which one is first)
                let turn = if same || turn < 1e-9 { TAU } else if turn > TAU - 1e-7 { 0.0 } else { turn };
                (from, if along { from + turn } else { from - turn })
            }
            Curve::Parabola(f, l) => (f.of(a)[1] / (2.0 * l), f.of(b)[1] / (2.0 * l)),
            Curve::Hyperbola(f, r) => ((f.of(a)[1] / r[1]).asinh(), (f.of(b)[1] / r[1]).asinh()),
            Curve::Spline(..) => {
                let Some((r, closed)) = self.range() else { return vec![a, b] };
                let ends = [self.at(r[0]), self.at(r[1])];
                let table = self.table(&|p| p);
                let near = |p: P, first: usize| {
                    let e = [first, 1 - first].into_iter().find(|e| long(sub(p, ends[*e])) <= fine.off * 0.2);
                    e.map_or_else(|| self.nearest(&|p| p, p, &table), |e| r[e])
                };
                let (from, to) = if along { (near(a, 0), near(b, 1)) } else { (near(a, 1), near(b, 0)) };
                if closed && (from == to || (from > to) == along) {
                    // over the place where it begins and ends
                    let over = if along { [r[1], r[0]] } else { [r[0], r[1]] };
                    let mut t = if from == over[0] { vec![] } else { self.places(from, over[0], fine) };
                    if to != over[1] {
                        t.extend(self.places(over[1], to, fine).into_iter().skip(!t.is_empty() as usize));
                    }
                    if t.len() >= 2 {
                        return self.drawn(&t, a, b);
                    }
                }
                (from, to)
            }
        };
        self.drawn(&self.places(from, to, fine), a, b)
    }

    fn drawn(&self, t: &[f64], a: P, b: P) -> Vec<P> {
        let mut out: Vec<P> = t.iter().map(|t| self.at(*t)).collect();
        let last = out.len() - 1;
        (out[0], out[last]) = (a, b);
        out
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Shape {
    Plane(Frame),
    Cylinder(Frame, f64),
    /// Its radius at the frame, and how much it grows with each step up.
    Cone(Frame, f64, f64),
    Ball(Frame, f64),
    Ring(Frame, f64, f64),
    /// A curve pulled along.
    Pulled(Curve, P),
    /// A curve turned around the frame's `z`.
    Turned(Curve, Frame),
    /// (the points of the second direction lie side by side)
    Spline([Knots; 2], Vec<Weighted>),
    /// As far beside another.
    Beside(Box<Shape>, f64),
}

/// What is needed again and again to find places on a surface.
struct Finder<'a> {
    shape: &'a Shape,
    curve: Vec<(f64, P)>,
    grid: Vec<(Uv, P)>,
    /// How far it is around, in the directions it closes in.
    round: [Option<f64>; 2],
    range: [Option<[f64; 2]>; 2],
}

fn seen_along(d: P) -> impl Fn(P) -> P {
    let d = unit(d).unwrap_or([0.0, 0.0, 1.0]);
    move |p| sub(p, times(d, dot(p, d)))
}

/// How far out from an axis, and how high.
fn seen_from(f: &Frame) -> impl Fn(P) -> P + '_ {
    |p| {
        let q = f.of(p);
        [q[0].hypot(q[1]), q[2], 0.0]
    }
}

impl Shape {
    pub fn at(&self, [u, v]: Uv) -> P {
        match self {
            Shape::Plane(f) => f.at([u, v, 0.0]),
            Shape::Cylinder(f, r) => f.at([r * u.cos(), r * u.sin(), v]),
            Shape::Cone(f, r, grow) => {
                let r = r + v * grow;
                f.at([r * u.cos(), r * u.sin(), v])
            }
            Shape::Ball(f, r) => f.at([r * v.cos() * u.cos(), r * v.cos() * u.sin(), r * v.sin()]),
            Shape::Ring(f, big, r) => {
                let out = big + r * v.cos();
                f.at([out * u.cos(), out * u.sin(), r * v.sin()])
            }
            Shape::Pulled(c, d) => add(c.at(u), times(*d, v)),
            Shape::Turned(c, f) => {
                let (q, (s, o)) = (f.of(c.at(v)), u.sin_cos());
                f.at([q[0] * o - q[1] * s, q[0] * s + q[1] * o, q[2]])
            }
            Shape::Spline(..) => self.around([u, v]).0,
            Shape::Beside(s, by) => {
                let p = s.at([u, v]);
                s.facing([u, v]).map_or(p, |n| add(p, times(n, *by)))
            }
        }
    }

    /// The place, and how it moves with each of the two numbers.
    fn around(&self, uv: Uv) -> (P, P, P) {
        if let Shape::Spline([ku, kv], c) = self {
            let ((i, nu, du), (j, nv, dv)) = (ku.at(uv[0]), kv.at(uv[1]));
            let row = |n: &[f64; MOST], r: usize| sum(&n[..=kv.deg], c[(i + r) * kv.n + j..].iter().copied());
            let (mut h, mut hu, mut hv) = ([0.0; 4], [0.0; 4], [0.0; 4]);
            for r in 0..=ku.deg {
                let (a, b) = (row(&nv, r), row(&dv, r));
                for k in 0..4 {
                    h[k] += nu[r] * a[k];
                    hu[k] += du[r] * a[k];
                    hv[k] += nu[r] * b[k];
                }
            }
            return ([h[0] / h[3], h[1] / h[3], h[2] / h[3]], flat(h, hu), flat(h, hv));
        }
        let h = 1e-5;
        let d = |k: usize| {
            let (mut a, mut b) = (uv, uv);
            (a[k], b[k]) = (uv[k] - h, uv[k] + h);
            times(sub(self.at(b), self.at(a)), 0.5 / h)
        };
        (self.at(uv), d(0), d(1))
    }

    fn facing(&self, uv: Uv) -> Option<P> {
        let (_, u, v) = self.around(uv);
        unit(cross(u, v)).filter(|_| long(cross(u, v)) > 1e-9 * long(u) * long(v))
    }

    fn finder(&self) -> Finder<'_> {
        let mut f = Finder { shape: self, curve: Vec::new(), grid: Vec::new(), round: [None; 2], range: [None; 2] };
        match self {
            Shape::Plane(_) => {}
            Shape::Cylinder(..) | Shape::Cone(..) => f.round[0] = Some(TAU),
            Shape::Ball(..) => (f.round[0], f.range[1]) = (Some(TAU), Some([-PI / 2.0, PI / 2.0])),
            Shape::Ring(..) => f.round = [Some(TAU); 2],
            Shape::Pulled(c, d) => {
                f.curve = c.table(&seen_along(*d));
                if let Some((r, closed)) = c.range() {
                    (f.range[0], f.round[0]) = (Some(r), closed.then_some(r[1] - r[0]));
                }
            }
            Shape::Turned(c, a) => {
                f.curve = c.table(&seen_from(a));
                f.round[0] = Some(TAU);
                if let Some((r, closed)) = c.range() {
                    (f.range[1], f.round[1]) = (Some(r), closed.then_some(r[1] - r[0]));
                }
            }
            Shape::Spline(k, _) => {
                let r = [k[0].range(), k[1].range()];
                f.range = r.map(Some);
                let some = |k: &Knots| {
                    let (e, n) = (k.ends(), (24 / (k.ends().len() - 1)).clamp(1, 6).max(k.deg.min(3)));
                    let mut t: Vec<f64> = e.windows(2).flat_map(|w| (0..n).map(move |i| w[0] + (w[1] - w[0]) * i as f64 / n as f64)).collect();
                    t.push(e[e.len() - 1]);
                    let less = t.len().div_ceil(80);
                    t.into_iter().step_by(less).collect::<Vec<f64>>()
                };
                let (us, vs) = (some(&k[0]), some(&k[1]));
                f.grid = us.iter().flat_map(|u| vs.iter().map(|v| [*u, *v])).map(|uv| (uv, self.at(uv))).collect();
                // closed when its two ends are the same line (its points need not say so: some splines begin before their first place)
                let size = f.grid.iter().fold(0.0f64, |s, (_, q)| s.max(long(sub(*q, f.grid[0].1))));
                for k in 0..2 {
                    let meets = |i: usize| {
                        let o = r[1 - k][0] + (r[1 - k][1] - r[1 - k][0]) * i as f64 / 9.0;
                        let end = |e: usize| {
                            let mut uv = [o; 2];
                            uv[k] = r[k][e];
                            self.at(uv)
                        };
                        long(sub(end(0), end(1))) <= size * 1e-6
                    };
                    if (0..=9).all(meets) {
                        f.round[k] = Some(r[k][1] - r[k][0]);
                    }
                }
            }
            Shape::Beside(s, _) => {
                let inner = s.finder();
                (f.round, f.range) = (inner.round, inner.range);
                f.grid = inner.grid.iter().map(|(uv, _)| (*uv, self.at(*uv))).collect();
                f.curve = inner.curve;
            }
        }
        f
    }
}

impl Finder<'_> {
    /// The two numbers of a point on the surface, and which of them says nothing there (at a pole every longitude is the same place).
    fn find(&self, p: P, near: Option<Uv>, off: f64) -> (Uv, Option<usize>) {
        let lost = |yes: bool, k: usize| yes.then_some(k);
        match self.shape {
            Shape::Plane(f) => {
                let q = f.of(p);
                ([q[0], q[1]], None)
            }
            Shape::Cylinder(f, _) => {
                let q = f.of(p);
                ([q[1].atan2(q[0]), q[2]], None)
            }
            Shape::Cone(f, r, grow) => {
                let q = f.of(p);
                // (beyond its tip the other half begins, half a turn further)
                let turn = if r + q[2] * grow < 0.0 { PI } else { 0.0 };
                ([q[1].atan2(q[0]) + turn, q[2]], lost(q[0].hypot(q[1]) < off * 0.05, 0))
            }
            Shape::Ball(f, r) => {
                let q = f.of(p);
                let out = q[0].hypot(q[1]);
                ([q[1].atan2(q[0]), q[2].atan2(out)], lost(out < r * 1e-5, 0))
            }
            Shape::Ring(f, big, _) => {
                let q = f.of(p);
                let out = q[0].hypot(q[1]);
                // (a ring wider than its hole goes through its own axis)
                let turn = if *big < 0.0 { PI } else { 0.0 };
                ([q[1].atan2(q[0]) + turn, q[2].atan2(out - big.abs())], None)
            }
            Shape::Pulled(c, d) => {
                let u = c.nearest(&seen_along(*d), p, &self.curve);
                ([u, dot(sub(p, c.at(u)), *d) / dot(*d, *d).max(1e-300)], None)
            }
            Shape::Turned(c, f) => {
                let v = c.nearest(&seen_from(f), p, &self.curve);
                let (q, a) = (f.of(p), f.of(c.at(v)));
                ([q[1].atan2(q[0]) - a[1].atan2(a[0]), v], lost(q[0].hypot(q[1]) < off * 0.05, 0))
            }
            Shape::Spline(..) | Shape::Beside(..) => {
                let good = near.map(|uv| self.closer(uv, p)).filter(|(_, d)| *d < off * 0.5);
                let (uv, _) = good.unwrap_or_else(|| {
                    let far = |i: &(Uv, P)| long(sub(i.1, p));
                    match self.grid.iter().min_by(|a, b| far(a).total_cmp(&far(b))) {
                        Some((uv, _)) => self.closer(*uv, p),
                        None => self.closer(near.unwrap_or([0.0; 2]), p),
                    }
                });
                let (_, u, v) = self.shape.around(uv);
                let [ru, rv] = self.range.map(|r| r.map_or(1.0, |r| r[1] - r[0]));
                let (lu, lv) = (long(u) * ru, long(v) * rv);
                (uv, lost(lu < lv * 1e-6, 0).or(lost(lv < lu * 1e-6, 1)))
            }
        }
    }

    /// Goes from a place on the surface to the one nearest to `p`; also says how far that is.
    fn closer(&self, mut uv: Uv, p: P) -> (Uv, f64) {
        let mut best = (uv, f64::INFINITY);
        for k in 0..2 {
            if let (Some(r), Some(round)) = (self.range[k], self.round[k]) {
                uv[k] = r[0] + (uv[k] - r[0]).rem_euclid(round);
            }
        }
        for _ in 0..12 {
            let (q, u, v) = self.shape.around(uv);
            let d = sub(p, q);
            let far = long(d);
            if far < best.1 {
                best = (uv, far);
            }
            let (uu, uv_, vv, du, dv) = (dot(u, u), dot(u, v), dot(v, v), dot(d, u), dot(d, v));
            // (a little kept back, for where the two run together)
            let (uu, vv) = (uu * (1.0 + 1e-9) + 1e-300, vv * (1.0 + 1e-9) + 1e-300);
            let det = uu * vv - uv_ * uv_;
            let step = if det > 1e-12 * uu * vv { [(du * vv - dv * uv_) / det, (dv * uu - du * uv_) / det] } else { [du / uu, dv / vv] };
            let mut still = true;
            for k in 0..2 {
                let mut to = uv[k] + step[k];
                let mut wide = 1.0;
                if let Some(r) = self.range[k] {
                    wide = r[1] - r[0];
                    to = match self.round[k] {
                        // (once around at most: it has gone astray then)
                        Some(round) => r[0] + (to - r[0]).rem_euclid(round),
                        None => to.clamp(r[0], r[1]),
                    };
                }
                still &= (to - uv[k]).abs() < wide * 1e-9;
                if to.is_finite() {
                    uv[k] = to;
                }
            }
            if still {
                break;
            }
        }
        best
    }

    fn at(&self, mut uv: Uv) -> P {
        for k in 0..2 {
            if let (Some(r), Some(round)) = (self.range[k], self.round[k]) {
                if uv[k] < r[0] || uv[k] > r[1] {
                    uv[k] = r[0] + (uv[k] - r[0]).rem_euclid(round);
                }
            }
        }
        self.shape.at(uv)
    }

    /// Where, in the direction `j`, the other one shrinks to a point: below and above.
    fn poles(&self, j: usize, off: f64) -> [Option<f64>; 2] {
        match (self.shape, j) {
            (Shape::Ball(..), 1) => [Some(-PI / 2.0), Some(PI / 2.0)],
            (Shape::Cone(_, r, grow), 1) if *grow != 0.0 => {
                let tip = Some(-r / grow);
                if *grow > 0.0 { [tip, None] } else { [None, tip] }
            }
            (Shape::Turned(Curve::Line(p, d), f), 1) => {
                // (where the line meets the axis)
                let (a, b) = (f.of(*p), f.of(add(*p, *d)));
                let b = [b[0] - a[0], b[1] - a[1]];
                let t = -(a[0] * b[0] + a[1] * b[1]) / (b[0] * b[0] + b[1] * b[1]).max(1e-300);
                let meets = (a[0] + b[0] * t).hypot(a[1] + b[1] * t) < off;
                [meets.then_some(t); 2]
            }
            _ => match (self.range[j], self.range[1 - j]) {
                (Some(r), around) if self.round[j].is_none() => r.map(|t| {
                    let o = around.unwrap_or([0.0, TAU]);
                    let p = |i: usize| {
                        let mut uv = [t; 2];
                        uv[1 - j] = o[0] + (o[1] - o[0]) * i as f64 / 5.0;
                        self.shape.at(uv)
                    };
                    (1..5).all(|i| long(sub(p(i), p(0))) < off).then_some(t)
                }),
                _ => [None; 2],
            },
        }
    }

    /// How one of the two numbers is counted while the face is cut: a step of 1 is as far as the surface may be drawn flat.
    fn scale(&self, k: usize, lo: f64, hi: f64, fine: Fine, other: [f64; 2]) -> Scale {
        let turn = |r: f64| Scale::even(lo, hi, fine.steps(hi - lo, r));
        let straight = Scale::even(lo, hi, 1);
        let along = |c: &Curve| match c.range() {
            Some((r, _)) if !matches!(c, Curve::Round(..)) => Scale::Places(c.places(r[0], r[1], fine)),
            Some(_) => turn(match c {
                Curve::Round(_, r) => r[0].max(r[1]),
                _ => 1.0,
            }),
            None if matches!(c, Curve::Line(..)) => Scale::even(lo, hi, 1),
            None => Scale::even(lo, hi, 32),
        };
        match (self.shape, k) {
            (Shape::Plane(_), _) | (Shape::Cylinder(..) | Shape::Cone(..) | Shape::Pulled(..), 1) => straight,
            (Shape::Cylinder(_, r), _) => turn(*r),
            (Shape::Cone(_, r, grow), _) => turn((r + grow * other[0]).abs().max((r + grow * other[1]).abs())),
            (Shape::Ball(_, r), _) => turn(*r),
            (Shape::Ring(_, big, r), 0) => turn(big.abs() + r),
            (Shape::Ring(_, _, r), _) => turn(*r),
            (Shape::Pulled(c, _), _) | (Shape::Turned(c, _), 1) => along(c),
            (Shape::Turned(_, f), _) => {
                let far = |t: f64| {
                    let mut uv = [0.0; 2];
                    uv[1] = t;
                    let q = f.of(self.shape.at(uv));
                    q[0].hypot(q[1])
                };
                turn((0..=8).map(|i| far(other[0] + (other[1] - other[0]) * i as f64 / 8.0)).fold(0.0, f64::max))
            }
            (Shape::Spline(knots, _), _) => Scale::Places(self.bends(k, knots[k].ends(), knots[1 - k].range())),
            (Shape::Beside(s, _), _) => match &**s {
                Shape::Spline(knots, _) => Scale::Places(self.bends(k, knots[k].ends(), knots[1 - k].range())),
                s => s.finder().scale(k, lo, hi, fine, other),
            },
        }
    }

    /// Cuts each piece of a spline so that the surface turns only a little within one.
    fn bends(&self, k: usize, ends: Vec<f64>, other: [f64; 2]) -> Vec<f64> {
        const TURN: f64 = PI / 20.0;
        let most = (160 / (ends.len() - 1)).clamp(1, 24);
        let mut out = vec![ends[0]];
        for w in ends.windows(2) {
            let mut turn = 0.0f64;
            for i in 0..7 {
                let o = other[0] + (other[1] - other[0]) * (0.02 + 0.16 * i as f64);
                let n = (0..=4).filter_map(|j| {
                    let mut uv = [o; 2];
                    uv[k] = w[0] + (w[1] - w[0]) * (0.001 + 0.998 * j as f64 / 4.0);
                    self.shape.facing(uv)
                });
                let (mut all, mut before) = (0.0, None::<P>);
                for n in n {
                    all += before.map_or(0.0, |b| long(cross(b, n)).atan2(dot(b, n)));
                    before = Some(n);
                }
                turn = turn.max(all);
            }
            let n = ((turn / TURN).ceil() as usize).clamp(1, most);
            out.extend((1..=n).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n as f64));
        }
        out
    }
}

enum Scale {
    Even(f64, f64),
    Places(Vec<f64>),
}

impl Scale {
    fn even(lo: f64, hi: f64, n: usize) -> Scale {
        Scale::Even(lo, ((hi - lo) / n.min(400) as f64).max(1e-300))
    }

    fn to(&self, x: f64) -> f64 {
        match self {
            Scale::Even(from, step) => (x - from) / step,
            Scale::Places(p) => {
                let (n, wide) = (p.len() - 1, p[p.len() - 1] - p[0]);
                let turns = ((x - p[0]) / wide).floor();
                // (its end is the end, not the beginning of another turn)
                let turns = if x == p[n] { 0.0 } else { turns };
                let x = x - turns * wide;
                let i = p.partition_point(|v| *v <= x).clamp(1, n) - 1;
                turns * n as f64 + i as f64 + (x - p[i]) / (p[i + 1] - p[i])
            }
        }
    }

    fn from(&self, i: f64) -> f64 {
        match self {
            Scale::Even(from, step) => from + step * i,
            Scale::Places(p) => {
                let n = p.len() - 1;
                let turns = (i / n as f64).floor();
                let at = i - turns * n as f64;
                let k = (at as usize).min(n - 1);
                turns * (p[n] - p[0]) + p[k] + (p[k + 1] - p[k]) * (at - k as f64)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Faces
// ---------------------------------------------------------------------------------------------------------------------

type Ring = Vec<(Uv, P)>;

/// The triangles of a face. `loops` are the points of its edges, each without its first point again at its end, with the face on their
/// left when seen from the side it looks to (`same`: the side the surface looks to).
pub fn face(shape: &Shape, loops: &[Vec<P>], same: bool, fine: Fine) -> Vec<[P; 3]> {
    if let (Shape::Plane(_), [l]) = (shape, loops) {
        // (many are nothing but this)
        if l.len() == 3 {
            return vec![[l[0], l[1], l[2]]];
        }
    }
    let laid = match shape {
        Shape::Plane(f) => {
            let ring = |l: &Vec<P>| -> Ring { l.iter().map(|p| (f.of(*p), *p)).map(|(q, p)| ([q[0], q[1]], p)).collect() };
            Some(filled(None, &loops.iter().map(ring).collect::<Vec<_>>(), fine))
        }
        _ => {
            let finder = shape.finder();
            match (rings(&finder, loops, same, fine), shape) {
                (Laid::Rings(r), _) => Some(filled(Some(&finder), &r, fine)),
                // a ball with pieces cut off beside its poles: with a pole in one of them the others are holes or go around, too
                (Laid::Around, Shape::Ball(f, r)) => {
                    let mid = loops[0].iter().fold([0.0; 3], |m, p| add(m, times(*p, 1.0 / loops[0].len() as f64)));
                    let ball = Shape::Ball(Frame::new(f.p, Some(sub(mid, f.p)), None), *r);
                    let finder = ball.finder();
                    match rings(&finder, loops, same, fine) {
                        Laid::Rings(r) => Some(filled(Some(&finder), &r, fine)),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    };
    // (edges that make no sense on their surface: at least what lies between them is drawn)
    laid.filter(|t| !t.is_empty()).unwrap_or_else(|| level(loops, fine))
}

/// A face as if it were flat.
pub fn level(loops: &[Vec<P>], fine: Fine) -> Vec<[P; 3]> {
    let Some(l) = loops.iter().max_by_key(|l| l.len()).filter(|l| l.len() > 2) else { return Vec::new() };
    let n = (1..l.len() - 1).fold([0.0; 3], |n, i| add(n, cross(sub(l[i], l[0]), sub(l[i + 1], l[0]))));
    let f = Frame::new(l[0], Some(n), Some(sub(l[1], l[0])));
    let ring = |l: &Vec<P>| -> Ring { l.iter().map(|p| (f.of(*p), *p)).map(|(q, p)| ([q[0], q[1]], p)).collect() };
    filled(None, &loops.iter().map(ring).collect::<Vec<_>>(), fine)
}

fn moved(r: &[(Uv, P)], k: usize, by: f64) -> Ring {
    r.iter()
        .map(|(uv, p)| {
            let mut uv = *uv;
            uv[k] += by;
            (uv, *p)
        })
        .collect()
}

/// The loops in the surface's two numbers, as rings that enclose the face: on a surface that closes on itself, one that goes once
/// around it encloses nothing by itself.
fn rings(finder: &Finder, loops: &[Vec<P>], same: bool, fine: Fine) -> Laid {
    match rings_or_none(finder, loops, same, fine) {
        Some(r) if r.is_empty() => Laid::Around,
        Some(r) => Laid::Rings(r),
        None => Laid::Nothing,
    }
}

enum Laid {
    Rings(Vec<Ring>),
    /// The face is all of a closed surface but what its loops enclose.
    Around,
    Nothing,
}

/// (none at all: [`Laid::Around`])
fn rings_or_none(finder: &Finder, loops: &[Vec<P>], same: bool, fine: Fine) -> Option<Vec<Ring>> {
    let mut plain: Vec<Ring> = Vec::new();
    let mut wound: Vec<(Ring, usize, bool)> = Vec::new();
    for l in loops {
        let (ring, turns) = unrolled(finder, l, fine.off)?;
        match turns {
            [0, 0] => plain.push(ring),
            [w, 0] => wound.push((ring, 0, w > 0)),
            [0, w] => wound.push((ring, 1, w > 0)),
            _ => return None,
        }
    }
    let mut out: Vec<Ring> = Vec::new();
    if let Some(&(_, k, _)) = wound.first() {
        if wound.iter().any(|w| w.1 != k) {
            return None;
        }
        let (j, round) = (1 - k, finder.round[k]?);
        // those with the face above them, and those with it below
        let (mut low, mut high): (Vec<Ring>, Vec<Ring>) = (Vec::new(), Vec::new());
        for (mut ring, _, forth) in wound {
            let above = (forth == same) == (k == 0);
            if !forth {
                ring.reverse();
            }
            if above { low.push(ring) } else { high.push(ring) }
        }
        let mean = |r: &Ring| r.iter().map(|(uv, _)| uv[j]).sum::<f64>() / r.len() as f64;
        let poles = finder.poles(j, fine.off);
        // (a cone or a turned line has one tip, and which side of it the face is on says the loop itself)
        let tip = |r: &Ring, up: bool| {
            let at = poles[up as usize].or(poles[!up as usize].filter(|_| finder.range[j].is_none()))?;
            Some(at).filter(|at| (*at - mean(r)).abs() > 1e-12)
        };
        while let Some(l) = low.pop() {
            let above = |h: &Ring| {
                let d = mean(h) - mean(&l);
                finder.round[j].map_or(d, |r| d.rem_euclid(r))
            };
            // (some files have a loop the wrong way round: two of the same side belong together all the same)
            let from = if high.is_empty() { &mut low } else { &mut high };
            let near = (0..from.len()).min_by(|a, b| {
                let far = |i: usize| Some(above(&from[i])).filter(|d| *d >= 0.0).unwrap_or(f64::INFINITY);
                far(*a).total_cmp(&far(*b))
            });
            out.push(match near {
                Some(i) => {
                    let h = from.remove(i);
                    let by = finder.round[j].map_or(0.0, |_| above(&h) - (mean(&h) - mean(&l)));
                    between(finder, &l, &moved(&h, j, by), &plain, k, round, fine)
                }
                None => capped(finder, &l, k, round, tip(&l, true)?, fine),
            });
        }
        while let Some(h) = high.pop() {
            if let Some(l) = high.pop() {
                out.push(between(finder, &l, &h, &plain, k, round, fine));
            } else {
                out.push(capped(finder, &h, k, round, tip(&h, false)?, fine));
            }
        }
    } else if plain.is_empty() {
        // a whole ball, ring or closed spline: no edge at all
        let side = |k: usize| finder.range[k].or(finder.round[k].map(|r| [0.0, r]));
        let (u, v) = (side(0)?, side(1)?);
        let corners = [[u[0], v[0]], [u[1], v[0]], [u[1], v[1]], [u[0], v[1]]];
        let mut ring = Ring::new();
        for (i, a) in corners.into_iter().enumerate() {
            ring.push((a, finder.at(a)));
            ring.extend(way(finder, a, corners[(i + 1) % 4], (i + 1) % 2, fine));
        }
        out.push(ring);
    }
    // the holes go where the face is
    if out.is_empty() {
        let twice = |r: &Ring| (0..r.len()).map(|i| (r[i].0, r[(i + 1) % r.len()].0)).map(|(a, b)| a[0] * b[1] - a[1] * b[0]).sum::<f64>();
        let closed = (0..2).all(|k| finder.round[k].is_some() || finder.poles(k, fine.off).iter().all(Option::is_some));
        if closed && plain.iter().all(|r| (twice(r) > 0.0) != same) {
            return Some(Vec::new());
        }
        let size = |r: &Ring| (0..2).map(|k| r.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.0[k])) - r.iter().fold(f64::INFINITY, |m, p| m.min(p.0[k]))).product::<f64>();
        let i = (0..plain.len()).max_by(|a, b| size(&plain[*a]).total_cmp(&size(&plain[*b])))?;
        out.push(plain.swap_remove(i));
    }
    let main = out.len();
    for ring in plain {
        let steps = |k: usize| finder.round[k].map_or(vec![0.0], |r| vec![0.0, r, -r]);
        let places = steps(0).into_iter().flat_map(|u| steps(1).into_iter().map(move |v| [u, v]));
        let inside = |by: &Uv| {
            let p = [ring[0].0[0] + by[0], ring[0].0[1] + by[1]];
            out[..main].iter().any(|r| encloses(r, p))
        };
        let by = places.into_iter().find(inside).unwrap_or([0.0; 2]);
        out.push(moved(&moved(&ring, 0, by[0]), 1, by[1]));
    }
    Some(out)
}

fn encloses(ring: &Ring, p: Uv) -> bool {
    let mut odd = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i].0, ring[(i + 1) % ring.len()].0);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            odd = !odd;
        }
    }
    odd
}

/// The points between two places on the surface, for an edge that is not in the file: as many as its bend needs. (It is the edge of the
/// face twice, a turn apart: both times the points are the same.)
fn way(finder: &Finder, a: Uv, b: Uv, k: usize, fine: Fine) -> Ring {
    let j = 1 - k;
    let scale = finder.scale(j, a[j].min(b[j]), a[j].max(b[j]), fine, [a[k], b[k]]);
    let (from, to) = (scale.to(a[j]), scale.to(b[j]));
    let n = ((to - from).abs() - 1e-6).ceil().clamp(1.0, 400.0) as usize;
    (1..n)
        .map(|i| {
            let part = i as f64 / n as f64;
            let mut uv = [0.0; 2];
            uv[j] = scale.from(from + (to - from) * part);
            uv[k] = a[k] + (b[k] - a[k]) * (uv[j] - a[j]) / (b[j] - a[j]);
            (uv, finder.at(uv))
        })
        .collect()
}

/// A loop in the surface's two numbers without a jump, and how often it goes around in each.
fn unrolled(finder: &Finder, l: &[P], off: f64) -> Option<(Ring, [i64; 2])> {
    let mut found: Vec<(Uv, Option<usize>)> = Vec::with_capacity(l.len());
    for p in l {
        let near = found.last().map(|f| f.0);
        found.push(finder.find(*p, near, off));
    }
    if found.iter().any(|(uv, _)| !uv.iter().all(|v| v.is_finite())) {
        return None;
    }
    let n = l.len();
    let start = found.iter().position(|f| f.1.is_none())?;
    let near = |x: f64, to: f64, k: usize| finder.round[k].map_or(x, |r| x + ((to - x) / r).round() * r);
    let mut out: Ring = vec![(found[start].0, l[start])];
    let mut last = found[start].0;
    for i in 1..=n {
        let i = (start + i) % n;
        let (uv, lost) = found[i];
        // at a pole it comes in on one line and leaves on another
        let ways = match lost {
            None => [Some(uv), None],
            Some(k) => {
                let next = (1..n).map(|j| &found[(i + j) % n]).find(|f| f.1.is_none())?.0;
                let (mut a, mut b) = (uv, uv);
                (a[k], b[k]) = (last[k], next[k]);
                [Some(a), Some(b)]
            }
        };
        for mut uv in ways.into_iter().flatten() {
            (0..2).for_each(|k| uv[k] = near(uv[k], last[k], k));
            last = uv;
            out.push((uv, l[i]));
        }
    }
    // (the first one once more, wherever it is now)
    let end = out.pop()?.0;
    let turns = std::array::from_fn(|k| finder.round[k].map_or(0, |r| ((end[k] - out[0].0[k]) / r).round() as i64));
    Some((out, turns))
}

/// The ring between two loops that both go once around, the lower and the upper one, both forth.
fn between(finder: &Finder, low: &Ring, high: &Ring, holes: &[Ring], k: usize, round: f64, fine: Fine) -> Ring {
    let blocked = |a: Uv, b: Uv| {
        let side = |a: Uv, b: Uv, c: Uv| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let meets = |c: Uv, d: Uv| {
            [-round, 0.0, round].iter().any(|by| {
                let [mut c, mut d] = [c, d];
                (c[k], d[k]) = (c[k] + by, d[k] + by);
                side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
            })
        };
        let closed = |r: &Ring| (0..r.len()).any(|i| meets(r[i].0, r[(i + 1) % r.len()].0));
        let open = |r: &Ring| (0..r.len() - 1).any(|i| meets(r[i].0, r[i + 1].0));
        holes.iter().any(closed) || open(low) || open(high)
    };
    // the way across begins and ends at a point that both have, and crosses nothing
    let across = |i: usize| {
        let a = low[i].0;
        let near = |p: &(Uv, P)| {
            let mut uv = p.0;
            uv[k] += ((a[k] - uv[k]) / round).round() * round;
            uv
        };
        let h = (0..high.len()).min_by(|x, y| (near(&high[*x])[k] - a[k]).abs().total_cmp(&(near(&high[*y])[k] - a[k]).abs()))?;
        let b = near(&high[h]);
        (!blocked(a, b)).then_some((i, h, b[k] - high[h].0[k]))
    };
    let (i, h, by) = (0..low.len()).find_map(across).unwrap_or((0, 0, ((low[0].0[k] - high[0].0[k]) / round).round() * round));
    let mut out = low[i..].to_vec();
    out.extend(moved(&low[..=i], k, round));
    let mut to = high[h].0;
    to[k] += by;
    let way = way(finder, low[i].0, to, k, fine);
    out.extend(moved(&way, k, round));
    let mut back = moved(&high[h..], k, by);
    back.extend(moved(&high[..=h], k, by + round));
    out.extend(back.into_iter().rev());
    out.extend(way.into_iter().rev());
    out
}

/// The ring between a loop that goes once around and the pole.
fn capped(finder: &Finder, l: &Ring, k: usize, round: f64, pole: f64, fine: Fine) -> Ring {
    let mut out = l.clone();
    out.extend(moved(&l[..1], k, round));
    let mut top = [pole; 2];
    top[k] = l[0].0[k];
    let mut way = way(finder, l[0].0, top, k, fine);
    way.push((top, finder.at(top)));
    out.extend(moved(&way, k, round));
    out.extend(way.into_iter().rev());
    out
}

/// Cuts what the rings enclose, and puts it back on the surface.
fn filled(finder: Option<&Finder>, rings: &[Ring], fine: Fine) -> Vec<[P; 3]> {
    let bounds = |k: usize| rings.iter().flatten().fold([f64::INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p.0[k]), b[1].max(p.0[k])]);
    let (bu, bv) = (bounds(0), bounds(1));
    if !(bu[1] > bu[0] && bv[1] > bv[0]) {
        return Vec::new();
    }
    // (a flat face keeps its shape; what bends is counted in the steps it bends by)
    let scales = finder.map(|f| [f.scale(0, bu[0], bu[1], fine, bv), f.scale(1, bv[0], bv[1], fine, bu)]);
    let to = |uv: Uv| scales.as_ref().map_or(uv, |s| [s[0].to(uv[0]), s[1].to(uv[1])]);
    let flat: Vec<Vec<Uv>> = rings.iter().map(|r| r.iter().map(|p| to(p.0)).collect()).collect();
    let bounds = |k: usize| flat.iter().flatten().fold([f64::INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[k]), b[1].max(p[k])]);
    let (bu, bv) = (bounds(0), bounds(1));
    let wide = (bu[1] - bu[0]).max(bv[1] - bv[0]);
    let mid = [(bu[0] + bu[1]) / 2.0, (bv[0] + bv[1]) / 2.0];
    let whole = |p: Uv| -> At { std::array::from_fn(|k| ((p[k] - mid[k]) / wide * 2.0 * (FAR - 2) as f64).round() as i64) };
    let mut points: Vec<P> = rings.iter().flatten().map(|p| p.1).collect();
    let mut inside: Vec<At> = Vec::new();
    if let (Some(f), Some(s)) = (finder, &scales) {
        // where the lines of the grid cross, but not right beside an edge
        const BESIDE: f64 = 0.3;
        for v in (bv[0] + BESIDE).ceil() as i64..=(bv[1] - BESIDE).floor() as i64 {
            let y = v as f64;
            let mut ends: Vec<f64> = Vec::new();
            for r in &flat {
                for i in 0..r.len() {
                    let (a, b) = (r[i], r[(i + 1) % r.len()]);
                    if (a[1] > y) != (b[1] > y) {
                        ends.push(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
                    }
                }
            }
            ends.sort_by(f64::total_cmp);
            for w in ends.chunks_exact(2) {
                for u in (w[0] + BESIDE).ceil() as i64..=(w[1] - BESIDE).floor() as i64 {
                    inside.push(whole([u as f64, y]));
                    points.push(f.at([s[0].from(u as f64), s[1].from(v as f64)]));
                }
            }
        }
    }
    let rings: Vec<Vec<At>> = flat.iter().map(|r| r.iter().map(|p| whole(*p)).collect()).collect();
    cut(&rings, &inside).into_iter().map(|t| t.map(|i| points[i])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINE: Fine = Fine { off: 0.002 };

    fn area(t: &[[P; 3]]) -> f64 {
        t.iter().map(|t| long(cross(sub(t[1], t[0]), sub(t[2], t[0]))) / 2.0).sum()
    }

    fn near(got: f64, want: f64) {
        assert!((got - want).abs() < want * 0.012, "{got} instead of {want}");
    }

    /// A loop around the frame's axis, without its first point again.
    fn around(r: f64, z: f64, forth: bool, turned: f64) -> Vec<P> {
        let f = Frame { p: [0.0, 0.0, z], ..ORIGIN };
        let a = f.at([r * f64::cos(turned), r * f64::sin(turned), 0.0]);
        let mut l = Curve::Round(f, [r, r]).between(a, a, true, forth, FINE);
        l.pop();
        l
    }

    #[test]
    fn round_faces_with_and_without_a_seam() {
        let pipe = Shape::Cylinder(ORIGIN, 2.0);
        for turned in [0.0, 1.0, 3.0] {
            // two loops that go around, whichever way the file has them
            for (a, b) in [(true, false), (false, true), (true, true)] {
                near(area(&face(&pipe, &[around(2.0, 0.0, a, 0.0), around(2.0, 5.0, b, turned)], true, FINE)), TAU * 2.0 * 5.0);
            }
        }
        // one loop: up the seam, around, down, around
        let up = |a: f64, b: f64| vec![[2.0, 0.0, a], [2.0, 0.0, b]];
        let (mut seam, low, high) = (around(2.0, 0.0, true, 0.0), up(0.0, 5.0), around(2.0, 5.0, false, 0.0));
        seam.extend(&low[..1]);
        seam.extend(high);
        seam.extend(&up(5.0, 0.0)[..1]);
        near(area(&face(&pipe, &[seam], true, FINE)), TAU * 2.0 * 5.0);
        // a hole in its wall, across the seam
        let hole: Vec<P> = (0..24).map(|i| i as f64 / 24.0 * TAU).map(|a| [2.0 * (0.4 * a.cos()).cos(), 2.0 * (0.4 * a.cos()).sin(), 2.5 + 0.8 * a.sin()]).collect();
        near(area(&face(&pipe, &[around(2.0, 0.0, true, 0.0), around(2.0, 5.0, false, 0.0), hole], true, FINE)), TAU * 2.0 * 5.0 - PI * 0.8 * 0.8);
        // half of it
        let mut half = Curve::Round(ORIGIN, [2.0, 2.0]).between([2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], false, true, FINE);
        half.extend(Curve::Round(Frame { p: [0.0, 0.0, 5.0], ..ORIGIN }, [2.0, 2.0]).between([-2.0, 0.0, 5.0], [2.0, 0.0, 5.0], false, false, FINE));
        near(area(&face(&pipe, &[half], true, FINE)), PI * 2.0 * 5.0);
    }

    #[test]
    fn faces_that_reach_a_pole() {
        let ball = Shape::Ball(ORIGIN, 3.0);
        near(area(&face(&ball, &[], true, FINE)), 4.0 * PI * 9.0);
        // cut at a height of 1: the part above, or the one below
        let r = 8f64.sqrt();
        near(area(&face(&ball, &[around(r, 1.0, true, 0.0)], true, FINE)), TAU * 3.0 * 2.0);
        near(area(&face(&ball, &[around(r, 1.0, false, 0.0)], true, FINE)), TAU * 3.0 * 4.0);
        near(area(&face(&ball, &[around(r, 1.0, true, 0.0)], false, FINE)), TAU * 3.0 * 4.0);
        // an eighth of it, whose corner is the pole
        let arc = |z: P, x: P, a: P, b: P| {
            let mut l = Curve::Round(Frame::new([0.0; 3], Some(z), Some(x)), [3.0, 3.0]).between(a, b, false, true, FINE);
            l.pop();
            l
        };
        let (x, y, z) = ([3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]);
        // two pieces cut off, neither of them at a pole
        let side = |x: f64, forth: bool| {
            let f = Frame::new([x, 0.0, 0.0], Some([1.0, 0.0, 0.0]), None);
            let mut l = Curve::Round(f, [r, r]).between(f.at([r, 0.0, 0.0]), f.at([r, 0.0, 0.0]), true, forth, FINE);
            l.pop();
            l
        };
        near(area(&face(&ball, &[side(1.0, false), side(-1.0, true)], true, FINE)), TAU * 3.0 * 2.0);
        near(area(&face(&ball, &[side(1.0, false)], true, FINE)), TAU * 3.0 * 4.0);
        near(area(&face(&ball, &[side(1.0, true)], true, FINE)), TAU * 3.0 * 2.0);
        near(area(&face(&ball, &[[arc(z, x, x, y), arc(x, y, y, z), arc(y, z, z, x)].concat()], true, FINE)), 4.0 * PI * 9.0 / 8.0);
        // a cone to its tip: 2 wide where it is 4 high
        let cone = Shape::Cone(ORIGIN, 2.0, -0.5);
        near(area(&face(&cone, &[around(2.0, 0.0, true, 0.0)], true, FINE)), PI * 2.0 * 20f64.sqrt());
        // the same as a turned line
        let turned = Shape::Turned(Curve::Line([2.0, 0.0, 0.0], [-0.5, 0.0, 1.0]), ORIGIN);
        near(area(&face(&turned, &[around(2.0, 0.0, true, 0.0)], true, FINE)), PI * 2.0 * 20f64.sqrt());
        let ring = Shape::Ring(ORIGIN, 5.0, 1.0);
        near(area(&face(&ring, &[], true, FINE)), TAU * TAU * 5.0);
        // the outer half of a ring
        near(area(&face(&ring, &[around(5.0, -1.0, true, 0.0), around(5.0, 1.0, false, 0.5)], true, FINE)), TAU * (PI * 5.0 + 2.0));
        near(area(&face(&ring, &[around(5.0, -1.0, true, 0.0), around(5.0, 1.0, false, 0.5)], false, FINE)), TAU * (PI * 5.0 - 2.0));
    }

    #[test]
    fn a_long_narrow_strip() {
        let q = 0.5f64.sqrt();
        let f = Frame { p: [-10.4535564015671, 4.7, 2.95], x: [1.0, 0.0, 0.0], y: [0.0, q, -q], z: [0.0, q, q] };
        let (a, b, c) = ([16.75, 4.75, 2.9], [16.262660282759537, 4.724933861970974, 2.925066138029017], [15.7804640285167, 4.65, 3.0]);
        let left = |p: P| [-p[0], p[1], p[2]];
        assert_eq!(face(&Shape::Plane(f), &[vec![left(a), left(b), left(c), c, b, a]], true, FINE).len(), 4);
    }

    #[test]
    fn splines_are_what_they_stand_for() {
        // a quarter of a circle, exact with weights
        let w = 0.5f64.sqrt();
        let k = Knots::new(2, 3, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        let arc = |z: f64| [[2.0, 0.0, z, 1.0], [2.0 * w, 2.0 * w, z * w, w], [0.0, 2.0, z, 1.0]];
        let c = Curve::Spline(k.clone(), arc(0.0).to_vec());
        for i in 0..=10 {
            assert!((long(c.at(i as f64 / 10.0)) - 2.0).abs() < 1e-12);
        }
        let l = c.between([2.0, 0.0, 0.0], [0.0, 2.0, 0.0], false, true, FINE);
        assert!(l.len() > 5 && l.windows(2).all(|w| long(sub(w[0], w[1])) < 0.7));
        // a part of it, backward
        let (a, b) = (c.at(0.8), c.at(0.3));
        let part = c.between(a, b, false, false, FINE);
        assert!(part[0] == a && part[part.len() - 1] == b && part.iter().all(|p| p[0] >= a[0] - 1e-9 && p[0] <= b[0] + 1e-9));
        // the quarter pulled up, as one surface and as a curve with a direction
        let two = Knots::new(1, 2, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
        let points = (0..3).flat_map(|i| [arc(0.0)[i], arc(3.0)[i]]).collect();
        let mut edge = l.clone();
        edge.extend(l.iter().rev().map(|p| [p[0], p[1], 3.0]));
        for s in [Shape::Spline([k, two], points), Shape::Pulled(c, [0.0, 0.0, 1.0])] {
            near(area(&face(&s, &[edge.clone()], true, FINE)), PI * 3.0);
        }
        assert!(Knots::new(2, 3, vec![0.0; 6]).is_none() && Knots::new(2, 3, vec![0.0, 1.0]).is_none() && Knots::new(0, 3, vec![0.0; 4]).is_none());
    }
}
