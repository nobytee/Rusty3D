//! Cuts a flat region with holes into triangles, with points of its own inside it (a constrained Delaunay triangulation).
//!
//! All places are whole numbers, so every "left or right of" is exact: with rounded ones a face of thousands of nearly straight edges
//! sooner or later comes to a contradiction and falls apart.

use std::collections::HashMap;

pub type At = [i64; 2];

/// Places are at most this far from 0.
pub const FAR: i64 = 1 << 21;
const NONE: u32 = u32::MAX;

/// More than 0: `c` is left of the way from `a` to `b`.
fn side(a: At, b: At, c: At) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether `d` is inside the circle through `a`, `b`, `c` (against the clock).
fn in_circle(a: At, b: At, c: At, d: At) -> bool {
    let v = [a, b, c].map(|p| [p[0] - d[0], p[1] - d[1]]);
    let square = |p: At| p[0] * p[0] + p[1] * p[1];
    let f = v.map(|p| [p[0] as f64, p[1] as f64, square(p) as f64]);
    let part = |i: usize, j: usize, k: usize| (f[i][0] * f[j][1] - f[j][0] * f[i][1]) * f[k][2];
    let parts = [part(0, 1, 2), part(1, 2, 0), part(2, 0, 1)];
    let sum: f64 = parts.iter().sum();
    let size: f64 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)].iter().map(|&(i, j, k)| ((f[i][0] * f[j][1]).abs() + (f[j][0] * f[i][1]).abs()) * f[k][2]).sum();
    if sum.abs() > size * 1e-14 {
        return sum > 0.0;
    }
    let part = |i: usize, j: usize, k: usize| (v[i][0] * v[j][1] - v[j][0] * v[i][1]) as i128 * square(v[k]) as i128;
    part(0, 1, 2) + part(1, 2, 0) + part(2, 0, 1) > 0
}

struct Net {
    at: Vec<At>,
    /// Corners against the clock.
    tris: Vec<[u32; 3]>,
    /// The neighbour across from each corner.
    next: Vec<[u32; 3]>,
    /// Some triangle at each point.
    of: Vec<u32>,
    last: u32,
    /// The edges that stay, and whether the region ends there (one that is there twice, there and back, is no end of it).
    fixed: HashMap<(u32, u32), bool>,
}

fn pair(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

impl Net {
    fn new(n: usize) -> Net {
        const O: i64 = 8 * FAR;
        Net {
            at: Vec::with_capacity(n + 3),
            tris: Vec::with_capacity(2 * n + 4),
            next: Vec::with_capacity(2 * n + 4),
            of: Vec::with_capacity(n + 3),
            last: 0,
            fixed: HashMap::new(),
        }
        .begun([[-O, -O], [O, -O], [0, O]])
    }

    fn begun(mut self, around: [At; 3]) -> Net {
        self.at.extend(around);
        self.of.extend([0; 3]);
        self.tris.push([0, 1, 2]);
        self.next.push([NONE; 3]);
        self
    }

    fn p(&self, i: u32) -> At {
        self.at[i as usize]
    }

    fn set(&mut self, t: u32, tri: [u32; 3], next: [u32; 3]) {
        self.tris[t as usize] = tri;
        self.next[t as usize] = next;
        tri.iter().for_each(|v| self.of[*v as usize] = t);
    }

    fn add(&mut self, tri: [u32; 3], next: [u32; 3]) -> u32 {
        self.tris.push(tri);
        self.next.push(next);
        let t = self.tris.len() as u32 - 1;
        tri.iter().for_each(|v| self.of[*v as usize] = t);
        t
    }

    /// Tells `t` that its neighbour `was` is now `is`.
    fn tell(&mut self, t: u32, was: u32, is: u32) {
        if t != NONE {
            if let Some(n) = self.next[t as usize].iter_mut().find(|n| **n == was) {
                *n = is;
            }
        }
    }

    /// The triangle a place is in, and across from which of its corners it is on the edge.
    fn find(&self, p: At) -> Option<(u32, Option<usize>)> {
        let mut t = self.last;
        for turn in 0..self.tris.len() + 8 {
            let c = self.tris[t as usize].map(|v| self.p(v));
            let s: [i64; 3] = std::array::from_fn(|k| side(c[(k + 1) % 3], c[(k + 2) % 3], p));
            // (not always the first one, or the way could go round in circles)
            match (0..3).map(|k| (k + turn) % 3).find(|k| s[*k] < 0) {
                Some(k) => t = self.next[t as usize][k],
                None => return Some((t, (0..3).find(|k| s[*k] == 0))),
            }
            if t == NONE {
                return None;
            }
        }
        None
    }

    /// (The place is not taken yet.)
    fn insert(&mut self, p: At) -> Option<u32> {
        let (t, edge) = self.find(p)?;
        let v = self.at.len() as u32;
        self.at.push(p);
        self.of.push(NONE);
        let mut look = Vec::with_capacity(4);
        let ([a, b, c], [na, nb, nc]) = (self.tris[t as usize], self.next[t as usize]);
        match edge {
            None => {
                let (t1, t2) = (self.tris.len() as u32, self.tris.len() as u32 + 1);
                self.set(t, [a, b, v], [t1, t2, nc]);
                self.add([b, c, v], [t2, t, na]);
                self.add([c, a, v], [t, t1, nb]);
                self.tell(na, t, t1);
                self.tell(nb, t, t2);
                look.extend([t, t1, t2]);
            }
            Some(k) => {
                // turned so that the edge is b-c: a is across from it here, d there
                let tri = self.tris[t as usize];
                let next = self.next[t as usize];
                let (a, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
                let (o, nb) = (next[k], next[(k + 1) % 3]);
                let nc = next[(k + 2) % 3];
                if o == NONE {
                    self.at.pop();
                    self.of.pop();
                    return None;
                }
                let j = self.next[o as usize].iter().position(|n| *n == t)?;
                let d = self.tris[o as usize][j];
                // (in `o` the edge runs c-b)
                let (od, oc) = (self.next[o as usize][(j + 1) % 3], self.next[o as usize][(j + 2) % 3]);
                let (t1, o1) = (self.tris.len() as u32, self.tris.len() as u32 + 1);
                self.set(t, [a, b, v], [o1, t1, nc]);
                self.add([a, v, c], [o, nb, t]);
                self.set(o, [d, c, v], [t1, o1, oc]);
                self.add([d, v, b], [t, od, o]);
                self.tell(nb, t, t1);
                self.tell(od, o, o1);
                look.extend([t, t1, o, o1]);
            }
        }
        self.last = t;
        while let Some(t) = look.pop() {
            let k = self.tris[t as usize].iter().position(|c| *c == v)?;
            let o = self.next[t as usize][k];
            if o == NONE {
                continue;
            }
            let j = self.next[o as usize].iter().position(|n| *n == t)?;
            let c = self.tris[t as usize].map(|v| self.p(v));
            if in_circle(c[0], c[1], c[2], self.p(self.tris[o as usize][j])) {
                self.flip(t, k, o, j);
                look.extend([t, o]);
            }
        }
        Some(v)
    }

    /// Two triangles that share an edge share the other diagonal afterwards. `t` has its corner `k` across from the edge, `o` has `j`.
    fn flip(&mut self, t: u32, k: usize, o: u32, j: usize) {
        let (tt, tn, ot, on) = (self.tris[t as usize], self.next[t as usize], self.tris[o as usize], self.next[o as usize]);
        let (a, b, c, d) = (tt[k], tt[(k + 1) % 3], tt[(k + 2) % 3], ot[j]);
        let (n_ca, n_ab) = (tn[(k + 1) % 3], tn[(k + 2) % 3]);
        let (n_bd, n_dc) = (on[(j + 1) % 3], on[(j + 2) % 3]);
        self.set(t, [a, b, d], [n_bd, o, n_ab]);
        self.set(o, [a, d, c], [n_dc, n_ca, t]);
        self.tell(n_bd, o, t);
        self.tell(n_ca, t, o);
    }

    /// The triangles at a point: each, and which of its corners the point is.
    fn around(&self, v: u32) -> Vec<(u32, usize)> {
        let first = self.of[v as usize];
        let mut out = Vec::new();
        // (one of the three far corners has no triangle on one side: from there it goes on the other way round)
        for way in [1, 2] {
            let mut t = first;
            loop {
                let Some(k) = self.tris[t as usize].iter().position(|c| *c == v) else { return out };
                if way == 1 || t != first {
                    out.push((t, k));
                }
                t = self.next[t as usize][(k + way) % 3];
                if t == first || out.len() > self.tris.len() {
                    return out;
                }
                if t == NONE {
                    break;
                }
            }
        }
        out
    }

    /// The triangle that has `b` right after `a`, and its third corner's number.
    fn edge(&self, a: u32, b: u32) -> Option<(u32, usize)> {
        self.around(a).into_iter().find(|(t, k)| self.tris[*t as usize][(k + 1) % 3] == b).map(|(t, k)| (t, (k + 2) % 3))
    }

    /// Makes the way from `a` to `b` an edge. `false`: another one that has to stay is in the way.
    fn fix(&mut self, a: u32, b: u32) -> bool {
        let (mut from, mut whole) = (a, true);
        while from != b {
            let Some((to, done)) = self.reach(from, b) else { return false };
            if done {
                let e = self.fixed.entry(pair(from, to)).or_insert(false);
                *e = !*e;
            }
            whole &= done;
            from = to;
        }
        whole
    }

    /// Clears the way from `a` toward `b` as far as the first point on it.
    fn reach(&mut self, a: u32, b: u32) -> Option<(u32, bool)> {
        let (pa, pb) = (self.p(a), self.p(b));
        let mut start = None;
        for (t, k) in self.around(a) {
            let (r, l) = (self.tris[t as usize][(k + 1) % 3], self.tris[t as usize][(k + 2) % 3]);
            if r == b || l == b {
                return Some((b, true));
            }
            let (sr, sl) = (side(pa, pb, self.p(r)), side(pa, pb, self.p(l)));
            let ahead = |v: u32| {
                let p = self.p(v);
                (p[0] - pa[0]) * (pb[0] - pa[0]) + (p[1] - pa[1]) * (pb[1] - pa[1]) > 0
            };
            if sr == 0 && ahead(r) {
                return Some((r, true));
            }
            if sr < 0 && sl > 0 {
                start = Some((t, k, r, l));
            }
        }
        // the edges that lie across the way
        let (mut t, mut k, mut r, mut l) = start?;
        let mut across = std::collections::VecDeque::new();
        let end_at = loop {
            if self.fixed.contains_key(&pair(r, l)) {
                return Some((b, false));
            }
            across.push_back((r, l));
            let o = self.next[t as usize][k];
            if o == NONE {
                return None;
            }
            let j = self.next[o as usize].iter().position(|n| *n == t)?;
            let v = self.tris[o as usize][j];
            let s = side(pa, pb, self.p(v));
            if v == b || s == 0 {
                break v;
            }
            // on through the side of `o` that the way leaves by
            t = o;
            let gone = if s > 0 { std::mem::replace(&mut l, v) } else { std::mem::replace(&mut r, v) };
            k = self.tris[t as usize].iter().position(|c| *c == gone)?;
        };
        let pe = self.p(end_at);
        let mut left = across.len() * across.len() * 4 + 64;
        while let Some((r, l)) = across.pop_front() {
            left = left.checked_sub(1)?;
            let (t, k) = self.edge(r, l)?;
            let o = self.next[t as usize][k];
            let j = self.next[o as usize].iter().position(|n| *n == t)?;
            let (c, d) = (self.tris[t as usize][k], self.tris[o as usize][j]);
            let (pc, pd) = (self.p(c), self.p(d));
            // only in a four-sided figure without a dent can the diagonal be the other one
            let (x, y) = (side(pc, pd, self.p(r)), side(pc, pd, self.p(l)));
            if x == 0 || y == 0 || (x > 0) == (y > 0) {
                across.push_back((r, l));
                continue;
            }
            self.flip(t, k, o, j);
            let (sc, sd) = (side(pa, pe, pc), side(pa, pe, pd));
            if c != a && d != a && c != end_at && d != end_at && (sc > 0) != (sd > 0) {
                across.push_back((c, d));
            }
        }
        Some((end_at, true))
    }
}

/// The triangles of the region that `rings` enclose (one inside another is a hole in it), as numbers of points: those of the rings one
/// after the other, then `inside`.
pub fn cut(rings: &[Vec<At>], inside: &[At]) -> Vec<[usize; 3]> {
    let n = rings.iter().map(Vec::len).sum::<usize>() + inside.len();
    let mut net = Net::new(n);
    // which point of the caller's each of the net is: the first one at that place
    let mut first: Vec<usize> = vec![usize::MAX; 3];
    let mut taken: HashMap<At, u32> = HashMap::with_capacity(n);
    let mut ids: Vec<u32> = Vec::with_capacity(n);
    for (i, p) in rings.iter().flatten().chain(inside).enumerate() {
        let id = match taken.get(p) {
            Some(id) => *id,
            None => {
                let Some(id) = net.insert(*p) else {
                    ids.push(NONE);
                    continue;
                };
                taken.insert(*p, id);
                first.push(i);
                id
            }
        };
        ids.push(id);
    }
    let (mut from, mut whole) = (0, true);
    for ring in rings {
        for i in 0..ring.len() {
            let (a, b) = (ids[from + i], ids[from + (i + 1) % ring.len()]);
            if a != b && a != NONE && b != NONE {
                whole &= net.fix(a, b);
            }
        }
        from += ring.len();
    }
    let outer = |t: &[u32; 3]| t.iter().any(|v| *v < 3);
    let mut keep = vec![false; net.tris.len()];
    if whole {
        // from outside in: each end of the region that is crossed changes in to out and back
        let mut seen = vec![false; net.tris.len()];
        let begin = net.of[0] as usize;
        seen[begin] = true;
        let mut look = vec![begin];
        while let Some(t) = look.pop() {
            for k in 0..3 {
                let o = net.next[t][k] as usize;
                if o == NONE as usize || seen[o] {
                    continue;
                }
                seen[o] = true;
                let ends = net.fixed.get(&pair(net.tris[t][(k + 1) % 3], net.tris[t][(k + 2) % 3])).copied().unwrap_or(false);
                keep[o] = keep[t] != ends;
                look.push(o);
            }
        }
    } else {
        // the rings cross each other (they are drawn with few points): each triangle is asked for its middle
        for (t, keep) in net.tris.iter().zip(&mut keep) {
            let c = t.map(|v| net.p(v));
            let mid: [f64; 2] = std::array::from_fn(|k| (c[0][k] + c[1][k] + c[2][k]) as f64 / 3.0);
            *keep = within(rings, mid);
        }
    }
    net.tris.iter().zip(keep).filter(|(t, keep)| *keep && !outer(t)).map(|(t, _)| t.map(|v| first[v as usize])).collect()
}

fn within(rings: &[Vec<At>], p: [f64; 2]) -> bool {
    let mut odd = false;
    for ring in rings {
        for i in 0..ring.len() {
            let [a, b] = [ring[i], ring[(i + 1) % ring.len()]].map(|v| v.map(|v| v as f64));
            if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
                odd = !odd;
            }
        }
    }
    odd
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(rings: &[Vec<At>], inside: &[At]) -> (i64, usize) {
        let all: Vec<At> = rings.iter().flatten().chain(inside).copied().collect();
        let t = cut(rings, inside);
        let sum = t.iter().map(|t| side(all[t[0]], all[t[1]], all[t[2]])).inspect(|a| assert!(*a > 0, "a triangle the wrong way round")).sum();
        (sum, t.len())
    }

    fn twice(ring: &[At]) -> i64 {
        (0..ring.len()).map(|i| side([0, 0], ring[i], ring[(i + 1) % ring.len()])).sum::<i64>().abs()
    }

    /// Numbers that look random and are the same each time.
    fn dice(seed: &mut u64) -> i64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as i64
    }

    #[test]
    fn a_square_with_a_hole_and_points_inside() {
        let square = vec![[0, 0], [100, 0], [100, 100], [0, 100]];
        let hole = vec![[40, 40], [40, 60], [60, 60], [60, 40]];
        assert_eq!(area(&[square.clone()], &[]), (20_000, 2));
        assert_eq!(area(&[square.clone(), hole.clone()], &[]), (20_000 - 800, 8));
        // (some of them on the edges, some twice)
        let inside: Vec<At> = (1..10).flat_map(|i| (1..10).map(move |j| [i * 10, j * 10])).filter(|p| !(p[0] > 35 && p[0] < 65 && p[1] > 35 && p[1] < 65)).collect();
        assert_eq!(area(&[square.clone(), hole], &[inside.clone(), inside, vec![[50, 0], [0, 50]]].concat()).0, 19_200);
        // a way there and back again encloses nothing
        assert_eq!(area(&[square, vec![[10, 10], [90, 90]]], &[]).0, 20_000);
        assert!(cut(&[vec![[0, 0], [5, 5], [9, 9]]], &[]).is_empty() && cut(&[], &[]).is_empty());
    }

    #[test]
    fn any_star_is_cut_to_its_whole_area() {
        let mut seed = 7;
        for round in 0..200 {
            let n = 3 + (dice(&mut seed) % 300) as usize;
            let far = [30, 3_000, FAR - 1][round % 3];
            let star: Vec<At> = (0..n)
                .map(|i| {
                    let (a, r) = (i as f64 / n as f64 * std::f64::consts::TAU, (dice(&mut seed) % far) as f64);
                    [(a.cos() * r) as i64, (a.sin() * r) as i64]
                })
                .collect();
            let inside: Vec<At> = (0..dice(&mut seed) % 200).map(|_| [dice(&mut seed) % far, dice(&mut seed) % far]).filter(|p| within(&[star.clone()], p.map(|v| v as f64 + 0.25))).collect();
            let got = area(&[star.clone()], &inside).0;
            // (on a coarse grid the star may cross itself)
            assert!(far == 30 || got == twice(&star), "round {round}: {got} of {}", twice(&star));
        }
    }
}
