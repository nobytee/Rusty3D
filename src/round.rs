//! Round shapes for a model made of flat pieces: neighbours that meet at a small angle are lit as one surface, and an edge stays an
//! edge. Files seldom say where their surface faces (an STL never does usefully), so it is worked out for all of them alike.
//!
//! The corners at one place have to be found first. They are dealt into heaps by a number made from the place, and each heap is put in
//! order by a thread of its own; no table is shared.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

use crate::{Error, Tri, going};

/// The direction at each corner of a triangle, see [`pack`]. (Several threads fill them in, each its own corners.)
pub type Corners = [AtomicU32; 3];

/// The larger ones stay flat: their triangles are about as small as a pixel.
pub const MOST: usize = 6_000_000;
/// The cosine of 40 degrees.
const EDGE: f32 = 0.766;
/// So many faces around one point are asked. (A fan of a million triangles would take forever.)
const AROUND: usize = 64;

/// A direction in 32 bits, spread evenly over the ball: it is laid on an octahedron, and that unfolded into a square. 0 is none.
pub fn pack(n: [f32; 3]) -> u32 {
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    if !(sum > 0.0 && sum.is_finite()) {
        return 0;
    }
    let (mut x, mut y) = (n[0] / sum, n[1] / sum);
    if n[2] < 0.0 {
        (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
    }
    let part = |v: f32| (v * 32767.0 + 32768.5) as u32 & 0xffff;
    part(x) << 16 | part(y)
}

/// (not of length 1)
fn unpacked(n: u32) -> Option<[f32; 3]> {
    let part = |v: u32| ((v & 0xffff) as f32 - 32768.0) / 32767.0;
    let (x, y) = (part(n >> 16), part(n));
    let z = 1.0 - x.abs() - y.abs();
    let fold = (-z).max(0.0);
    let v = [x - fold.copysign(x), y - fold.copysign(y), z];
    let one = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n != 0).then(|| v.map(|v| v * one))
}

pub fn unpack(c: &Corners) -> [Option<[f32; 3]>; 3] {
    [0, 1, 2].map(|k| unpacked(c[k].load(Relaxed)))
}

fn side(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    // (the longest side first: the square of a very small one would be nothing)
    let most = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !(most > 0.0) {
        return [0.0; 3];
    }
    let v = v.map(|c| c / most);
    let one = 1.0 / dot(v, v).sqrt();
    v.map(|c| c * one)
}

fn facing(t: &Tri) -> [f32; 3] {
    let (a, b) = (unit(side(t[0], t[1])), unit(side(t[0], t[2])));
    unit([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
}

/// The angle of a triangle at a corner, nearly: it is its say in which way the surface faces there. (By its size a flat side cut in two
/// would count once or twice, whichever way it is cut, and a pipe would look dented.)
fn angle(t: &Tri, k: usize) -> f32 {
    let c = dot(unit(side(t[k], t[(k + 1) % 3])), unit(side(t[k], t[(k + 2) % 3])));
    // (within a hundredth of the arc cosine, and many times as fast)
    let x = c.abs().min(1.0);
    let a = (1.0 - x).sqrt() * (1.570_728_8 + x * (-0.212_114_4 + x * (0.074_261 - x * 0.018_729_3)));
    if c < 0.0 { std::f32::consts::PI - a } else { a }
}

/// (adding zero: -0 and 0 are one place)
fn bits(p: [f32; 3]) -> [u32; 3] {
    p.map(|v| (v + 0.0).to_bits())
}

fn mixed(p: [u32; 3]) -> u64 {
    let h = (p[0] as u64 | (p[1] as u64) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (p[2] as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (h ^ h >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// Which way the surface faces at the corners of each triangle.
pub fn corners(tris: &[Tri], cancel: &AtomicBool) -> Result<Vec<Corners>, Error> {
    let faces: Vec<[f32; 3]> = tris.par_iter().with_min_len(1 << 12).map(facing).collect();
    going(cancel)?;
    // about two thousand places a heap: it is put in order without leaving the nearest memory
    let heaps = (tris.len() / 4096).next_power_of_two().clamp(1, 1024);
    let shift = 64 - heaps.trailing_zeros();
    let heap = |h: u64| if heaps == 1 { 0 } else { (h >> shift) as usize };
    let run = tris.len().div_ceil(rayon::current_num_threads() * 2).max(1 << 12);
    // for each run its corners heap by heap, and where each heap begins
    let dealt: Vec<(Vec<(u32, u32)>, Vec<u32>)> = tris
        .par_chunks(run)
        .enumerate()
        .map(|(r, tris)| {
            let hashes: Vec<u64> = tris.iter().flatten().map(|p| mixed(bits(*p))).collect();
            let mut starts = vec![0u32; heaps + 1];
            hashes.iter().for_each(|h| starts[heap(*h) + 1] += 1);
            (0..heaps).for_each(|i| starts[i + 1] += starts[i]);
            let mut next = starts.clone();
            let mut out = vec![(0, 0); hashes.len()];
            for (i, h) in hashes.iter().enumerate() {
                let at = &mut next[heap(*h)];
                out[*at as usize] = (*h as u32, (r * run * 3 + i) as u32);
                *at += 1;
            }
            (out, starts)
        })
        .collect();
    going(cancel)?;
    let mut out: Vec<Corners> = Vec::new();
    out.resize_with(tris.len(), Default::default);
    (0..heaps).into_par_iter().try_for_each_init(
        || (Vec::new(), Vec::new()),
        |(all, group): &mut (Vec<(u32, u32)>, Vec<(usize, usize, [f32; 3], f32)>), h| {
            going(cancel)?;
            all.clear();
            dealt.iter().for_each(|(c, starts)| all.extend_from_slice(&c[starts[h] as usize..starts[h + 1] as usize]));
            all.sort_unstable();
            let mut rest = &all[..];
            while let Some((hash, _)) = rest.first() {
                let n = rest.iter().take_while(|(h, _)| h == hash).count();
                let (these, after) = rest.split_at(n);
                rest = after;
                around(tris, &faces, these, group, &out);
            }
            Ok::<_, Error>(())
        },
    )?;
    Ok(out)
}

/// The corners whose places have one number: nearly always they are at one place.
fn around(tris: &[Tri], faces: &[[f32; 3]], these: &[(u32, u32)], group: &mut Vec<(usize, usize, [f32; 3], f32)>, out: &[Corners]) {
    let place = |c: u32| bits(tris[c as usize / 3][c as usize % 3]);
    let Some((_, first)) = these.first() else { return };
    let at = place(*first);
    let mut others = Vec::new();
    group.clear();
    for (h, c) in these {
        if place(*c) == at {
            let (i, k) = (*c as usize / 3, *c as usize % 3);
            group.push((i, k, faces[i], angle(&tris[i], k)));
        } else {
            others.push((*h, *c));
        }
    }
    for (i, k, own, share) in group.iter() {
        let mut sum = own.map(|v| v * share);
        for (j, _, n, share) in group.iter().take(AROUND) {
            // Both ways round: many files have some triangles the wrong way round, and a seam there would be an edge that is none.
            let same = dot(*own, *n);
            if j != i && same.abs() > EDGE {
                let share = share.copysign(same);
                (0..3).for_each(|k| sum[k] += n[k] * share);
            }
        }
        out[*i][*k].store(pack(sum), Relaxed);
    }
    // (two places with one number)
    if !others.is_empty() {
        around(tris, faces, &others, group, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direction_is_kept_in_four_bytes() {
        for i in 0..2000 {
            let (a, b) = (i as f32 * 2.399_963, (i as f32 / 1000.0 - 1.0).clamp(-1.0, 1.0));
            let r = (1.0 - b * b).sqrt();
            let n = [a.cos() * r, a.sin() * r, b];
            assert!(dot(unpacked(pack(n)).unwrap(), n) > 0.999_99, "{n:?}");
        }
        assert_eq!((unpacked(pack([0.0; 3])), unpacked(pack([f32::NAN, 0.0, 0.0]))), (None, None));
    }

    #[test]
    fn a_ball_is_round_and_a_box_has_edges() {
        let (n, k) = (64, 32);
        let p = |i: usize, j: usize| {
            let (a, b) = ((i % n) as f32 / n as f32 * std::f32::consts::TAU, j as f32 / k as f32 * std::f32::consts::PI);
            let r = if j == k { 0.0 } else { b.sin() };
            [r * a.cos(), r * a.sin(), b.cos()]
        };
        let ball: Vec<Tri> = (0..n)
            .flat_map(|i| (0..k).flat_map(move |j| [[p(i, j), p(i, j + 1), p(i + 1, j)], [p(i + 1, j), p(i, j + 1), p(i + 1, j + 1)]]))
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
            .collect();
        let go = AtomicBool::new(false);
        for (t, c) in ball.iter().zip(corners(&ball, &go).unwrap()) {
            for (p, n) in t.iter().zip(unpack(&c)) {
                assert!(dot(unit(*p), n.unwrap()) > 0.995, "{p:?} {n:?}");
            }
        }
        // two sides of a box; one triangle of the first is the wrong way round and changes nothing
        let (a, b, c, d, e, f) = ([0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]);
        let sides = [[a, b, c], [a, d, c], [a, b, f], [a, f, e]];
        for (t, c) in sides.iter().zip(corners(&sides, &go).unwrap()) {
            assert!(unpack(&c).iter().all(|n| dot(n.unwrap(), facing(t)).abs() > 0.9999));
        }
        assert!(matches!(corners(&ball, &AtomicBool::new(true)), Err(Error::Cancelled)));
    }
}
