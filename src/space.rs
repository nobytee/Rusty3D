//! Points, and moving and turning them.

use crate::parse::number;

pub type V = [f32; 3];

/// Rows of a 4x3 matrix; a point is a row in front of it.
pub type Place = [[f32; 3]; 4];
pub const HERE: Place = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]];

pub fn put(m: &Place, p: V) -> V {
    std::array::from_fn(|k| p[0] * m[0][k] + p[1] * m[1][k] + p[2] * m[2][k] + m[3][k])
}

/// First `a`, then `b`.
pub fn both(a: &Place, b: &Place) -> Place {
    std::array::from_fn(|r| {
        let p = put(b, a[r]);
        // (the first three rows are directions: they are turned, not moved)
        if r < 3 { std::array::from_fn(|k| p[k] - b[3][k]) } else { p }
    })
}

pub fn moved(by: V) -> Place {
    [HERE[0], HERE[1], HERE[2], by]
}

pub fn scaled(by: V) -> Place {
    [[by[0], 0.0, 0.0], [0.0, by[1], 0.0], [0.0, 0.0, by[2]], [0.0; 3]]
}

/// A turn given as a quaternion (x, y, z, w), of any length.
pub fn turned(q: [f32; 4]) -> Place {
    let len = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !(len > 0.0) {
        return HERE;
    }
    let [x, y, z, w] = q.map(|v| v / len);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
        [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
        [0.0; 3],
    ]
}

/// A turn around an axis, in degrees.
pub fn turned_around(axis: V, degrees: f32) -> Place {
    let len = axis.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !(len > 0.0) {
        return HERE;
    }
    let (s, c) = (degrees.to_radians() / 2.0).sin_cos();
    turned([axis[0] / len * s, axis[1] / len * s, axis[2] / len * s, c])
}

/// The opposite of a turn.
pub fn turned_back(m: &Place) -> Place {
    let mut out = HERE;
    for (r, row) in out.iter_mut().take(3).enumerate() {
        *row = std::array::from_fn(|k| m[k][r]);
    }
    out
}

/// What takes everything back to where it was; `None` when it was pressed flat.
pub fn undone(m: &Place) -> Option<Place> {
    let cross = |a: V, b: V| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let columns = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let all: f32 = (0..3).map(|k| m[0][k] * columns[0][k]).sum();
    if !(all.abs() > 0.0) {
        return None;
    }
    let mut out = HERE;
    for (r, row) in out.iter_mut().take(3).enumerate() {
        *row = std::array::from_fn(|k| columns[k][r] / all);
    }
    let back = put(&out, m[3]);
    out[3] = back.map(|v| -v);
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

/// All numbers of a text.
pub fn numbers(text: &[u8]) -> Vec<f32> {
    let mut rest = text;
    std::iter::from_fn(|| {
        let v;
        (v, rest) = number(rest)?;
        Some(v)
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turning_and_moving() {
        let near = |a: V, b: V| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} {b:?}");
        let quarter = turned_around([0.0, 0.0, 2.0], 90.0);
        near(put(&quarter, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        near(put(&both(&quarter, &moved([5.0, 0.0, 0.0])), [1.0, 0.0, 3.0]), [5.0, 1.0, 3.0]);
        near(put(&both(&moved([5.0, 0.0, 0.0]), &quarter), [1.0, 0.0, 3.0]), [0.0, 6.0, 3.0]);
        near(put(&both(&quarter, &turned_back(&quarter)), [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        near(put(&turned_around([1.0, 0.0, 0.0], 90.0), [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
        near(put(&turned_around([0.0, 1.0, 0.0], 90.0), [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
        near(put(&scaled([2.0, 3.0, 4.0]), [1.0; 3]), [2.0, 3.0, 4.0]);
        let m = both(&both(&scaled([2.0, -3.0, 4.0]), &turned_around([1.0, 2.0, 3.0], 40.0)), &moved([5.0, 6.0, -7.0]));
        near(put(&undone(&m).unwrap(), put(&m, [1.0, 2.0, 3.0])), [1.0, 2.0, 3.0]);
        assert!(undone(&scaled([1.0, 0.0, 1.0])).is_none());
    }
}
