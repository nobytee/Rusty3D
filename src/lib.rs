//! 3D models for the preview: reads STL (binary and text) and OBJ files and draws them into a picture.
//!
//! WHY a renderer of our own on the CPU: GPUI has no 3D pass to draw into, and a second graphics device only for a preview would have
//! to be started, kept and lost. This needs no driver, looks the same on Windows, Linux and ARM64, and the
//! thumbnails (made on worker threads, without a window) are drawn by the very same code.
//!
//! Everything here is pure: no window, no platform calls, no `unsafe`. It blocks, so it is called off the interface thread.

mod parse;
mod raster;

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

pub use parse::{is_obj_head, is_stl_head};
pub use raster::{Camera, Picture, Quality, Up, render};

/// The extensions this crate reads (lower case).
pub const EXTENSIONS: &[&str] = &["stl", "obj"];

/// The largest file the preview opens. A model takes about as much memory as a binary STL file of it.
pub const MAX_FILE: u64 = 2 << 30;
/// The largest file a thumbnail is made of: a folder of scans must not read gigabytes just by being looked at.
pub const MAX_THUMBNAIL_FILE: u64 = 256 << 20;

/// How much of a file [`is_mesh`] wants to see.
pub const HEAD_LEN: usize = 16 * 1024;

pub type Tri = [[f32; 3]; 3];

/// A model as plain triangles: every one carries its three corners, so drawing walks the memory front to back.
pub struct Mesh {
    pub tris: Vec<Tri>,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// The distance of the farthest corner from the middle of the box.
    pub radius: f32,
    /// Which way is up in this kind of file.
    pub up: Up,
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    TooBig,
    /// No triangle in it: not a model, or one of points and lines only.
    Empty,
    /// The caller does not want it any more.
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::TooBig => f.write_str("the file is too big for a preview"),
            Error::Empty => f.write_str("the file has no triangles"),
            Error::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Whether a file of this extension that begins with `head` is a model. The extension alone does not say: `.obj` is also what a C
/// compiler writes, and `.stl` a subtitle format.
pub fn is_mesh(ext: &str, head: &[u8]) -> bool {
    match ext {
        "stl" => is_stl_head(head),
        "obj" => is_obj_head(head),
        _ => false,
    }
}

fn ext_of(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Whether the extension is one of ours (the content may still say no, see [`is_mesh`]).
pub fn handles(path: &Path) -> bool {
    EXTENSIONS.contains(&ext_of(path).as_str())
}

/// Reads a model. `cancel` stops it between two reads.
pub fn load(path: &Path, max_file: u64, cancel: &AtomicBool) -> Result<Mesh, Error> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > max_file {
        return Err(Error::TooBig);
    }
    let mut data = Vec::with_capacity(len as usize);
    // the head decides before the rest is read: a build folder is full of `.obj` files that are no models
    (&mut file).take(HEAD_LEN as u64).read_to_end(&mut data)?;
    let ext = ext_of(path);
    if !is_mesh(&ext, &data) {
        return Err(Error::Empty);
    }
    const STEP: u64 = 8 << 20;
    // (never more than `max_file`, also of a file that grows while it is read)
    while (data.len() as u64) < max_file {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if (&mut file).take(STEP).read_to_end(&mut data)? == 0 {
            break;
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Mesh::from_bytes(&ext, &data)
}

/// A square picture of the file for a thumbnail, on a transparent ground; `None` when it is no model we can draw.
pub fn thumbnail(path: &Path, size: u32) -> Option<Picture> {
    if !handles(path) {
        return None;
    }
    let mesh = load(path, MAX_THUMBNAIL_FILE, &AtomicBool::new(false)).ok()?;
    let size = size.clamp(16, 2048);
    Some(render(&mesh, &Camera::framed(&mesh, size, size), size, size, Quality::Fine))
}

impl Mesh {
    /// `ext` is `stl` or `obj`.
    pub fn from_bytes(ext: &str, data: &[u8]) -> Result<Mesh, Error> {
        let (tris, up) = match ext {
            // printers and CAD programs, STL's home, have Z up; OBJ comes from modelling programs, where it is Y
            "stl" => (parse::stl(data), Up::Z),
            "obj" => (parse::obj(data), Up::Y),
            _ => return Err(Error::Empty),
        };
        Mesh::new(tris, up).ok_or(Error::Empty)
    }

    fn new(tris: Vec<Tri>, up: Up) -> Option<Mesh> {
        const NONE: ([f32; 3], [f32; 3]) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        const RUN: usize = 1 << 14;
        let (min, max) = tris
            .par_chunks(RUN)
            .map(|run| {
                run.iter().flatten().fold(NONE, |(mut lo, mut hi), p| {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                    (lo, hi)
                })
            })
            .reduce(|| NONE, |a, b| (std::array::from_fn(|k| a.0[k].min(b.0[k])), std::array::from_fn(|k| a.1[k].max(b.1[k]))));
        if tris.is_empty() {
            return None;
        }
        let mid: [f32; 3] = std::array::from_fn(|k| min[k] * 0.5 + max[k] * 0.5);
        let far = tris
            .par_chunks(RUN)
            .map(|run| run.iter().flatten().map(|p| (0..3).map(|k| (p[k] - mid[k]).powi(2)).sum::<f32>()).fold(0.0, f32::max))
            .reduce(|| 0.0, f32::max);
        let radius = far.sqrt();
        // a single point many times over, or numbers too big to square
        (radius > 0.0 && radius.is_finite()).then_some(Mesh { tris, min, max, radius, up })
    }

    /// The same model with far fewer triangles, to turn a scan of millions smoothly: all corners in one cell of a fine grid become one
    /// (a point of the surface itself), and triangles that shrink to nothing or fall together go. It stands in the same place and
    /// has the same size, so one camera fits both.
    pub fn coarse(&self) -> Mesh {
        const CELLS: f32 = 224.0;
        let size = self.size();
        let step = size.iter().fold(0.0f32, |a, b| a.max(*b)) / CELLS;
        let count: [usize; 3] = std::array::from_fn(|k| (size[k] / step) as usize + 1);
        let cell = |p: &[f32; 3]| {
            let [x, y, z]: [usize; 3] = std::array::from_fn(|k| (((p[k] - self.min[k]) / step) as usize).min(count[k] - 1));
            ((z * count[1] + y) * count[0] + x) as u32
        };
        let mut left: Vec<([u32; 3], u32)> = self
            .tris
            .par_iter()
            .enumerate()
            .with_min_len(1 << 12)
            .filter_map(|(i, t)| {
                let mut c = [cell(&t[0]), cell(&t[1]), cell(&t[2])];
                c.sort_unstable();
                (c[0] != c[1] && c[1] != c[2]).then_some((c, i as u32))
            })
            .collect();
        left.par_sort_unstable();
        left.dedup_by_key(|(c, _)| *c);
        // the first corner met in a cell stands for all of them, or the triangles would come apart
        // (0: none yet; most cells of a surface's box are empty and their memory is never touched)
        let mut chosen = vec![0u32; count.iter().product()];
        let mut points: Vec<[f32; 3]> = Vec::new();
        let tris: Vec<Tri> = left
            .iter()
            .map(|(_, i)| {
                self.tris[*i as usize].map(|p| {
                    let c = &mut chosen[cell(&p) as usize];
                    if *c == 0 {
                        points.push(p);
                        *c = points.len() as u32;
                    }
                    points[*c as usize - 1]
                })
            })
            .collect();
        Mesh { tris, min: self.min, max: self.max, radius: self.radius, up: self.up }
    }

    /// Width, depth and height in the file's own units (it does not say which; for STL millimetres are usual).
    pub fn size(&self) -> [f32; 3] {
        std::array::from_fn(|k| self.max[k] - self.min[k])
    }

    pub(crate) fn mid(&self) -> [f32; 3] {
        std::array::from_fn(|k| self.min[k] * 0.5 + self.max[k] * 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wavy sheet of `n` x `n` squares, two triangles each.
    fn sheet(n: usize) -> Mesh {
        let p = |i: usize, j: usize| {
            let (x, y) = (i as f32 / n as f32, j as f32 / n as f32);
            [x, y, 0.1 * (x * 9.0).sin() * (y * 7.0).cos()]
        };
        let tris = (0..n).flat_map(|i| (0..n).flat_map(move |j| [[p(i, j), p(i + 1, j), p(i, j + 1)], [p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)]])).collect();
        Mesh::new(tris, Up::Z).unwrap()
    }

    #[test]
    fn the_coarse_model_has_fewer_triangles_and_the_same_shape() {
        let m = sheet(900);
        let c = m.coarse();
        assert!(c.tris.len() * 8 < m.tris.len() && c.tris.len() > 50_000, "{}", c.tris.len());
        // seen with one camera both cover the same pixels, but for a few on the rim
        let cam = Camera::framed(&m, 300, 300);
        let [a, b] = [&m, &c].map(|m| render(m, &cam, 300, 300, Quality::Fast));
        let other = a.data.chunks_exact(4).zip(b.data.chunks_exact(4)).filter(|(a, b)| (a[3] > 0) != (b[3] > 0)).count();
        let covered = a.data.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(other * 50 < covered, "{other} of {covered} pixels differ");
        // one too flat for a grid in every direction, and one with nothing to take away
        let flat = Mesh::new(vec![[[0.0; 3], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]], Up::Z).unwrap();
        assert_eq!(flat.coarse().tris, flat.tris);
    }

    #[test]
    fn a_file_is_read_by_what_is_in_it_and_a_wrong_one_is_an_error() {
        let dir = std::env::temp_dir().join(format!("rf-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let go = AtomicBool::new(false);
        let file = |name: &str, data: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, data).unwrap();
            p
        };
        // longer than the head that is looked at first
        let mut text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_string();
        text += &"# note\n".repeat(5000);
        text += "v 0 0 1\nf 1 2 4\n";
        let cube = file("Cube.OBJ", text.as_bytes());
        assert_eq!(load(&cube, MAX_FILE, &go).unwrap().tris.len(), 2);
        assert!(matches!(load(&cube, 100, &go), Err(Error::TooBig)));
        assert!(matches!(load(&cube, MAX_FILE, &AtomicBool::new(true)), Err(Error::Cancelled)));
        let p = thumbnail(&cube, 64).unwrap();
        assert_eq!((p.width, p.height, p.data.len()), (64, 64, 64 * 64 * 4));
        let object = file("main.obj", b"\x64\x86\x01\0\0\0\0\0");
        assert!(matches!(load(&object, MAX_FILE, &go), Err(Error::Empty)) && thumbnail(&object, 64).is_none());
        // points without a face
        assert!(matches!(load(&file("points.obj", b"v 0 0 0\nv 1 1 1\n"), MAX_FILE, &go), Err(Error::Empty)));
        assert!(matches!(load(&dir.join("none.stl"), MAX_FILE, &go), Err(Error::Io(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
