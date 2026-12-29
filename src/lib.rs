//! 3D models for the preview: reads the usual files of them (see [`EXTENSIONS`]) with their colours and draws them into a picture.
//!
//! WHY a renderer of our own on the CPU: GPUI has no 3D pass to draw into, and a second graphics device only for a preview would have
//! to be started, kept and lost. This needs no driver, looks the same on Windows, Linux and ARM64, and the
//! thumbnails (made on worker threads, without a window) are drawn by the very same code.
//!
//! Everything here is pure: no window, no platform calls, no `unsafe`. It blocks, so it is called off the interface thread.

#![forbid(unsafe_code)]

mod alembic;
mod amf;
mod blend;
mod cage;
mod curved;
mod cut;
mod dae;
mod fbx;
mod filament;
mod fog;
mod gcode;
mod gltf;
mod inflate;
mod lz4;
mod near;
mod obj;
mod off;
mod paint;
pub mod pace;
mod parse;
mod ply;
mod points;
mod raster;
mod reader;
mod round;
mod shape;
mod source;
mod space;
mod splats;
mod step;
mod studio;
mod three_mf;
mod usd;
mod usda;
mod usdc;
mod vdb;
mod zstd;

use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

pub use raster::{Camera, Picture, Quality, Up, render, render_until};

use points::Bytes;
use near::Near;

pub use filament::{FILAMENT_COLOURS, filament, filaments_from, filaments_with, hsv, read_filaments, rgb, save_filament, set_filaments};
pub use near::Give;
pub use source::{Source, source, source_of};

/// (so that the example in the readme is tried with the tests)
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// The extensions this crate reads (lower case).
pub const EXTENSIONS: &[&str] = &["stl", "obj", "3mf", "ply", "off", "amf", "gltf", "glb", "dae", "3ds", "fbx", "step", "stp", "blend", "gcode", "gco", "g", "nc", "ngc", "bgcode", "las", "pcd", "xyz", "pts", "splat", "spz", "abc", "usd", "usda", "usdc", "usdz", "vdb"];

/// The largest file the preview opens. A model takes about as much memory as a binary STL file of it.
/// (Of those that are packed, or name other files, it is also the most that is unpacked or read of these.)
pub const MAX_FILE: u64 = 2 << 30;

/// How much of a file [`is_mesh`] wants to see.
pub const HEAD_LEN: usize = 16 * 1024;

pub type Tri = [[f32; 3]; 3];

/// The colour of a triangle that has none: it is drawn in the grey of a model without colours.
pub const PLAIN: u32 = u32::MAX;

/// What a model is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Triangles,
    /// A scan: points without a surface between them.
    Points,
    /// Gaussian splats: soft blobs, many of which together look like a photograph.
    Splats,
    /// Smoke, fire, a cloud: how much of it there is at each place.
    Fog,
}

/// What there is besides triangles.
pub(crate) enum Body {
    Triangles,
    Points(points::Points),
    Splats(splats::Splats),
    Fog(Box<fog::Fog>),
}

/// A model as plain triangles: every one carries its three corners, so drawing walks the memory front to back. One that is made of
/// something else ([`Mesh::kind`]) has no triangles; it is drawn, turned and framed by the same calls.
pub struct Mesh {
    pub tris: Vec<Tri>,
    /// Each triangle's colour as `0xRRGGBB`, or [`PLAIN`]; empty when the file has none.
    pub colours: Vec<u32>,
    /// How many triangles (or points, splats, places with smoke in them) the file has. `tris` has more when some were cut for the colours on them.
    pub count: usize,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// The distance of the farthest corner from the middle of the box.
    pub radius: f32,
    /// Which way is up in this kind of file.
    pub up: Up,
    /// The filaments the file gives only numbers for, and the colours they have here ([`set_filaments`]).
    pub slots: Vec<(u32, u32)>,
    /// Which way the surface faces at the corners, once [`Mesh::polish`] has worked it out.
    round: OnceLock<Vec<round::Corners>>,
    scratch: Mutex<Option<raster::Scratch>>,
    pub(crate) body: Body,
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    TooBig,
    /// No triangle in it: not a model, or one of points and lines only.
    Empty,
    /// The format is one of ours, but this file is written in a way we do not read (packed by Draco, for one).
    Unsupported,
    /// The caller does not want it any more.
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::TooBig => f.write_str("the file is too big for a preview"),
            Error::Empty => f.write_str("the file has no triangles"),
            Error::Unsupported => f.write_str("the file is written in a way that is not supported"),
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

/// An error once `cancel` is set. Asked often while a file is read: whoever clicks on wants the memory back at once.
pub(crate) fn going(cancel: &AtomicBool) -> Result<(), Error> {
    if cancel.load(Ordering::Relaxed) { Err(Error::Cancelled) } else { Ok(()) }
}

static CALM: OnceLock<fn()> = OnceLock::new();

/// What each thread of ours does first: the program lowers its priority there, which this crate has no call for. Said once, before the
/// first model.
pub fn calm_threads(how: fn()) {
    let _ = CALM.set(how);
}

fn threads(n: usize, name: &'static str) -> Option<rayon::ThreadPool> {
    let calm = |_| CALM.get().copied().unwrap_or(|| ())();
    rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(move |i| format!("rf-{name}-{i}")).start_handler(calm).build().ok()
}

/// Gives much memory back while the work goes on: that takes milliseconds which nobody has to wait for.
pub(crate) fn let_go<T: Send + 'static>(what: T) {
    // (where there is only this thread, nobody would ever do it)
    if rayon::current_num_threads() > 1 {
        rayon::spawn(move || drop(what));
    }
}

/// Does the work on threads of our own. WHY not on those everybody shares: a large model keeps all of them busy for a second, and with
/// one on every core neither the window's own thread nor the one that puts the windows on the screen got its turn: the whole
/// interface stuttered while a model was read or drawn.
pub(crate) fn aside<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    match POOL.get_or_init(|| threads(cores.saturating_sub((cores / 6).max(1)).max(1), "mesh")) {
        Some(p) => p.install(work),
        None => work(),
    }
}

/// Whether a file of this extension that begins with `head` is a model. The extension alone does not say: `.obj` is also what a C
/// compiler writes, `.stl` a subtitle format, and `.3ds` a game.
pub fn is_mesh(ext: &str, head: &[u8]) -> bool {
    match ext {
        "stl" => parse::is_stl_head(head),
        "obj" => parse::is_obj_head(head),
        "3mf" => three_mf::is_3mf_head(head),
        "ply" => ply::is_ply_head(head),
        "off" => off::is_off_head(head),
        "amf" => amf::is_amf_head(head),
        // (either is found under the other's name)
        "gltf" | "glb" => gltf::is_gltf_head(head) || gltf::is_glb_head(head),
        "dae" => dae::is_dae_head(head),
        "3ds" => studio::is_3ds_head(head),
        "fbx" => fbx::is_fbx_head(head),
        "step" | "stp" => step::is_step_head(head),
        "blend" => blend::is_blend_head(head),
        "gcode" | "gco" | "g" | "nc" | "ngc" | "bgcode" => gcode::is_gcode_head(head),
        "las" => points::is_las_head(head),
        "pcd" => points::is_pcd_head(head),
        "xyz" | "pts" => points::is_list_head(head),
        "splat" => splats::is_splat_head(head),
        "spz" => splats::is_spz_head(head),
        "abc" => alembic::is_abc_head(head),
        "vdb" => vdb::is_vdb_head(head),
        "usd" | "usda" | "usdc" | "usdz" => usd::is_usd_head(head),
        _ => false,
    }
}

fn ext_of(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Whether the extension is one of ours (the content may still say no, see [`is_mesh`]).
pub fn handles(path: &Path) -> bool {
    handles_ext(&ext_of(path))
}

/// (`ext` in lower case)
pub fn handles_ext(ext: &str) -> bool {
    EXTENSIONS.contains(&ext)
}

/// Reads a model, and the files beside it that it names for its colours. `cancel` stops it within a few milliseconds, wherever it is.
pub fn load(path: &Path, max_file: u64, cancel: &AtomicBool) -> Result<Mesh, Error> {
    aside(|| load_here(path, max_file, cancel))
}

fn load_here(path: &Path, max_file: u64, cancel: &AtomicBool) -> Result<Mesh, Error> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut data = Vec::with_capacity(len.min(max_file) as usize);
    // the head decides before the rest is read: a build folder is full of `.obj` files that are no models
    (&mut file).take(HEAD_LEN as u64).read_to_end(&mut data)?;
    let ext = ext_of(path);
    if !is_mesh(&ext, &data) {
        return Err(Error::Empty);
    }
    // (of any size: only a part of it is ever in memory)
    if len > 1 << 20
        && let Some(made) = points::from_disk(&ext, path, len, &Near::new(path.parent(), cancel, max_file))
    {
        going(cancel)?;
        return made;
    }
    if len > max_file {
        return Err(Error::TooBig);
    }
    // a big one by several threads, each its own part: an SSD gives a file faster that way, and the memory is made ready by all of
    // them (a disk that turns gets few enough requests to put them in order)
    const BIG: u64 = 1 << 20;
    const PART: usize = 8 << 20;
    if len > BIG {
        let part = (len as usize).div_ceil(4).min(PART);
        drop(data);
        let mut data = vec![0u8; len as usize];
        let mut read = || {
            data.par_chunks_mut(part).with_max_len(1).enumerate().try_for_each(|(i, to)| {
                // (each opens the file for itself: Windows lets only one at a time read through the same opened one)
                let file = std::fs::File::open(path)?;
                for (j, step) in to.chunks_mut(1 << 20).enumerate() {
                    going(cancel)?;
                    read_at(&file, ((i * part) + (j << 20)) as u64, step)?;
                }
                Ok::<_, Error>(())
            })
        };
        if len <= 4 * PART as u64 {
            read()?;
        } else {
            threads(4, "mesh-read").ok_or_else(|| Error::Io(std::io::ErrorKind::OutOfMemory.into()))?.install(read)?;
        }
        return Mesh::read(&ext, &data, path.parent(), max_file, cancel);
    }
    const STEP: u64 = 1 << 20;
    // (never more than `max_file`, also of a file that grows while it is read)
    while (data.len() as u64) < max_file {
        going(cancel)?;
        if (&mut file).take(STEP).read_to_end(&mut data)? == 0 {
            break;
        }
    }
    going(cancel)?;
    Mesh::read(&ext, &data, path.parent(), max_file, cancel)
}

/// (a browser: there are no files, see [`Mesh::with`])
#[cfg(not(any(windows, unix)))]
fn read_at(_: &std::fs::File, _: u64, _: &mut [u8]) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Fills `to` from a place in the file.
#[cfg(any(windows, unix))]
fn read_at(file: &std::fs::File, mut at: u64, mut to: &mut [u8]) -> std::io::Result<()> {
    while !to.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, to, at)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, to, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        at += n as u64;
        to = &mut to[n..];
    }
    Ok(())
}

/// A rough look at a big model from a small part of its file, ready in a few milliseconds: what is shown while [`load`] reads the
/// whole. Only for a binary STL, whose triangles can be found without reading those before them; `None` for all others.
pub fn glimpse(path: &Path, cancel: &AtomicBool) -> Option<Mesh> {
    const FROM: u64 = 200 << 20;
    // (a disk that turns, or one far away, takes its time for each place: there it is given up)
    const PATIENCE: std::time::Duration = std::time::Duration::from_millis(250);
    let started = std::time::Instant::now();
    if ext_of(path) != "stl" {
        return None;
    }
    let len = std::fs::metadata(path).ok()?.len();
    if !(FROM..=MAX_FILE).contains(&len) {
        return None;
    }
    let open = || {
        let file = std::fs::File::open(path).ok()?;
        Some(move |at: u64, to: &mut [u8]| {
            (started.elapsed() < PATIENCE).then_some(())?;
            read_at(&file, at, to).ok()
        })
    };
    let (tris, count) = aside(|| parse::stl_glimpse(len, open, cancel))?;
    (started.elapsed() < PATIENCE && going(cancel).is_ok()).then_some(())?;
    Some(Mesh { count, ..Mesh::new(tris, Up::Z)? })
}

/// Whether files of this kind may have a small picture of the model in them, see [`saved_picture`]. (`ext` in lower case)
pub fn may_have_picture(ext: &str) -> bool {
    matches!(ext, "3mf" | "blend" | "gcode" | "gco" | "bgcode")
}

/// The picture of the model a slicer or Blender saved in the file, at most `size` wide and high; `None` when there is none.
///
/// WHY a list of files shows nothing else of a model: to draw one its whole file has to be read, and a folder of them would be read
/// from end to end just by being looked at. A model is read when it is selected, by the preview.
pub fn saved_picture(path: &Path, size: u32) -> Option<Picture> {
    let open = || std::fs::File::open(path).ok();
    let img = match ext_of(path).as_str() {
        "3mf" => three_mf::saved_picture(std::io::BufReader::new(open()?))?,
        "blend" => blend::saved_picture(open()?)?,
        "gcode" | "gco" | "bgcode" => gcode::saved_picture(open()?)?,
        _ => return None,
    };
    let size = size.clamp(16, 2048);
    let img = if img.width().max(img.height()) > size { img.thumbnail(size, size) } else { img };
    let (width, height, mut data) = (img.width(), img.height(), img.into_rgba8().into_raw());
    data.chunks_exact_mut(4).for_each(|c| c.swap(0, 2));
    Some(Picture { width, height, data })
}

impl Mesh {
    /// `ext` is one of [`EXTENSIONS`].
    pub fn from_bytes(ext: &str, data: &[u8]) -> Result<Mesh, Error> {
        Mesh::read(ext, data, None, MAX_FILE, &AtomicBool::new(false))
    }

    /// The same for a program that has no disk to read (a web page): `give` is asked for the files beside the model that it names for its
    /// colours or its shape. One that is not there is left out, as it is from a folder.
    pub fn with(ext: &str, data: &[u8], give: Give) -> Result<Mesh, Error> {
        let go = AtomicBool::new(false);
        Mesh::read_near(ext, data, &Near::giving(give, &go, MAX_FILE), MAX_FILE, &go)
    }

    /// `dir`: where the files are that the model names.
    fn read(ext: &str, data: &[u8], dir: Option<&Path>, max: u64, cancel: &AtomicBool) -> Result<Mesh, Error> {
        Mesh::read_near(ext, data, &Near::new(dir, cancel, max), max, cancel)
    }

    fn read_near(ext: &str, data: &[u8], near: &Near, max: u64, cancel: &AtomicBool) -> Result<Mesh, Error> {
        let plain = |tris: Vec<Tri>| {
            let count = tris.len();
            (tris, Vec::new(), count)
        };
        // what is not made of triangles
        let other = match ext {
            "ply" => splats::from_ply(data, Bytes::Memory(data), near).or_else(|| ply::cloud(data, Bytes::Memory(data), near)),
            "splat" => Some(splats::splat(Bytes::Memory(data), near)),
            "spz" => Some(splats::spz(data, near)),
            "las" => Some(points::las(data, Bytes::Memory(data), near)),
            "pcd" => Some(points::pcd(data, Bytes::Memory(data), near)),
            "xyz" | "pts" => Some(points::list(data, near)),
            "vdb" => Some(vdb::read(data, near, max)),
            _ => None,
        };
        if let Some(other) = other {
            going(cancel)?;
            return other;
        }
        let ((tris, colours, count), up) = match ext {
            // printers and CAD programs, STL's home, have Z up; OBJ comes from modelling programs, where it is Y
            "stl" => (plain(parse::stl(data, cancel)), Up::Z),
            "obj" => (obj::read(data, near, max).unwrap_or_else(|| Ok(plain(parse::obj(data, cancel))))?, Up::Y),
            "3mf" => (three_mf::read(data, near, max)?, Up::Z),
            // (nothing says it for these two: the scans everybody knows stand on their Y)
            "ply" => (ply::read(data, near, max)?, Up::Y),
            // (it always stands on its Y)
            "abc" => (alembic::read(data, near, max)?, Up::Y),
            "usd" | "usda" | "usdc" | "usdz" => usd::read(data, near, max)?,
            "off" => (off::read(data, near, max)?, Up::Y),
            "amf" => (amf::read(data, near, max)?, Up::Z),
            "gltf" | "glb" => (gltf::read(data, near, max)?, Up::Y),
            "3ds" => (studio::read(data, near, max)?, Up::Z),
            "dae" => dae::read(data, near, max)?,
            "fbx" => fbx::read(data, near, max)?,
            "step" | "stp" => (step::read(data, near, max)?, Up::Z),
            "blend" => (blend::read(data, near, max)?, Up::Z),
            "gcode" | "gco" | "g" | "nc" | "ngc" | "bgcode" => (gcode::read(data, near, max)?, Up::Z),
            _ => return Err(Error::Empty),
        };
        going(cancel)?;
        let mesh = Mesh::new(tris, up).ok_or(Error::Empty)?;
        going(cancel)?;
        Ok(Mesh { colours, count, slots: near.slots.take(), ..mesh })
    }

    fn new(tris: Vec<Tri>, up: Up) -> Option<Mesh> {
        const NONE: ([f32; 3], [f32; 3]) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        const RUN: usize = 1 << 12;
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
        (radius > 0.0 && radius.is_finite()).then_some(Mesh { count: tris.len(), tris, colours: Vec::new(), min, max, radius, up, slots: Vec::new(), round: OnceLock::new(), scratch: Mutex::new(None), body: Body::Triangles })
    }

    /// One that is not made of triangles; `min` and `max`: the box that the picture is made for.
    pub(crate) fn of(body: Body, min: [f32; 3], max: [f32; 3], up: Up, count: usize) -> Option<Mesh> {
        let radius = (0..3).map(|k| (max[k] - min[k]).powi(2)).sum::<f32>().sqrt() * 0.5;
        let none = Mesh { count, tris: Vec::new(), colours: Vec::new(), min, max, radius, up, slots: Vec::new(), round: OnceLock::new(), scratch: Mutex::new(None), body };
        (radius > 0.0 && radius.is_finite()).then_some(none)
    }

    pub fn kind(&self) -> Kind {
        match self.body {
            Body::Triangles => Kind::Triangles,
            Body::Points(_) => Kind::Points,
            Body::Splats(_) => Kind::Splats,
            Body::Fog(_) => Kind::Fog,
        }
    }

    /// The same model with far fewer triangles, to turn a scan of millions smoothly: all corners in one cell of a fine grid become one
    /// (a point of the surface itself), and triangles that shrink to nothing or fall together go. It stands in the same place and
    /// has the same size, so one camera fits both.
    pub fn coarse(&self) -> Mesh {
        self.coarse_until(&AtomicBool::new(false)).unwrap_or_else(|| unreachable!("nobody stops it"))
    }

    /// The same, but given up once `stop` is set.
    pub fn coarse_until(&self, stop: &AtomicBool) -> Option<Mesh> {
        aside(|| self.coarse_here(stop))
    }

    fn coarse_here(&self, stop: &AtomicBool) -> Option<Mesh> {
        const CELLS: f32 = 224.0;
        let size = self.size();
        let step = size.iter().fold(0.0f32, |a, b| a.max(*b)) / CELLS;
        let count: [usize; 3] = std::array::from_fn(|k| (size[k] / step) as usize + 1);
        let cell = |p: &[f32; 3]| {
            let [x, y, z]: [usize; 3] = std::array::from_fn(|k| (((p[k] - self.min[k]) / step) as usize).min(count[k] - 1));
            ((z * count[1] + y) * count[0] + x) as u32
        };
        // (each run drops its own doubles first: of a scan of millions little is left to put in order)
        const RUN: usize = 1 << 16;
        let mut left: Vec<([u32; 3], u32)> = self
            .tris
            .par_chunks(RUN)
            .enumerate()
            .flat_map_iter(|(r, tris)| {
                let tris = if going(stop).is_ok() { tris } else { &[] };
                let mut left: Vec<([u32; 3], u32)> = tris
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| {
                        let mut c = [cell(&t[0]), cell(&t[1]), cell(&t[2])];
                        c.sort_unstable();
                        (c[0] != c[1] && c[1] != c[2]).then_some((c, (r * RUN + i) as u32))
                    })
                    .collect();
                left.sort_unstable();
                left.dedup_by_key(|(c, _)| *c);
                left
            })
            .collect();
        going(stop).ok()?;
        left.par_sort_unstable();
        going(stop).ok()?;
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
        let colours = if self.colours.is_empty() { Vec::new() } else { left.iter().map(|(_, i)| self.colours[*i as usize]).collect() };
        let coarse = Mesh { tris, colours, count: self.count, min: self.min, max: self.max, radius: self.radius, up: self.up, slots: self.slots.clone(), round: OnceLock::new(), scratch: Mutex::new(None), body: Body::Triangles };
        // (it stands in for the whole while that is turned, and must not look different)
        if self.round.get().is_some() {
            coarse.polish_here(stop);
        }
        Some(coarse)
    }

    /// Makes round shapes round: until then each triangle is lit as the flat piece it is. It is a step of its own, for after the first
    /// picture, so that nobody waits for it. `true`: the model looks different now. Given up once `stop` is set.
    pub fn polish(&self, stop: &AtomicBool) -> bool {
        aside(|| self.polish_here(stop))
    }

    /// Which way the surface faces at the three corners of a triangle (of length 1): for who draws the triangles themselves. All the
    /// same as long as [`Mesh::polish`] was not called, and where it is flat.
    pub fn faces(&self, i: usize) -> [[f32; 3]; 3] {
        let [a, b, c] = self.tris[i];
        let (p, q): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| (b[k] - a[k]) / self.radius), std::array::from_fn(|k| (c[k] - a[k]) / self.radius));
        let n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
        let long = n.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let own = n.map(|v| if long > 0.0 { (v as f64 / long) as f32 } else { 0.0 });
        self.round.get().map_or([own; 3], |r| round::unpack(&r[i]).map(|n| n.unwrap_or(own)))
    }

    /// Whether [`Mesh::polish`] has been done, so that a picture from before it can be drawn anew.
    pub fn polished(&self) -> bool {
        self.round.get().is_some()
    }

    fn polish_here(&self, stop: &AtomicBool) -> bool {
        if self.round.get().is_some() || self.tris.is_empty() || self.tris.len() > round::MOST {
            return false;
        }
        round::corners(&self.tris, stop).is_ok_and(|c| self.round.set(c).is_ok())
    }

    /// Width, depth and height in the file's own units (STL and OBJ do not say which; millimetres are usual).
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
        let object = file("main.obj", b"\x64\x86\x01\0\0\0\0\0");
        assert!(matches!(load(&object, MAX_FILE, &go), Err(Error::Empty)));
        // points without a face
        assert!(matches!(load(&file("points.obj", b"v 0 0 0\nv 1 1 1\n"), MAX_FILE, &go), Err(Error::Empty)));
        assert!(matches!(load(&dir.join("none.stl"), MAX_FILE, &go), Err(Error::Io(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_glimpse_of_a_big_file_has_the_shape_of_the_whole() {
        let sheet = sheet(900);
        let mut data = vec![0u8; 80];
        data.extend((sheet.tris.len() as u32).to_le_bytes());
        for t in &sheet.tris {
            data.extend([0; 12]);
            t.iter().flatten().for_each(|v| data.extend(v.to_le_bytes()));
            data.extend([0; 2]);
        }
        let go = AtomicBool::new(false);
        let read = || {
            Some(|at: u64, to: &mut [u8]| {
                to.copy_from_slice(&data[at as usize..][..to.len()]);
                Some(())
            })
        };
        let (tris, count) = parse::stl_glimpse(data.len() as u64, read, &go).unwrap();
        assert_eq!(count, sheet.tris.len());
        let g = Mesh::new(tris, Up::Z).unwrap();
        let cam = Camera::framed(&sheet, 200, 200);
        let [a, b] = [&sheet, &g].map(|m| render(m, &cam, 200, 200, Quality::Fast));
        let other = a.data.chunks_exact(4).zip(b.data.chunks_exact(4)).filter(|(a, b)| (a[3] > 0) != (b[3] > 0)).count();
        let covered = a.data.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(other * 7 < covered, "{other} of {covered} pixels differ");
        // one whose length does not fit is left to the whole reading
        assert!(parse::stl_glimpse(data.len() as u64 - 1, read, &go).is_none());
    }

    #[test]
    fn a_big_file_read_in_parts_is_the_same() {
        let p = std::env::temp_dir().join(format!("rf-mesh-big-{}.obj", std::process::id()));
        let line = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n";
        let n = (33 << 20) / line.len();
        std::fs::write(&p, line.repeat(n)).unwrap();
        assert_eq!(load(&p, MAX_FILE, &AtomicBool::new(false)).unwrap().count, n);
        assert!(matches!(load(&p, MAX_FILE, &AtomicBool::new(true)), Err(Error::Cancelled)));
        let _ = std::fs::remove_file(&p);
    }
}
