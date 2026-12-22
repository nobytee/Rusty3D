//! The files a model names beside itself: its pictures, its materials, its numbers.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::paint::decode;
use crate::{Error, going};

/// The most one such file may have.
const MAX: u64 = 512 << 20;
/// What all pictures of a model may take in memory. The rest of them are left out, and their triangles have a plain colour.
const MAX_PICTURES: usize = 512 << 20;

type Shown = Option<Arc<image::RgbaImage>>;

/// Gives a file by its place from the model's folder, `/` between the parts; `None` when there is none.
pub type Give<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

pub struct Near<'a> {
    /// The model's folder; `None` when it comes from memory.
    pub dir: Option<&'a Path>,
    /// Asked instead of the disk.
    give: Option<Give<'a>>,
    pub cancel: &'a AtomicBool,
    /// How much may still be read or unpacked.
    pub left: Cell<u64>,
    pictures: RefCell<HashMap<String, Shown>>,
    pictures_left: Cell<usize>,
    /// The filaments the model has numbers for and no colours, and the colours they were given: see [`crate::filament`].
    pub slots: RefCell<Vec<(u32, u32)>>,
}

impl<'a> Near<'a> {
    pub fn new(dir: Option<&'a Path>, cancel: &'a AtomicBool, left: u64) -> Self {
        Near { dir, give: None, cancel, left: Cell::new(left), pictures: RefCell::default(), pictures_left: Cell::new(MAX_PICTURES), slots: RefCell::default() }
    }

    /// With `give` in place of a folder.
    pub fn giving(give: Give<'a>, cancel: &'a AtomicBool, left: u64) -> Self {
        Near { give: Some(give), ..Near::new(None, cancel, left) }
    }

    /// The colour of filament `n`, which the file does not say.
    pub fn unnamed(&self, n: u32) -> u32 {
        let c = crate::filament::filament(n);
        let mut slots = self.slots.borrow_mut();
        if !slots.iter().any(|s| s.0 == n) {
            slots.push((n, c));
        }
        c
    }

    pub fn go_on(&self) -> Result<(), Error> {
        going(self.cancel)
    }

    /// `bytes` more are unpacked or read.
    pub fn take(&self, bytes: usize) -> Result<(), Error> {
        self.go_on()?;
        self.left.set(self.left.get().checked_sub(bytes as u64).ok_or(Error::TooBig)?);
        Ok(())
    }

    pub fn picture(&self, name: &str) -> Shown {
        self.kept(name, || decode(&self.read(name)?, name))
    }

    /// A picture that is decoded once, however many materials use it.
    pub fn kept(&self, key: &str, make: impl FnOnce() -> Shown) -> Shown {
        if let Some(p) = self.pictures.borrow().get(key) {
            return p.clone();
        }
        let left = self.pictures_left.get();
        let made = if left == 0 || self.go_on().is_err() { None } else { make() };
        self.pictures_left.set(left.saturating_sub(made.as_ref().map_or(0, |p| p.as_raw().len())));
        self.pictures.borrow_mut().insert(key.to_string(), made.clone());
        made
    }

    /// A file by the name the model gives it.
    ///
    /// Never one from anywhere else than the model's own folders, whatever the model says: a path to another computer would send the
    /// user's sign-in there just by looking at a file. Programs also write the full path the picture had on the author's PC; of that
    /// only the name is of use.
    pub fn read(&self, name: &str) -> Option<Vec<u8>> {
        if let Some(give) = self.give {
            let out = places(name).iter().find_map(|p| give(&p.to_string_lossy().replace('\\', "/")))?;
            self.left.set(self.left.get().checked_sub(out.len() as u64)?);
            return Some(out);
        }
        let dir = self.dir?;
        let path = places(name).into_iter().map(|p| dir.join(p)).find(|p| p.is_file())?;
        let mut file = std::fs::File::open(path).ok()?;
        let mut out = Vec::new();
        loop {
            let most = MAX.min(self.left.get());
            let n = (&mut file).take((1 << 20).min(most.saturating_add(1))).read_to_end(&mut out).ok()? as u64;
            if self.cancel.load(Ordering::Relaxed) || out.len() as u64 > most {
                return None;
            }
            if n == 0 {
                self.left.set(self.left.get().saturating_sub(out.len() as u64));
                return Some(out);
            }
        }
    }
}

/// Where a file of this name may be, from the model's folder.
fn places(name: &str) -> Vec<PathBuf> {
    let name = unescaped(name.trim()).replace('\\', "/");
    let name = name.strip_prefix("file://").unwrap_or(&name);
    let good = |p: &str| !p.is_empty() && p != "." && p != ".." && !p.contains([':', '\0', '*', '?', '"', '<', '>', '|']);
    let Some(last) = name.rsplit('/').next().filter(|l| good(l)) else { return Vec::new() };
    let mut out = Vec::new();
    let whole = name.trim_start_matches("./");
    if whole.split('/').all(good) {
        out.push(whole.split('/').collect());
    }
    // (beside the model, or in a folder for them as downloads have it)
    out.push(PathBuf::from(last));
    out.push(Path::new("textures").join(last));
    out.push(Path::new("..").join("textures").join(last));
    out
}

/// `%20` and its like.
fn unescaped(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |i: usize| b.get(i).and_then(|c| (*c as char).to_digit(16));
        match (b[i], hex(i + 1), hex(i + 2)) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
            }
            (c, ..) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_reads_only_beside_itself() {
        let first = |n: &str| places(n).first().map(|p| p.to_string_lossy().replace('\\', "/"));
        assert_eq!(first("./maps/wood%20dark.png").as_deref(), Some("maps/wood dark.png"));
        for n in ["C:\\Users\\me\\wood.png", "\\\\server\\share\\wood.png", "//server/share/wood.png", "/etc/wood.png", "../../wood.png", "file:///C:/a/wood.png", "a/../../wood.png", "%5C%5Cserver%5Cwood.png"] {
            assert_eq!(first(n).as_deref(), Some("wood.png"), "{n}");
        }
        assert!(["", "..", "a/..", "C:", "a/b:c"].iter().all(|n| places(n).is_empty()));
        let dir = std::env::temp_dir().join(format!("rf-mesh-near-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("textures")).unwrap();
        std::fs::write(dir.join("textures").join("a.png"), b"12345").unwrap();
        let go = AtomicBool::new(false);
        let near = |left| Near::new(Some(&dir), &go, left);
        assert_eq!(near(5).read("D:/x/a.png").as_deref(), Some(b"12345".as_slice()));
        assert!(near(4).read("a.png").is_none() && near(5).read("b.png").is_none());
        let _ = std::fs::remove_dir_all(&dir);
        // where there is no disk to read, the caller is asked for the same places and no others
        let asked = RefCell::new(Vec::new());
        let give = |p: &str| {
            asked.borrow_mut().push(p.to_string());
            (p == "../textures/a.png").then(|| b"123".to_vec())
        };
        let near = Near::giving(&give, &go, 3);
        assert_eq!(near.read("..\\..\\a.png").as_deref(), Some(b"123".as_slice()));
        assert_eq!(*asked.borrow(), ["a.png", "textures/a.png", "../textures/a.png"]);
        assert!(near.read("a.png").is_none(), "no more than may be read in all");
    }
}
