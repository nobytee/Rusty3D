//! Blender's files (.blend), from version 2.4 to 5: the bodies of the scene that was open, where they stand, with their materials' colours
//! and pictures.
//!
//! Such a file is Blender's memory as it was, block after block, with a description of every structure in it. So nothing here counts on
//! a place in a structure: a value is asked for by its name, and one that this version has not is `None`.
//!
//! What Blender works out only when it shows the scene is not in the file. The three things that nearly every model uses are done here
//! (mirror, array and smoothing, see `shape.rs`); all other modifiers, geometry nodes, curves and texts are left out.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::rc::Rc;

use crate::near::Near;
use crate::paint::{Canvas, Found, Picture, Skin, Tile, decode, mixed, rgb, rgb_of};
use crate::shape::Shape;
use crate::space::{HERE, Place, V, both, moved, put, scaled, turned, turned_around, undone};
use crate::{Error, PLAIN, zstd};

const MAGIC: &[u8] = b"BLENDER";
const GZIP: &[u8] = &[0x1f, 0x8b];

/// (A packed one could be anything: its name has said what it is.)
pub fn is_blend_head(head: &[u8]) -> bool {
    head.starts_with(MAGIC) || head.starts_with(GZIP) || head.starts_with(&zstd::MAGIC)
}

// ---------------------------------------------------------------------------------------------------------------------
// The file
// ---------------------------------------------------------------------------------------------------------------------

struct Block {
    code: [u8; 4],
    /// Which structure it holds, and how many of them.
    kind: usize,
    count: usize,
    /// Where it was in Blender's memory: what pointers to it say.
    was: u64,
    at: usize,
    len: usize,
    /// The block of the object, the body, the material … that it belongs to. (WHY: two of those may have had a piece at the same
    /// address, one after the other.)
    owner: usize,
}

struct Field {
    name: String,
    kind: usize,
    at: usize,
    size: usize,
    pointer: bool,
}

struct Struct {
    name: String,
    size: usize,
    fields: Vec<Field>,
}

struct File<'a> {
    data: &'a [u8],
    big: bool,
    pointer: usize,
    version: u32,
    blocks: Vec<Block>,
    pieces: HashMap<(usize, u64), usize>,
    whole: HashMap<u64, usize>,
    structs: Vec<Struct>,
    /// The size of each type and the structure it is, if it is one.
    types: Vec<(String, usize, Option<usize>)>,
}

/// Reads the head of the file and gives what the blocks look like: (bytes of a pointer, highest byte first, version, new blocks, where
/// they begin).
fn head(d: &[u8]) -> Option<(usize, bool, u32, bool, usize)> {
    let number = |b: &[u8]| std::str::from_utf8(b).ok()?.trim().parse::<u32>().ok();
    let rest = d.strip_prefix(MAGIC)?;
    match rest.first()? {
        p @ (b'_' | b'-') => Some((if *p == b'-' { 8 } else { 4 }, *rest.get(1)? == b'V', number(rest.get(2..5)?)?, false, 12)),
        // (since 5.0: the length of the head, `-`, the form of the blocks, `v`, the version)
        _ => {
            let (len, form) = (number(rest.get(..2)?)? as usize, number(rest.get(3..5)?)?);
            (form == 1).then_some((8, *rest.get(5)? == b'V', number(d.get(13..17)?)?, true, len))
        }
    }
}

fn word(d: &[u8], at: usize, size: usize, big: bool) -> Option<u64> {
    let b = d.get(at..at.checked_add(size)?)?;
    let add = |v: u64, b: &u8| v << 8 | *b as u64;
    Some(if big { b.iter().fold(0, add) } else { b.iter().rev().fold(0, add) })
}

/// The blocks' heads, one after the other: code, structure, address, length, count, where it begins.
fn walk(d: &[u8], pointer: usize, big: bool, new: bool, mut at: usize, mut each: impl FnMut([u8; 4], u64, u64, usize, u64, usize) -> bool) -> Option<()> {
    loop {
        let code = *d.get(at..)?.first_chunk::<4>()?;
        let get = |o: usize, size: usize| word(d, at + o, size, big);
        let (kind, was, len, count, begin) = if new {
            (get(4, 4)?, get(8, 8)?, get(16, 8)?, get(24, 8)?, at + 32)
        } else {
            (get(8 + pointer, 4)?, get(8, pointer)?, get(4, 4)?, get(12 + pointer, 4)?, at + 16 + pointer)
        };
        if &code == b"ENDB" {
            return Some(());
        }
        let len = usize::try_from(len).ok()?;
        if !each(code, kind, was, len, count, begin) {
            return Some(());
        }
        at = begin.checked_add(len)?;
        if at > d.len() {
            return None;
        }
    }
}

impl<'a> File<'a> {
    fn read(data: &'a [u8]) -> Option<File<'a>> {
        let (pointer, big, version, new, begin) = head(data)?;
        let mut f = File { data, big, pointer, version, blocks: Vec::new(), pieces: HashMap::new(), whole: HashMap::new(), structs: Vec::new(), types: Vec::new() };
        let mut owner = 0;
        walk(data, pointer, big, new, begin, |code, kind, was, len, count, at| {
            let i = f.blocks.len();
            if &code == b"DATA" {
                f.pieces.entry((owner, was)).or_insert(i);
            } else {
                owner = i;
                // (a body of another file has only its name here: what is really there goes before it)
                if &code[..2] == b"ID" { f.whole.entry(was).or_insert(i) } else { f.whole.entry(was).insert_entry(i).into_mut() };
            }
            f.blocks.push(Block { code, kind: kind as usize, count: count as usize, was, at, len, owner });
            true
        });
        f.describe()?;
        Some(f)
    }

    /// Reads what the structures look like.
    fn describe(&mut self) -> Option<()> {
        let b = self.blocks.iter().find(|b| &b.code == b"DNA1")?;
        let d = self.data.get(b.at..b.at.checked_add(b.len)?)?;
        let big = self.big;
        let mut at = 4;
        let count = |at: &mut usize, name: &[u8; 4]| {
            *at = at.next_multiple_of(4);
            (d.get(*at..*at + 4)? == name).then_some(())?;
            *at += 4;
            Some(())
        };
        let names = |at: &mut usize| {
            let n = word(d, *at, 4, big)?;
            *at += 4;
            (0..n)
                .map(|_| {
                    let rest = d.get(*at..)?;
                    let end = memchr::memchr(0, rest)?;
                    *at += end + 1;
                    Some(String::from_utf8_lossy(&rest[..end]).into_owned())
                })
                .collect::<Option<Vec<String>>>()
        };
        count(&mut at, b"NAME")?;
        let fields = names(&mut at)?;
        count(&mut at, b"TYPE")?;
        let types = names(&mut at)?;
        count(&mut at, b"TLEN")?;
        let mut types: Vec<(String, usize, Option<usize>)> = types
            .into_iter()
            .map(|t| {
                at += 2;
                Some((t, word(d, at - 2, 2, big)? as usize, None))
            })
            .collect::<Option<_>>()?;
        count(&mut at, b"STRC")?;
        let short = |at: &mut usize| {
            *at += 2;
            word(d, *at - 2, 2, big).map(|v| v as usize)
        };
        let n = word(d, at, 4, big)?;
        at += 4;
        for i in 0..n as usize {
            let (kind, many) = (short(&mut at)?, short(&mut at)?);
            let mut s = Struct { name: types.get(kind)?.0.clone(), size: types[kind].1, fields: Vec::with_capacity(many) };
            types[kind].2 = Some(i);
            let mut place = 0;
            for _ in 0..many {
                let (kind, name) = (short(&mut at)?, fields.get(short(&mut at)?)?);
                let pointer = name.starts_with(['*', '(']);
                let times: usize = name.split('[').skip(1).filter_map(|p| p.strip_suffix(']')?.parse::<usize>().ok()).product();
                let size = if pointer { self.pointer } else { types.get(kind)?.1 } * times;
                let name = name.split('[').next()?.trim_matches(['*', '(', ')']).to_string();
                s.fields.push(Field { name, kind, at: place, size, pointer });
                place += size;
            }
            self.structs.push(s);
        }
        self.types = types;
        Some(())
    }

    fn block(&self, i: usize) -> Option<Thing<'_, 'a>> {
        let b = &self.blocks[i];
        (b.kind < self.structs.len()).then_some(Thing { file: self, block: i, at: b.at, kind: b.kind })
    }

    fn find(&self, owner: usize, was: u64) -> Option<usize> {
        if was == 0 {
            return None;
        }
        self.pieces.get(&(owner, was)).or_else(|| self.whole.get(&was)).copied()
    }

    fn number(&self, at: usize) -> f32 {
        f32::from_bits(word(self.data, at, 4, self.big).unwrap_or(0) as u32)
    }
}

/// A structure in the file.
#[derive(Clone, Copy)]
struct Thing<'f, 'a> {
    file: &'f File<'a>,
    block: usize,
    at: usize,
    kind: usize,
}

/// The bytes a pointer leads to.
#[derive(Clone, Copy)]
struct Bytes<'f, 'a> {
    file: &'f File<'a>,
    data: &'a [u8],
}

impl<'a> Bytes<'_, 'a> {
    fn whole(&self, i: usize) -> Option<i32> {
        word(self.data, i.checked_mul(4)?, 4, self.file.big).map(|v| v as i32)
    }

    fn floats<const N: usize>(&self, at: usize) -> Option<[f32; N]> {
        let d = self.data.get(at..at.checked_add(4 * N)?)?;
        let one = |k: usize| -> [u8; 4] { std::array::from_fn(|i| d[4 * k + i]) };
        Some(std::array::from_fn(|k| if self.file.big { f32::from_be_bytes(one(k)) } else { f32::from_le_bytes(one(k)) }))
    }
}

impl<'f, 'a> Thing<'f, 'a> {
    fn name(&self) -> &'f str {
        &self.file.structs[self.kind].name
    }

    fn field(&self, name: &str) -> Option<&'f Field> {
        self.file.structs[self.kind].fields.iter().find(|f| f.name == name)
    }

    /// Its address: what the pointers to it say.
    fn was(&self) -> u64 {
        let b = &self.file.blocks[self.block];
        b.was.wrapping_add((self.at - b.at) as u64)
    }

    fn whole(&self, name: &str) -> Option<i64> {
        let f = self.field(name)?;
        let size = f.size.min(8);
        let v = word(self.file.data, self.at + f.at, size, self.file.big)?;
        let unused = 64 - 8 * size as u32;
        Some((v << unused) as i64 >> unused)
    }

    fn flag(&self, name: &str, bits: i64) -> bool {
        self.whole(name).is_some_and(|v| v & bits != 0)
    }

    fn floats<const N: usize>(&self, name: &str) -> Option<[f32; N]> {
        let f = self.field(name).filter(|f| f.size >= 4 * N && !f.pointer)?;
        Some(std::array::from_fn(|k| self.file.number(self.at + f.at + 4 * k)))
    }

    fn text(&self, name: &str) -> Option<String> {
        let f = self.field(name)?;
        let b = if f.pointer { self.bytes(name)?.data } else { self.file.data.get(self.at + f.at..self.at + f.at + f.size)? };
        Some(String::from_utf8_lossy(&b[..memchr::memchr(0, b).unwrap_or(b.len())]).into_owned())
    }

    /// A structure that is a part of this one.
    fn part(&self, name: &str) -> Option<Thing<'f, 'a>> {
        let f = self.field(name).filter(|f| !f.pointer)?;
        Some(Thing { at: self.at + f.at, kind: self.file.types[f.kind].2?, ..*self })
    }

    fn led(&self, name: &str) -> Option<&'f Block> {
        let f = self.field(name).filter(|f| f.pointer)?;
        let was = word(self.file.data, self.at + f.at, self.file.pointer, self.file.big)?;
        let i = self.file.find(self.file.blocks[self.block].owner, was)?;
        Some(&self.file.blocks[i])
    }

    /// Where a pointer leads to.
    fn to(&self, name: &str) -> Option<Thing<'f, 'a>> {
        self.all(name).next()
    }

    /// All structures of the block a pointer leads to.
    fn all(&self, name: &str) -> impl Iterator<Item = Thing<'f, 'a>> + use<'f, 'a> {
        let file = self.file;
        let first = self.field(name).filter(|f| f.pointer).and_then(|f| {
            let was = word(file.data, self.at + f.at, file.pointer, file.big)?;
            file.block(file.find(file.blocks[self.block].owner, was)?)
        });
        let (size, n) = first.map_or((1, 0), |t| {
            let (size, b) = (file.structs[t.kind].size.max(1), &file.blocks[t.block]);
            (size, b.count.min(b.len / size))
        });
        (0..n).filter_map(move |i| first.map(|t| Thing { at: t.at + i * size, ..t }))
    }

    fn bytes(&self, name: &str) -> Option<Bytes<'f, 'a>> {
        let b = self.led(name)?;
        Some(Bytes { file: self.file, data: self.file.data.get(b.at..b.at + b.len)? })
    }

    /// What a list of pointers leads to.
    fn each(&self, name: &str) -> Vec<Option<Thing<'f, 'a>>> {
        let Some(b) = self.bytes(name) else { return Vec::new() };
        let owner = self.file.blocks[self.block].owner;
        let size = self.file.pointer;
        (0..b.data.len() / size).map(|i| self.file.block(self.file.find(owner, word(b.data, i * size, size, self.file.big)?)?)).collect()
    }

    /// The members of a chain.
    fn list(&self, name: &str) -> impl Iterator<Item = Thing<'f, 'a>> + use<'f, 'a> {
        let first = self.part(name).and_then(|l| l.to("first"));
        let mut met = HashSet::new();
        std::iter::successors(first, |t| t.to("next")).take_while(move |t| met.insert(t.at))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------------------------------

/// What the drawing needs of a material.
#[derive(Clone)]
struct Look {
    colour: u32,
    picture: Option<Picture>,
    /// How the picture is laid on: by which of the body's maps (the usual one without a name), and moved in it.
    map: Option<String>,
    scale: V,
    offset: V,
    /// It shows the colours painted on the body, those of this name.
    painted: Option<String>,
}

impl Look {
    fn plain(colour: u32) -> Look {
        Look { colour, picture: None, map: None, scale: [1.0; 3], offset: [0.0; 3], painted: None }
    }
}

/// A colour as the screen shows it, of one that counts light.
fn seen(c: [f32; 3]) -> u32 {
    rgb_of(c.map(|v| if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }))
}

struct Scene<'f, 'a> {
    file: &'f File<'a>,
    near: &'f Near<'f>,
    places: RefCell<HashMap<usize, Place>>,
    looks: RefCell<HashMap<usize, Look>>,
}

type T<'f, 'a> = Thing<'f, 'a>;

const DEEP: usize = 24;

impl<'f, 'a> Scene<'f, 'a> {
    /// The objects that are shown.
    fn objects(&self) -> Vec<T<'f, 'a>> {
        let blocks = || (0..self.file.blocks.len()).filter_map(|i| self.file.block(i));
        let global = blocks().find(|t| t.name() == "FileGlobal");
        let scene = global.and_then(|g| g.to("curscene")).filter(|s| s.name() == "Scene").or_else(|| blocks().find(|t| t.name() == "Scene"));
        let hidden = |o: &T| o.flag("restrictflag", 1);
        let mut out: Vec<T> = Vec::new();
        if let Some(s) = scene {
            // (that one belongs to the scene, though it is named outside of it)
            let current = global.and_then(|g| Some(word(self.file.data, g.at + g.field("cur_view_layer")?.at, self.file.pointer, self.file.big)?));
            let layer = current.and_then(|was| self.file.block(self.file.find(s.block, was)?)).filter(|l| l.name() == "ViewLayer").or_else(|| s.list("view_layers").next());
            if let Some(l) = layer {
                let mut shown = HashSet::new();
                fn collect(from: &Thing, list: &str, shown: &mut HashSet<usize>, deep: usize) {
                    // (left out of this view, or hidden in it; and hidden in all of them)
                    for c in from.list(list).filter(|c| !c.flag("flag", 1 << 4 | 1 << 7) && deep < DEEP) {
                        if let Some(of) = c.to("collection").filter(|c| !c.flag("flag", 1)) {
                            shown.extend(of.list("gobject").filter_map(|o| Some(o.to("ob")?.block)));
                            collect(&c, "layer_collections", shown, deep + 1);
                        }
                    }
                }
                collect(&l, "layer_collections", &mut shown, 0);
                out = l.list("object_bases").filter(|b| !b.flag("flag", 1 << 8)).filter_map(|b| b.to("object")).filter(|o| shown.contains(&o.block) && !hidden(o)).collect();
            } else {
                let lay = s.whole("lay").unwrap_or(-1);
                out = s.list("base").filter(|b| b.flag("lay", lay)).filter_map(|b| b.to("object")).filter(|o| !hidden(o)).collect();
            }
        }
        let bodies = |o: &T| o.whole("type") == Some(1) || self.instance(o).is_some();
        // what is drawn as a frame only cuts holes into others: it is no part of the model
        let frame = |o: &T| matches!(o.whole("dt"), Some(1 | 2));
        if out.iter().any(|o| bodies(o) && !frame(o)) {
            out.retain(|o| !frame(o));
        } else if !out.iter().any(bodies) {
            // nothing is shown (a file of parts for other files): then everything there is
            out = blocks().filter(|t| &self.file.blocks[t.block].code[..2] == b"OB" && t.name() == "Object").collect();
        }
        out
    }

    /// The collection that is shown at the object's place.
    fn instance(&self, o: &T<'f, 'a>) -> Option<T<'f, 'a>> {
        o.to("dup_group").filter(|_| o.flag("transflag", 1 << 8))
    }

    /// Where an object stands.
    fn place(&self, o: &T, deep: usize) -> Place {
        if let Some(m) = o.floats::<16>("obmat") {
            return std::array::from_fn(|r| std::array::from_fn(|k| m[4 * r + k]));
        }
        // (since 4.1 it is no longer in the file)
        if let Some(p) = self.places.borrow().get(&o.block) {
            return *p;
        }
        let get = |name: &str, usual: f32| o.floats::<3>(name).unwrap_or([usual; 3]);
        let times = |a: V, b: V| -> V { std::array::from_fn(|k| a[k] * b[k]) };
        let plus = |a: V, b: V| -> V { std::array::from_fn(|k| a[k] + b[k]) };
        let mode = o.whole("rotmode").unwrap_or(1);
        let turn = |angles: &str, four: &str, axis: &str, angle: &str| match mode {
            0 => o.floats::<4>(four).map_or(HERE, |[w, x, y, z]| turned([x, y, z, w])),
            -1 => turned_around(get(axis, 0.0), o.floats::<1>(angle).map_or(0.0, |a| a[0].to_degrees())),
            _ => {
                const AXES: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
                let angles = get(angles, 0.0);
                AXES.get(mode as usize - 1).unwrap_or(&AXES[0]).iter().fold(HERE, |m, &k| {
                    let mut axis = [0.0; 3];
                    axis[k] = 1.0;
                    both(&m, &turned_around(axis, angles[k].to_degrees()))
                })
            }
        };
        let own = [
            scaled(times(get("size", 1.0), get("dscale", 1.0))),
            turn("rot", "quat", "rotAxis", "rotAngle"),
            turn("drot", "dquat", "drotAxis", "drotAngle"),
            moved(plus(get("loc", 0.0), get("dloc", 0.0))),
        ];
        let mut out = own.iter().fold(HERE, |a, b| both(&a, b));
        if let Some(parent) = o.to("parent").filter(|_| deep < 200) {
            if let Some(m) = o.floats::<16>("parentinv") {
                out = both(&out, &std::array::from_fn(|r| std::array::from_fn(|k| m[4 * r + k])));
            }
            // (held by a bone of a skeleton: at its end)
            if o.whole("partype") == Some(7) {
                out = both(&out, &self.bone(&parent, &o.text("parsubstr").unwrap_or_default()).unwrap_or(HERE));
            }
            out = both(&out, &self.place(&parent, deep + 1));
        }
        self.places.borrow_mut().insert(o.block, out);
        out
    }

    fn bone(&self, skeleton: &T, name: &str) -> Option<Place> {
        let posed = skeleton.to("pose")?.list("chanbase").find(|c| c.text("name").as_deref() == Some(name))?.floats::<16>("pose_mat")?;
        fn find(from: &Thing, list: &str, name: &str, deep: usize) -> Option<f32> {
            from.list(list).filter(|_| deep < 200).find_map(|b| if b.text("name").as_deref() == Some(name) { b.floats::<1>("length").map(|l| l[0]) } else { find(&b, "childbase", name, deep + 1) })
        }
        let length = find(&skeleton.to("data")?, "bonebase", name, 0).unwrap_or(0.0);
        let m: Place = std::array::from_fn(|r| std::array::from_fn(|k| posed[4 * r + k]));
        Some([m[0], m[1], m[2], std::array::from_fn(|k| m[3][k] + m[1][k] * length)])
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Materials
    // -----------------------------------------------------------------------------------------------------------------

    fn materials(&self, o: &T<'f, 'a>, body: &T<'f, 'a>) -> Vec<Look> {
        let (own, shared) = (o.each("mat"), body.each("mat"));
        // (each place says whether the object's own is meant, or that of the body, which other objects may have too)
        let mine = |i: usize| match o.bytes("matbits") {
            Some(b) => b.data.get(i).is_some_and(|b| *b != 0),
            None => i < 16 && o.flag("colbits", 1 << i),
        };
        (0..own.len().max(shared.len()))
            .map(|i| {
                let m = if mine(i) { own.get(i) } else { shared.get(i) }.copied().flatten();
                let Some(m) = m.filter(|m| m.name() == "Material") else { return Look::plain(PLAIN) };
                if let Some(l) = self.looks.borrow().get(&m.block) {
                    return l.clone();
                }
                let l = self.look(&m);
                self.looks.borrow_mut().insert(m.block, l.clone());
                l
            })
            .collect()
    }

    fn look(&self, m: &T<'f, 'a>) -> Look {
        let own = ["r", "g", "b"].map(|n| m.floats::<1>(n).map_or(0.8, |v| v[0]));
        // (before 2.5 a colour was what the screen showed)
        let mut look = Look::plain(if self.file.version < 250 { rgb_of(own) } else { seen(own) });
        let nodes = self.file.version >= 500 || m.flag("use_nodes", 0xff);
        if let Some(tree) = m.to("nodetree").filter(|_| nodes) {
            let net = Net::new(tree, None);
            let end = net.nodes().filter(|n| net.is(n, "ShaderNodeOutputMaterial"));
            // (of several the one that is marked as the one in use)
            if let Some(end) = end.max_by_key(|n| n.flag("flag", 1 << 6))
                && let Some((net, from)) = net.input(&end, &["Surface"]).and_then(|s| net.before(&s))
            {
                self.shader(net, &from, &mut look, 0);
            }
            return look;
        }
        self.old_pictures(m, &mut look);
        look
    }

    /// The pictures of a material before there were nodes.
    fn old_pictures(&self, m: &T<'f, 'a>, look: &mut Look) {
        let Some(f) = m.field("mtex") else { return };
        let (size, owner) = (self.file.pointer, self.file.blocks[m.block].owner);
        for i in 0..f.size / size {
            let was = word(self.file.data, m.at + f.at + i * size, size, self.file.big).unwrap_or(0);
            let Some(t) = self.file.find(owner, was).and_then(|b| self.file.block(b)) else { continue };
            // (a picture, laid on by a map, that changes the colour)
            let picture = t.to("tex").filter(|x| x.whole("type") == Some(8) && t.flag("texco", 16) && t.flag("mapto", 1)).and_then(|x| x.to("ima"));
            if let Some(image) = picture.and_then(|p| self.image(&p)) {
                look.picture = Some(Picture { image, tile: [Tile::Wrap; 2], holes: false });
                look.map = t.text("uvname").filter(|n| !n.is_empty());
                look.colour = PLAIN;
                return;
            }
        }
    }

    fn image(&self, i: &T<'f, 'a>) -> Option<std::sync::Arc<image::RgbaImage>> {
        let name = i.text("name").or_else(|| i.text("filepath"))?;
        // (`//`: beside this file)
        let name = name.trim_start_matches("//");
        let packed = i.to("packedfile").or_else(|| i.list("packedfiles").next()?.to("packedfile"));
        if let Some(b) = packed.and_then(|p| p.bytes("data")) {
            return self.near.kept(&format!("#{:p}", b.data.as_ptr()), || decode(b.data, name));
        }
        self.near.picture(name)
    }

    /// What a shader shows. `false`: nothing (it is see-through).
    fn shader(&self, net: &Net<'f, 'a, '_>, n: &T<'f, 'a>, look: &mut Look, deep: usize) -> bool {
        if deep > DEEP || net.is(n, "ShaderNodeBsdfTransparent") || net.is(n, "ShaderNodeHoldout") {
            return false;
        }
        if net.is(n, "ShaderNodeGroup") {
            let Some(inner) = n.to("id").filter(|t| t.name() == "bNodeTree").map(|t| Net::new(t, Some((net, *n)))) else { return false };
            let end = inner.nodes().find(|n| inner.is(n, "NodeGroupOutput"));
            return end.is_some_and(|e| e.list("inputs").filter_map(|s| inner.before(&s)).any(|(net, b)| self.shader(net, &b, look, deep + 1)));
        }
        if let Some(s) = net.input(n, &["Base Color", "Color"]) {
            if let Some((net_of, from)) = net.before(&s)
                && self.colour(net_of, &from, look, deep + 1)
            {
                // the see-through places of the same picture are holes in the body
                if let (Some(p), Some((_, a))) = (&mut look.picture, net.input(n, &["Alpha"]).and_then(|a| net.before(&a))) {
                    p.holes = a.at == from.at && net.is(&a, "ShaderNodeTexImage");
                }
            } else if let Some(c) = net.value(&s) {
                look.colour = c;
            }
            return true;
        }
        n.list("inputs").filter_map(|s| net.before(&s)).any(|(net, b)| self.shader(net, &b, look, deep + 1))
    }

    /// The colour that comes out of a node; `false` when it is one that has to be worked out for every place.
    fn colour(&self, net: &Net<'f, 'a, '_>, n: &T<'f, 'a>, look: &mut Look, deep: usize) -> bool {
        if deep > DEEP {
            return false;
        }
        if net.is(n, "ShaderNodeTexImage") {
            let Some(image) = n.to("id").and_then(|i| self.image(&i)) else { return false };
            let tile = match n.to("storage").and_then(|s| s.whole("extension")) {
                Some(1 | 2) => Tile::Clamp,
                Some(3) => Tile::Mirror,
                _ => Tile::Wrap,
            };
            look.picture = Some(Picture { image, tile: [tile; 2], holes: false });
            look.colour = PLAIN;
            let mut from = net.input(n, &["Vector"]).and_then(|s| net.before(&s));
            for _ in 0..DEEP {
                let Some((net, m)) = from else { break };
                if net.is(&m, "ShaderNodeUVMap") {
                    look.map = m.to("storage").and_then(|s| s.text("uv_map")).filter(|n| !n.is_empty());
                } else if net.is(&m, "ShaderNodeMapping") {
                    let three = |name: &str| net.input(&m, &[name]).and_then(|s| s.to("default_value")?.floats::<3>("value"));
                    (look.scale, look.offset) = (three("Scale").unwrap_or([1.0; 3]), three("Location").unwrap_or([0.0; 3]));
                }
                from = net.input(&m, &["Vector", "Input"]).and_then(|s| net.before(&s));
            }
            return true;
        }
        if net.is(n, "ShaderNodeVertexColor") || net.is(n, "ShaderNodeAttribute") {
            let s = n.to("storage");
            look.painted = Some(s.and_then(|s| s.text("layer_name").or_else(|| s.text("name"))).unwrap_or_default());
            look.colour = PLAIN;
            return true;
        }
        if net.is(n, "ShaderNodeRGB") {
            let c = n.list("outputs").next().and_then(|s| net.value(&s));
            look.colour = c.unwrap_or(look.colour);
            return c.is_some();
        }
        // one that changes or mixes colours: the first of them that is known
        let colours = || n.list("inputs").filter(|s| s.whole("type") == Some(2));
        if colours().filter_map(|s| net.before(&s)).any(|(net, b)| self.colour(net, &b, look, deep + 1)) {
            return true;
        }
        let mix = n.text("idname").is_some_and(|k| k.starts_with("ShaderNodeMix"));
        let c = colours().filter(|_| mix).find_map(|s| net.value(&s));
        look.colour = c.unwrap_or(look.colour);
        c.is_some()
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Bodies
    // -----------------------------------------------------------------------------------------------------------------

    fn draw(&self, objects: &[T<'f, 'a>], at: &Place, canvas: &mut Canvas, deep: usize) -> Result<(), Error> {
        let mut known: HashMap<usize, Rc<Shape>> = HashMap::new();
        for o in objects {
            self.near.go_on()?;
            let place = both(&self.place(o, 0), at);
            if let Some(of) = self.instance(o).filter(|_| deep < 6) {
                let mut inside = Vec::new();
                fn all<'f, 'a>(of: &Thing<'f, 'a>, into: &mut Vec<Thing<'f, 'a>>, deep: usize) {
                    into.extend(of.list("gobject").filter_map(|g| g.to("ob")).filter(|o| !o.flag("restrictflag", 1)));
                    of.list("children").filter_map(|c| c.to("collection")).filter(|c| !c.flag("flag", 1) && deep < DEEP).for_each(|c| all(&c, into, deep + 1));
                }
                all(&of, &mut inside, 0);
                let from = of.floats::<3>("dupli_ofs").unwrap_or([0.0; 3]);
                self.draw(&inside, &both(&moved(from.map(|v| -v)), &place), canvas, deep + 1)?;
            }
            let Some(body) = o.to("data").filter(|b| o.whole("type") == Some(1) && b.name() == "Mesh") else { continue };
            let looks = self.materials(o, &body);
            let changed = o.list("modifiers").next().is_some();
            // (objects that share a body share it here as well, unless one does something to it)
            let shape = match known.get(&body.block).filter(|_| !changed) {
                Some(s) => s.clone(),
                None => {
                    let map = looks.iter().find_map(|l| l.map.as_deref());
                    // (a body without a material that was painted is shown as it was painted)
                    let painted = looks.iter().find_map(|l| l.painted.as_deref()).or(looks.is_empty().then_some(""));
                    let Some(mut s) = body_of(&body, map, painted, self.near)? else { continue };
                    if changed {
                        s = self.modified(o, s)?;
                    }
                    let s = Rc::new(s);
                    if !changed {
                        known.insert(body.block, s.clone());
                    }
                    s
                }
            };
            show(&shape, &place, &looks, self.near, canvas)?;
        }
        Ok(())
    }

    fn modified(&self, o: &T<'f, 'a>, mut s: Shape) -> Result<Shape, Error> {
        for m in o.list("modifiers") {
            self.near.go_on()?;
            // (those that are switched off for the view)
            if m.part("modifier").is_some_and(|m| !m.flag("mode", 1)) {
                continue;
            }
            let from_here = |other: T| Some(both(&self.place(o, 0), &undone(&self.place(&other, 0))?));
            match m.name() {
                "MirrorModifierData" => {
                    let flag = m.whole("flag").unwrap_or(0);
                    // (the first versions had one axis, and no signs for them)
                    let axes = if flag >> 3 & 7 == 0 && self.file.version < 245 { 1 << m.whole("axis").unwrap_or(0).clamp(0, 2) } else { flag >> 3 & 7 };
                    let to = m.to("mirror_ob").and_then(from_here);
                    let near = m.floats::<1>("tolerance").map(|t| t[0]).filter(|_| flag & 1 << 7 == 0);
                    (0..3).filter(|k| axes >> k & 1 == 1).for_each(|k| s.mirrored(k, to.as_ref(), near));
                }
                "ArrayModifierData" => {
                    let how = m.whole("offset_type").unwrap_or(0);
                    let mut step = HERE;
                    if let Some(p) = m.to("offset_ob").filter(|_| how & 4 != 0) {
                        step = undone(&self.place(o, 0)).map_or(HERE, |back| both(&self.place(&p, 0), &back));
                    }
                    let size = s.size();
                    let (fixed, by_size) = (m.floats::<3>("offset").unwrap_or([0.0; 3]), m.floats::<3>("scale").unwrap_or([0.0; 3]));
                    let by: V = std::array::from_fn(|k| if how & 1 != 0 { fixed[k] } else { 0.0 } + if how & 2 != 0 { by_size[k] * size[k] } else { 0.0 });
                    step = both(&step, &moved(by));
                    let far = step[3].iter().map(|v| v * v).sum::<f32>().sqrt();
                    let n = match (m.whole("fit_type"), m.floats::<1>("length")) {
                        (Some(1), Some([length])) if far > 1e-6 => ((length + 1e-6) / far) as usize + 1,
                        _ => m.whole("count").unwrap_or(1).max(1) as usize,
                    };
                    s.repeated(n, &step);
                }
                "SubsurfModifierData" => {
                    let levels = m.whole("levels").unwrap_or(1).clamp(0, 6) as usize;
                    s = s.smoothed(levels, m.whole("subdivType") != Some(1), self.near)?;
                }
                _ => {}
            }
        }
        Ok(s)
    }
}

/// The nodes of a material, or of a group of them.
struct Net<'f, 'a, 'n> {
    tree: T<'f, 'a>,
    /// By the address of an input: the node before it, and which output of that.
    links: HashMap<u64, (T<'f, 'a>, Option<T<'f, 'a>>)>,
    /// For a group: the node that stands for it, and where.
    outer: Option<(&'n Net<'f, 'a, 'n>, T<'f, 'a>)>,
}

impl<'f, 'a, 'n> Net<'f, 'a, 'n> {
    fn new(tree: T<'f, 'a>, outer: Option<(&'n Net<'f, 'a, 'n>, T<'f, 'a>)>) -> Self {
        let address = |l: &T, name: &str| word(l.file.data, l.at + l.field(name)?.at, l.file.pointer, l.file.big);
        let links = tree.list("links").filter_map(|l| Some((address(&l, "tosock")?, (l.to("fromnode")?, l.to("fromsock"))))).collect();
        Net { tree, links, outer }
    }

    fn nodes(&self) -> impl Iterator<Item = T<'f, 'a>> + use<'f, 'a> {
        self.tree.list("nodes")
    }

    fn is(&self, n: &T, kind: &str) -> bool {
        n.text("idname").as_deref() == Some(kind)
    }

    fn input(&self, n: &T<'f, 'a>, names: &[&str]) -> Option<T<'f, 'a>> {
        n.list("inputs").find(|s| s.text("name").is_some_and(|n| names.contains(&n.as_str())))
    }

    /// Where the value of an input comes from: a node and the net it is in, or else an input that has its own value. (Past the nodes
    /// that only lead a wire around others, and out of a group to what is put into it.)
    fn source<'s>(&'s self, socket: &T<'f, 'a>) -> (&'s Net<'f, 'a, 'n>, Result<T<'f, 'a>, T<'f, 'a>>) {
        let mut at = *socket;
        for _ in 0..DEEP {
            let Some((n, out)) = self.links.get(&at.was()) else { break };
            if self.is(n, "NodeReroute") {
                let Some(before) = n.list("inputs").next() else { break };
                at = before;
            } else if self.is(n, "NodeGroupInput") {
                let same = |s: &T| out.is_some_and(|o| s.text("identifier") == o.text("identifier"));
                return match self.outer.and_then(|(net, group)| Some((net, group.list("inputs").find(same)?))) {
                    Some((net, s)) => net.source(&s),
                    None => (self, Err(at)),
                };
            } else {
                return (self, Ok(*n));
            }
        }
        (self, Err(at))
    }

    fn before<'s>(&'s self, socket: &T<'f, 'a>) -> Option<(&'s Net<'f, 'a, 'n>, T<'f, 'a>)> {
        let (net, n) = self.source(socket);
        Some((net, n.ok()?))
    }

    fn value(&self, socket: &T<'f, 'a>) -> Option<u32> {
        // (behind a node that is not understood: what the input would have without it)
        let own = self.source(socket).1.err().unwrap_or(*socket);
        let v = own.to("default_value").filter(|v| v.name() == "bNodeSocketValueRGBA")?;
        v.floats::<3>("value").map(seen)
    }
}

/// One of the lists a body has for its points, edges, corners or faces.
struct Layer<'f, 'a> {
    /// As the older files number them.
    kind: i64,
    bytes: Bytes<'f, 'a>,
    /// One value for all of them.
    single: bool,
}

#[derive(Clone, Copy)]
enum Of {
    Points,
    Edges,
    Faces,
    Corners,
}

/// Numbers of the kinds of lists.
mod kind {
    pub const OLD_FACE: i64 = 5;
    pub const WHOLE: i64 = 11;
    pub const OLD_UV: i64 = 16;
    pub const BYTE_COLOUR: i64 = 17;
    pub const FLOAT: i64 = 10;
    pub const COLOUR: i64 = 47;
    pub const THREE: i64 = 48;
    pub const TWO: i64 = 49;
}

/// The lists of some kinds: the one of this name, or without a name the one in use.
fn layer<'f, 'a>(body: &T<'f, 'a>, of: Of, kinds: &[i64], name: Option<&str>) -> Option<Layer<'f, 'a>> {
    let (old, number) = match of {
        Of::Points => ("vdata", 0),
        Of::Edges => ("edata", 1),
        Of::Faces => ("pdata", 2),
        Of::Corners => ("ldata", 3),
    };
    // (since 5.0)
    if let Some(store) = body.part("attribute_storage") {
        let all = store.all("dna_attributes").filter(|a| a.whole("domain") == Some(number)).filter_map(|a| {
            let kind = match a.whole("data_type")? {
                3 => kind::WHOLE,
                5 => kind::FLOAT,
                6 => kind::TWO,
                7 => kind::THREE,
                9 => kind::BYTE_COLOUR,
                10 => kind::COLOUR,
                _ => return None,
            };
            let single = a.whole("storage_type") == Some(1);
            kinds.contains(&kind).then_some((a, kind, single))
        });
        let mut all: Vec<_> = all.collect();
        let usual = if kinds.contains(&kind::TWO) { "default_uv_map_attribute" } else { "default_color_attribute" };
        let name = name.map(str::to_string).or_else(|| body.text(usual));
        if let Some(i) = all.iter().position(|(a, ..)| a.text("name") == name) {
            all.swap(0, i);
        } else if name.is_some() && matches!(of, Of::Points | Of::Faces | Of::Edges) {
            all.clear();
        }
        if let Some((a, kind, single)) = all.into_iter().next() {
            return Some(Layer { kind, bytes: a.to("data")?.bytes("data")?, single });
        }
    }
    let all: Vec<T> = body.part(old)?.all("layers").filter(|l| l.whole("type").is_some_and(|k| kinds.contains(&k))).collect();
    let named = name.and_then(|n| all.iter().find(|l| l.text("name").as_deref() == Some(n)));
    let found = match (named, name) {
        (Some(l), _) => l,
        // (a name of points and faces says what they are: another list is something else)
        (None, Some(_)) if !matches!(of, Of::Corners) => return None,
        _ => all.get(all.first()?.whole("active_rnd").unwrap_or(0) as usize).or(all.first())?,
    };
    Some(Layer { kind: found.whole("type")?, bytes: found.bytes("data")?, single: false })
}

/// What Blender calls an index into the structures of an old list.
struct Stride {
    size: usize,
    at: usize,
}

fn stride(file: &File, name: &str, field: &str) -> Option<Stride> {
    let s = file.structs.iter().find(|s| s.name == name)?;
    Some(Stride { size: s.size, at: s.fields.iter().find(|f| f.name == field)?.at }).filter(|s| s.size > 0)
}

/// Reads a body: `map` and `painted` name what is laid on it.
fn body_of(body: &T, map: Option<&str>, painted: Option<&str>, near: &Near) -> Result<Option<Shape>, Error> {
    let file = body.file;
    let count = |name: &str| body.whole(name).unwrap_or(0).max(0) as usize;
    let mut s = Shape::default();
    // where the points are
    if let Some(l) = layer(body, Of::Points, &[kind::THREE], Some("position")) {
        s.points = (0..count("totvert").min(l.bytes.data.len() / 12)).filter_map(|i| l.bytes.floats(12 * i)).collect();
    } else if let Some((at, b)) = stride(file, "MVert", "co").zip(body.bytes("mvert").or_else(|| layer(body, Of::Points, &[0], None).map(|l| l.bytes))) {
        s.points = (0..count("totvert").min(b.data.len() / at.size)).filter_map(|i| b.floats(at.size * i + at.at)).collect();
    }
    near.go_on()?;
    let (faces, corners) = (count("totpoly"), count("totloop"));
    let old = |name: &str| body.bytes(name);
    if faces > 0 {
        // the points of the corners
        if let Some(l) = layer(body, Of::Corners, &[kind::WHOLE], Some(".corner_vert")).filter(|l| l.bytes.data.len() >= 4 * corners) {
            s.corners = (0..corners).map(|i| l.bytes.whole(i).unwrap_or(-1) as u32).collect();
        } else if let Some((at, b)) = stride(file, "MLoop", "v").zip(old("mloop").or_else(|| layer(body, Of::Corners, &[26], None).map(|l| l.bytes))) {
            s.corners = (0..corners.min(b.data.len() / at.size)).map(|i| word(b.data, at.size * i + at.at, 4, file.big).map_or(u32::MAX, |v| v as u32)).collect();
        }
        // (from here on there are as many of everything as was really there: the counts may be wrong)
        let corners = s.corners.len();
        // and which of them each face has
        if let Some(b) = old("poly_offset_indices") {
            s.ends = (1..=faces).filter_map(|i| b.whole(i)).map(|v| v as u32).collect();
        } else if let Some(b) = old("mpoly").or_else(|| layer(body, Of::Faces, &[25], None).map(|l| l.bytes))
            && let (Some(first), Some(many), Some(m)) = (stride(file, "MPoly", "loopstart"), stride(file, "MPoly", "totloop"), stride(file, "MPoly", "mat_nr"))
        {
            let get = |i: usize, s: &Stride, size: usize| word(b.data, s.size * i + s.at, size, file.big).unwrap_or(0) as usize;
            // (they are in order in every file: one where they are not is left out by `sound`)
            let faces = faces.min(b.data.len() / m.size);
            s.ends = (0..faces).map(|i| (get(i, &first, 4) + get(i, &many, 4)) as u32).collect();
            s.materials = (0..faces).map(|i| get(i, &m, 2) as u16).collect();
        }
        let faces = s.ends.len();
        if let Some(l) = layer(body, Of::Faces, &[kind::WHOLE], Some("material_index")) {
            s.materials = (0..faces).map(|i| l.bytes.whole(if l.single { 0 } else { i }).unwrap_or(0) as u16).collect();
        }
        if let Some(l) = layer(body, Of::Corners, &[kind::TWO, kind::OLD_UV], map) {
            let size = if l.kind == kind::TWO { 8 } else { stride(file, "MLoopUV", "uv").map_or(12, |s| s.size) };
            s.uv = (0..corners).map(|i| l.bytes.floats(size * i).unwrap_or([0.0; 2])).collect();
        }
        if let Some(name) = painted {
            let kinds = [kind::BYTE_COLOUR, kind::COLOUR];
            let name = Some(name).filter(|n| !n.is_empty());
            let at = ["r", "g", "b"].map(|c| stride(file, "MLoopCol", c).map(|s| s.at));
            let at = if let [Some(r), Some(g), Some(b)] = at { [r, g, b] } else { [0, 1, 2] };
            let get = |l: &Layer, i: usize| {
                if l.kind == kind::COLOUR {
                    return l.bytes.floats::<3>(16 * i).map_or(PLAIN, seen);
                }
                l.bytes.data.get(4 * i..4 * i + 4).map_or(PLAIN, |c| rgb(at.map(|k| c[k])))
            };
            let by_point = layer(body, Of::Points, &kinds, name);
            if let Some(l) = layer(body, Of::Corners, &kinds, name).filter(|_| by_point.is_none() || name.is_none()) {
                s.colours = (0..corners).map(|i| get(&l, i)).collect();
            } else if let Some(l) = by_point {
                s.colours = s.corners.iter().map(|p| get(&l, *p as usize)).collect();
            }
        }
        near.go_on()?;
        // the edges that stay sharp
        let mut sharp = |a: Option<u64>, b: Option<u64>, how: f32| {
            if let (Some(a), Some(b)) = (a, b)
                && how > 0.0
            {
                s.sharp.insert((a.min(b) as u32, a.max(b) as u32), how * how * 10.0);
            }
        };
        let edges = count("totedge").min(file.data.len());
        let crease = layer(body, Of::Edges, &[kind::FLOAT], Some("crease_edge"));
        if let Some((l, ends)) = crease.zip(edge_ends(body)) {
            (0..edges).for_each(|i| sharp(word(ends.data, 8 * i, 4, file.big), word(ends.data, 8 * i + 4, 4, file.big), l.bytes.floats::<1>(if l.single { 0 } else { 4 * i }).map_or(0.0, |v| v[0])));
        } else if let (Some(b), Some(at), Some(v1), Some(v2)) = (old("medge"), stride(file, "MEdge", "crease"), stride(file, "MEdge", "v1"), stride(file, "MEdge", "v2")) {
            let one = |i: usize, s: &Stride| word(b.data, s.size * i + s.at, 4, file.big);
            (0..edges).for_each(|i| sharp(one(i, &v1), one(i, &v2), b.data.get(at.size * i + at.at).map_or(0.0, |c| *c as f32 / 255.0)));
        }
    } else if let (Some(b), Some(m)) = (old("mface"), stride(file, "MFace", "mat_nr")) {
        // before 2.63 a face had three or four corners
        let v = ["v1", "v2", "v3", "v4"].map(|n| stride(file, "MFace", n).map_or(0, |s| s.at));
        let wide = file.structs.iter().find(|s| s.name == "MFace").and_then(|s| s.fields.iter().find(|f| f.name == "mat_nr")).map_or(1, |f| f.size);
        let on = body.bytes("mtface").map(|b| (b, "MTFace")).or_else(|| body.bytes("tface").map(|b| (b, "TFace"))).or_else(|| {
            let all: Vec<T> = body.part("fdata")?.all("layers").filter(|l| l.whole("type") == Some(kind::OLD_FACE)).collect();
            Some((all.iter().find(|l| map.is_some() && l.text("name").as_deref() == map).or(all.first())?.bytes("data")?, "MTFace"))
        });
        let on = on.and_then(|(b, name)| Some((b, stride(file, name, "uv")?)));
        for i in 0..count("totface").min(b.data.len() / m.size) {
            let p = v.map(|at| word(b.data, m.size * i + at, 4, file.big).map_or(u32::MAX, |v| v as u32));
            // (the last one is 0 when there are three)
            let n = if p[3] == 0 { 3 } else { 4 };
            s.corners.extend_from_slice(&p[..n]);
            s.ends.push(s.corners.len() as u32);
            s.materials.push(word(b.data, m.size * i + m.at, wide, file.big).unwrap_or(0) as u16);
            if let Some((b, at)) = &on {
                s.uv.extend((0..n).map(|k| b.floats(at.size * i + at.at + 8 * k).unwrap_or([0.0; 2])));
            }
        }
    }
    near.go_on()?;
    Ok(Some(s).filter(|s| !s.ends.is_empty() && s.sound()))
}

/// The two points of each edge, where they are a list of their own.
fn edge_ends<'f, 'a>(body: &T<'f, 'a>) -> Option<Bytes<'f, 'a>> {
    if let Some(store) = body.part("attribute_storage")
        && let Some(a) = store.all("dna_attributes").find(|a| a.text("name").as_deref() == Some(".edge_verts"))
    {
        return a.to("data")?.bytes("data");
    }
    body.part("edata")?.all("layers").find(|l| l.text("name").as_deref() == Some(".edge_verts"))?.bytes("data")
}

fn show(s: &Shape, place: &Place, looks: &[Look], near: &Near, canvas: &mut Canvas) -> Result<(), Error> {
    let of = |f: usize| s.materials.get(f).copied().unwrap_or(0) as usize;
    let pictures = !s.uv.is_empty() && looks.iter().any(|l| l.picture.is_some());
    let painted = !s.colours.is_empty() && (looks.is_empty() || looks.iter().any(|l| l.painted.is_some()));
    if !pictures && !painted && looks.len() <= 16 && (0..s.ends.len()).all(|f| s.face(f).len() <= 4) {
        // (one colour a face: made by all threads, as a scan of millions is)
        for l in 0..looks.len().max(1) {
            let last = l + 1 >= looks.len();
            canvas.many(2 * s.ends.len(), looks.get(l).map_or(PLAIN, |l| l.colour), |t| {
                let (f, second) = (t / 2, t % 2);
                let c = &s.corners[s.face(f)];
                if !(of(f) == l || last && of(f) > l) || c.len() < 3 + second {
                    return None;
                }
                Some([c[0], c[1 + second], c[2 + second]].map(|p| put(place, s.points[p as usize])))
            })?;
        }
        return Ok(());
    }
    let mut at = Vec::new();
    for f in 0..s.ends.len() {
        if f % 4096 == 0 {
            near.go_on()?;
        }
        let r = s.face(f);
        at.clear();
        at.extend(s.corners[r.clone()].iter().map(|p| put(place, s.points[*p as usize])));
        let look = looks.get(of(f)).or(looks.last());
        let mut skin = Skin::plain(look.map_or(PLAIN, |l| l.colour));
        let laid: Vec<[f32; 2]>;
        match look {
            Some(Look { picture: Some(p), scale, offset, .. }) if !s.uv.is_empty() => {
                laid = s.uv[r.clone()].iter().map(|uv| std::array::from_fn(|k| uv[k] * scale[k] + offset[k])).collect();
                skin.picture = Some((p, &laid));
            }
            Some(Look { picture: Some(p), .. }) => {
                // nothing says how the picture lies on it: its colour in the mean
                let few = p.image.pixels().step_by(p.image.len() / 4 / 256 + 1);
                skin.colour = mixed(few.map(|c| (rgb([c[0], c[1], c[2]]), 1.0)));
            }
            Some(Look { painted: None, .. }) => {}
            _ if !s.colours.is_empty() => skin.corners = Some(&s.colours[r.clone()]),
            _ => {}
        }
        canvas.face(&at, skin)?;
    }
    Ok(())
}

pub fn read(data: &[u8], near: &Near, max: u64) -> Result<Found, Error> {
    let unpacked;
    let data = if data.starts_with(&zstd::MAGIC) {
        unpacked = zstd::unpack(data, max as usize, false, near.cancel)?;
        &unpacked
    } else if data.starts_with(GZIP) {
        let (mut out, mut from) = (Vec::new(), flate2::read::MultiGzDecoder::new(data));
        while (&mut from).take(1 << 20).read_to_end(&mut out).map_err(|_| Error::Unsupported)? > 0 {
            near.go_on()?;
            if out.len() as u64 > max {
                return Err(Error::TooBig);
            }
        }
        unpacked = out;
        &unpacked
    } else {
        data
    };
    if !data.starts_with(MAGIC) {
        return Err(Error::Empty);
    }
    let file = File::read(data).ok_or(Error::Unsupported)?;
    near.go_on()?;
    let scene = Scene { file: &file, near, places: RefCell::default(), looks: RefCell::default() };
    let mut canvas = Canvas::new(max, near.cancel);
    scene.draw(&scene.objects(), &HERE, &mut canvas, 0)?;
    canvas.finish()
}

/// The small picture of the scene that Blender saves at the beginning of the file.
pub fn saved_picture(mut file: impl Read) -> Option<image::DynamicImage> {
    // (it is 128 x 128 pixels, right behind the head)
    const ENOUGH: u64 = 256 << 10;
    let mut start = Vec::new();
    (&mut file).take(ENOUGH).read_to_end(&mut start).ok()?;
    if start.starts_with(GZIP) {
        let mut out = Vec::new();
        // (it ends in the middle: what came before that is good)
        let _ = flate2::read::GzDecoder::new(&start[..]).take(ENOUGH).read_to_end(&mut out);
        start = out;
    } else if start.starts_with(&zstd::MAGIC) {
        start = zstd::unpack(&start, 64 << 20, true, &Default::default()).ok()?;
    }
    let (pointer, big, _, new, begin) = head(&start)?;
    let mut out = None;
    walk(&start, pointer, big, new, begin, |code, _, _, len, _, at| {
        if &code == b"TEST" {
            out = (|| {
                let (w, h) = (word(&start, at, 4, big)? as u32, word(&start, at + 4, 4, big)? as u32);
                let n = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
                let pixels = start.get(at + 8..at + 8 + n).filter(|_| n > 0 && n + 8 <= len)?;
                // (nothing was drawn: a file that was saved without a window)
                pixels.iter().any(|b| *b != 0).then_some(())?;
                Some(image::DynamicImage::from(image::RgbaImage::from_raw(w, h, pixels.to_vec())?).flipv())
            })();
        }
        // (behind it comes the scene)
        &code == b"REND"
    });
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;

    /// Writes a small file as Blender does: `structs` as in its own description, then the blocks.
    struct Maker {
        structs: Vec<(String, Vec<(String, String)>)>,
        out: Vec<u8>,
        new: bool,
    }

    const SIZES: [(&str, usize); 6] = [("char", 1), ("short", 2), ("int", 4), ("float", 4), ("int8_t", 1), ("void", 0)];

    impl Maker {
        fn new(head: &str, structs: &str) -> Maker {
            let structs = structs.lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| {
                let (name, fields) = l.split_once(':').unwrap();
                (name.to_string(), fields.split(';').map(|f| f.trim().split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).unwrap()).collect())
            });
            Maker { structs: structs.collect(), out: head.as_bytes().to_vec(), new: head.len() > 12 }
        }

        fn size(&self, kind: &str) -> usize {
            SIZES.iter().find(|(n, _)| *n == kind).map_or_else(|| self.structs.iter().find(|(n, _)| n == kind).unwrap().1.iter().map(|(k, n)| self.field(k, n)).sum(), |s| s.1)
        }

        fn field(&self, kind: &str, name: &str) -> usize {
            let times: usize = name.split('[').skip(1).map(|p| p.trim_end_matches(']').parse::<usize>().unwrap()).product();
            times * if name.starts_with('*') { 8 } else { self.size(kind) }
        }

        /// The place of a value: `part.name` for one in a part.
        fn at(&self, kind: &str, path: &str) -> usize {
            let (first, rest) = path.split_once('.').map_or((path, None), |(a, b)| (a, Some(b)));
            let mut at = 0;
            for (k, n) in &self.structs.iter().find(|(n, _)| n == kind).unwrap().1 {
                if n.trim_start_matches('*').split('[').next() == Some(first) {
                    return at + rest.map_or(0, |r| self.at(k, r));
                }
                at += self.field(k, n);
            }
            panic!("{kind}.{path}");
        }

        fn raw(&mut self, code: &str, was: u64, kind: usize, count: usize, data: &[u8]) {
            let mut code = code.as_bytes().to_vec();
            code.resize(4, 0);
            self.out.extend(code);
            if self.new {
                self.out.extend((kind as u32).to_le_bytes());
                [was, data.len() as u64, count as u64].iter().for_each(|v| self.out.extend(v.to_le_bytes()));
            } else {
                self.out.extend((data.len() as u32).to_le_bytes());
                self.out.extend(was.to_le_bytes());
                [kind, count].iter().for_each(|v| self.out.extend((*v as u32).to_le_bytes()));
            }
            self.out.extend(data);
        }

        /// A block of structures; the values of each as bytes.
        fn block(&mut self, code: &str, was: u64, kind: &str, all: &[&[(&str, Vec<u8>)]]) {
            let size = self.size(kind);
            let mut data = vec![0; size * all.len()];
            for (i, values) in all.iter().enumerate() {
                for (path, v) in *values {
                    data[i * size + self.at(kind, path)..][..v.len()].copy_from_slice(v);
                }
            }
            let i = self.structs.iter().position(|(n, _)| n == kind).unwrap();
            self.raw(code, was, i, all.len(), &data);
        }

        fn finish(mut self) -> Vec<u8> {
            let mut names: Vec<String> = Vec::new();
            let mut types: Vec<String> = SIZES.iter().map(|s| s.0.to_string()).chain(self.structs.iter().map(|s| s.0.clone())).collect();
            let mut structs = Vec::new();
            for (kind, fields) in &self.structs {
                let of = |t: &str, types: &mut Vec<String>| types.iter().position(|x| x == t).unwrap_or_else(|| { types.push(t.to_string()); types.len() - 1 }) as u16;
                structs.extend(of(kind, &mut types).to_le_bytes());
                structs.extend((fields.len() as u16).to_le_bytes());
                for (k, n) in fields {
                    structs.extend(of(k, &mut types).to_le_bytes());
                    structs.extend((names.len() as u16).to_le_bytes());
                    names.push(n.clone());
                }
            }
            let mut d = b"SDNA".to_vec();
            let part = |d: &mut Vec<u8>, name: &str| {
                d.resize(d.len().next_multiple_of(4), 0);
                d.extend(name.as_bytes());
            };
            for (name, list) in [("NAME", &names), ("TYPE", &types)] {
                part(&mut d, name);
                d.extend((list.len() as u32).to_le_bytes());
                list.iter().for_each(|n| d.extend([n.as_bytes(), &[0]].concat()));
            }
            part(&mut d, "TLEN");
            types.iter().for_each(|t| d.extend((if self.structs.iter().any(|s| s.0 == *t) || SIZES.iter().any(|s| s.0 == t) { self.size(t) } else { 0 } as u16).to_le_bytes()));
            part(&mut d, "STRC");
            d.extend((self.structs.len() as u32).to_le_bytes());
            d.extend(structs);
            d.resize(d.len().next_multiple_of(4), 0);
            self.raw("DNA1", 1, 0, 1, &d);
            self.raw("ENDB", 0, 0, 0, &[]);
            self.out
        }
    }

    fn p(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn i(v: &[i32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn h(v: i16) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn f(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn t(v: &str) -> Vec<u8> {
        v.as_bytes().to_vec()
    }

    fn open(data: &[u8]) -> Result<Found, Error> {
        read(data, &Near::new(None, &AtomicBool::new(false), 1 << 24), 1 << 24)
    }

    fn size(tris: &[crate::Tri]) -> [f32; 6] {
        std::array::from_fn(|k| tris.iter().flatten().map(|p| p[k / 2]).fold(if k % 2 == 0 { f32::MAX } else { f32::MIN }, if k % 2 == 0 { f32::min } else { f32::max }))
    }

    const SQUARE: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];

    /// Version 2.79: layers, a matrix in the object, the lists of old, a material without nodes, a mirror.
    fn old_file() -> Vec<u8> {
        let mut m = Maker::new(
            "BLENDER-v279",
            "ID: char name[8]
             ListBase: void *first; void *last
             FileGlobal: Scene *curscene
             Scene: ID id; ListBase base; int lay; int pad
             Base: Base *next; int lay; int flag; Object *object
             Object: ID id; short type; short restrictflag; int pad; void *data; ListBase modifiers; Material **mat; char *matbits; float obmat[4][4]
             Mesh: ID id; Material **mat; MPoly *mpoly; MLoop *mloop; MVert *mvert; int totvert; int totpoly; int totloop; int pad
             MVert: float co[3]; int pad
             MPoly: int loopstart; int totloop; short mat_nr; short pad
             MLoop: int v; int e
             Material: ID id; float r; float g; float b; int pad
             ModifierData: ModifierData *next; int type; int mode
             MirrorModifierData: ModifierData modifier; short axis; short flag; float tolerance",
        );
        m.block("GLOB", 90, "FileGlobal", &[&[("curscene", p(100))]]);
        m.block("SC", 100, "Scene", &[&[("base.first", p(200)), ("lay", i(&[1]))]]);
        // (the second is on a layer that is not shown)
        m.block("DATA", 200, "Base", &[&[("next", p(201)), ("lay", i(&[1])), ("object", p(300))]]);
        m.block("DATA", 201, "Base", &[&[("lay", i(&[2])), ("object", p(301))]]);
        let at = |x: f32| f(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, 0.0, 0.0, 1.0]);
        m.block("OB", 300, "Object", &[&[("type", h(1)), ("data", p(400)), ("obmat", at(10.0)), ("modifiers.first", p(500))]]);
        m.block("DATA", 500, "MirrorModifierData", &[&[("modifier.mode", i(&[1])), ("flag", h(1 << 3)), ("tolerance", f(&[0.01]))]]);
        m.block("OB", 301, "Object", &[&[("type", h(1)), ("data", p(400)), ("obmat", at(90.0))]]);
        // (another object's piece at the same address as one of the first)
        m.block("DATA", 500, "Base", &[&[]]);
        m.block("ME", 400, "Mesh", &[&[("mat", p(600)), ("mpoly", p(601)), ("mloop", p(602)), ("mvert", p(603)), ("totvert", i(&[4])), ("totpoly", i(&[1])), ("totloop", i(&[4]))]]);
        m.raw("DATA", 600, 0, 1, &p(700));
        m.block("DATA", 601, "MPoly", &[&[("totloop", i(&[4]))]]);
        m.block("DATA", 602, "MLoop", &[&[("v", i(&[0]))], &[("v", i(&[1]))], &[("v", i(&[2]))], &[("v", i(&[3]))]]);
        let v: Vec<[(&str, Vec<u8>); 1]> = SQUARE.chunks(3).map(|c| [("co", f(c))]).collect();
        m.block("DATA", 603, "MVert", &v.iter().map(|v| &v[..]).collect::<Vec<_>>());
        m.block("MA", 700, "Material", &[&[("r", f(&[1.0]))]]);
        m.finish()
    }

    /// Version 5: the new head and blocks, collections, attributes by name, an object that hangs on another one, and a colour that
    /// comes from outside into a group of nodes.
    fn new_file(hidden: i32) -> Vec<u8> {
        let mut m = Maker::new(
            "BLENDER17-01v0500",
            "ID: char name[8]
             ListBase: void *first; void *last
             FileGlobal: Scene *curscene; ViewLayer *cur_view_layer
             Scene: ID id
             ViewLayer: ViewLayer *next; ListBase object_bases; ListBase layer_collections
             LayerCollection: LayerCollection *next; Collection *collection; ListBase layer_collections; int flag; int pad
             Collection: ID id; ListBase gobject; ListBase children; int flag; int pad
             CollectionObject: CollectionObject *next; Object *ob
             Base: Base *next; Object *object; int flag; int pad
             Object: ID id; short type; short rotmode; int restrictflag; Object *parent; void *data; Material **mat; char *matbits; float loc[3]; float size[3]; float rot[3]; float parentinv[4][4]; int pad
             AttributeStorage: Attribute *dna_attributes; int dna_attributes_num; int pad
             Attribute: char *name; short data_type; int8_t domain; int8_t storage_type; int pad; void *data
             AttributeArray: void *data
             Mesh: ID id; Material **mat; int *poly_offset_indices; AttributeStorage attribute_storage; int totvert; int totpoly; int totloop; int pad
             Material: ID id; bNodeTree *nodetree
             bNodeTree: ID id; ListBase nodes; ListBase links
             bNode: bNode *next; ID *id; char idname[32]; ListBase inputs; ListBase outputs
             bNodeSocket: bNodeSocket *next; char name[16]; char identifier[8]; void *default_value; int type; int pad
             bNodeSocketValueRGBA: float value[4]
             bNodeLink: bNodeLink *next; bNode *fromnode; bNodeSocket *fromsock; bNodeSocket *tosock",
        );
        m.block("GLOB", 90, "FileGlobal", &[&[("curscene", p(100)), ("cur_view_layer", p(110))]]);
        m.block("SC", 100, "Scene", &[&[]]);
        m.block("DATA", 110, "ViewLayer", &[&[("object_bases.first", p(120)), ("layer_collections.first", p(130))]]);
        m.block("DATA", 120, "Base", &[&[("next", p(121)), ("object", p(300))]]);
        m.block("DATA", 121, "Base", &[&[("object", p(301)), ("flag", i(&[hidden]))]]);
        m.block("DATA", 130, "LayerCollection", &[&[("collection", p(140))]]);
        m.block("GR", 140, "Collection", &[&[("gobject.first", p(150))]]);
        m.block("DATA", 150, "CollectionObject", &[&[("next", p(151)), ("ob", p(300))]]);
        m.block("DATA", 151, "CollectionObject", &[&[("ob", p(301))]]);
        // the first one stands at x = 5, twice as large; the second hangs on it, one of its units farther up and turned by a quarter
        let same = f(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        m.block("OB", 300, "Object", &[&[("type", h(1)), ("rotmode", h(1)), ("data", p(400)), ("loc", f(&[5.0])), ("size", f(&[2.0; 3]))]]);
        let quarter = std::f32::consts::FRAC_PI_2;
        m.block("OB", 301, "Object", &[&[("type", h(1)), ("rotmode", h(1)), ("parent", p(300)), ("data", p(400)), ("loc", f(&[0.0, 0.0, 1.0])), ("size", f(&[1.0; 3])), ("rot", f(&[quarter, 0.0, 0.0])), ("parentinv", same)]]);
        m.block("ME", 400, "Mesh", &[&[("mat", p(600)), ("poly_offset_indices", p(601)), ("attribute_storage.dna_attributes", p(602)), ("totvert", i(&[4])), ("totpoly", i(&[1])), ("totloop", i(&[4]))]]);
        m.raw("DATA", 600, 0, 1, &p(700));
        m.raw("DATA", 601, 0, 2, &i(&[0, 4]));
        m.block("DATA", 602, "Attribute", &[&[("name", p(610)), ("data_type", h(7)), ("data", p(611))], &[("name", p(612)), ("data_type", h(3)), ("domain", vec![3]), ("data", p(613))]]);
        m.raw("DATA", 610, 0, 1, b"position\0");
        m.block("DATA", 611, "AttributeArray", &[&[("data", p(614))]]);
        m.raw("DATA", 612, 0, 1, b".corner_vert\0");
        m.block("DATA", 613, "AttributeArray", &[&[("data", p(615))]]);
        m.raw("DATA", 614, 0, 1, &f(&SQUARE));
        m.raw("DATA", 615, 0, 1, &i(&[0, 1, 2, 3]));
        m.block("MA", 700, "Material", &[&[("nodetree", p(710))]]);
        m.block("DATA", 710, "bNodeTree", &[&[("nodes.first", p(720)), ("links.first", p(730))]]);
        m.block("DATA", 720, "bNode", &[&[("next", p(721)), ("idname", t("ShaderNodeOutputMaterial")), ("inputs.first", p(740))]]);
        m.block("DATA", 721, "bNode", &[&[("id", p(800)), ("idname", t("ShaderNodeGroup")), ("inputs.first", p(741))]]);
        m.block("DATA", 730, "bNodeLink", &[&[("fromnode", p(721)), ("tosock", p(740))]]);
        m.block("DATA", 740, "bNodeSocket", &[&[("name", t("Surface"))]]);
        m.block("DATA", 741, "bNodeSocket", &[&[("name", t("Paint")), ("identifier", t("In_1")), ("default_value", p(750))]]);
        m.block("DATA", 750, "bNodeSocketValueRGBA", &[&[("value", f(&[0.0, 1.0, 0.0, 1.0]))]]);
        m.block("NT", 800, "bNodeTree", &[&[("nodes.first", p(820)), ("links.first", p(830))]]);
        m.block("DATA", 820, "bNode", &[&[("next", p(821)), ("idname", t("NodeGroupOutput")), ("inputs.first", p(840))]]);
        m.block("DATA", 821, "bNode", &[&[("next", p(822)), ("idname", t("ShaderNodeBsdfPrincipled")), ("inputs.first", p(841))]]);
        m.block("DATA", 822, "bNode", &[&[("idname", t("NodeGroupInput")), ("outputs.first", p(842))]]);
        m.block("DATA", 830, "bNodeLink", &[&[("next", p(831)), ("fromnode", p(821)), ("tosock", p(840))]]);
        m.block("DATA", 831, "bNodeLink", &[&[("fromnode", p(822)), ("fromsock", p(842)), ("tosock", p(841))]]);
        m.block("DATA", 840, "bNodeSocket", &[&[("name", t("Shader"))]]);
        m.block("DATA", 841, "bNodeSocket", &[&[("name", t("Base Color"))]]);
        m.block("DATA", 842, "bNodeSocket", &[&[("name", t("Paint")), ("identifier", t("In_1"))]]);
        m.finish()
    }

    #[test]
    fn an_old_file_and_a_new_one_are_read_and_so_are_packed_ones() {
        let (tris, colours, count) = open(&old_file()).unwrap();
        // the square at x = 10 and its mirrored half, and nothing of the layer that is hidden
        assert_eq!((count, size(&tris)), (4, [9.0, 11.0, 0.0, 1.0, 0.0, 0.0]));
        assert!(colours.iter().all(|c| *c == 0xff0000));

        let (tris, colours, count) = open(&new_file(0)).unwrap();
        let near = |a: [f32; 6], b: [f32; 6]| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4), "{a:?} {b:?}");
        assert_eq!(count, 4);
        near(size(&tris), [5.0, 7.0, 0.0, 2.0, 0.0, 4.0]);
        assert!(colours.iter().all(|c| *c == 0x00ff00), "{colours:x?}");
        // the second one switched off in this view
        near(size(&open(&new_file(1 << 8)).unwrap().0), [5.0, 7.0, 0.0, 2.0, 0.0, 0.0]);

        assert_eq!(open(&::zstd::bulk::compress(&new_file(0), 3).unwrap()).unwrap().2, 4);
        let mut gz = Vec::new();
        flate2::read::GzEncoder::new(&old_file()[..], flate2::Compression::fast()).read_to_end(&mut gz).unwrap();
        assert_eq!(open(&gz).unwrap().2, 4);
    }

    #[test]
    fn a_broken_one_is_an_error_and_nothing_worse() {
        for good in [old_file(), new_file(0)] {
            for cut in (0..good.len()).step_by(97) {
                let _ = open(&good[..cut]);
            }
            let mut seed = 11usize;
            for _ in 0..1500 {
                let mut bad = good.clone();
                for _ in 0..4 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let at = (seed >> 20) % bad.len();
                    bad[at] = (seed >> 50) as u8;
                }
                let _ = open(&bad);
            }
        }
    }

    #[test]
    fn the_saved_picture_is_found_and_stands_upright() {
        let mut m = Maker::new("BLENDER-v400", "ID: char name[8]");
        m.raw("REND", 1, 0, 1, &[0; 8]);
        let mut data = i(&[128, 128]);
        // (written from below)
        data.extend((0..128 * 128).flat_map(|n| if n < 128 { [255, 0, 0, 255] } else { [0, 0, 255, 255] }));
        m.raw("TEST", 2, 0, 1, &data);
        let file = m.finish();
        for f in [file.clone(), ::zstd::bulk::compress(&file, 3).unwrap()] {
            let p = saved_picture(&f[..]).unwrap().into_rgba8();
            assert_eq!((p.dimensions(), p[(5, 127)].0, p[(5, 0)].0), ((128, 128), [255, 0, 0, 255], [0, 0, 255, 255]));
        }
        assert!(saved_picture(&old_file()[..]).is_none());
    }
}
