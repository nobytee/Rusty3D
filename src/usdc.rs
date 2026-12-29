//! USD in its binary form ("crate"): tables of words, places in the tree and fields, and the values behind them, which are read when
//! somebody asks for them.

use rayon::prelude::*;

use crate::alembic::half;
use crate::near::Near;
use crate::reader::Reader;
use crate::usd::{Drawn, Prim, Property, Reference, Tree, Value};
use crate::usda::word_of;
use crate::{Error, lz4};

pub const MAGIC: &[u8] = b"PXR-USDC";

/// The tables that values refer to.
#[derive(Default)]
pub struct Tables {
    version: [u8; 3],
    words: Vec<String>,
    strings: Vec<u32>,
    paths: Vec<Path>,
}

#[derive(Clone, Default)]
struct Path {
    above: u32,
    name: String,
    property: bool,
}

impl<'a> Reader<'a> {
    /// What is packed, behind its length.
    fn packed(&mut self, size: usize) -> Option<Vec<u8>> {
        let n = self.size()?;
        unpacked(self.take(n)?, size)
    }

    /// Whole numbers as the differences from one to the next.
    fn numbers(&mut self, n: usize) -> Option<Vec<i32>> {
        let packed = self.size()?;
        numbers(self.take(packed)?, n)
    }

    /// A value that says how far from here it is.
    fn away(&mut self) -> Option<u64> {
        let from = self.at;
        let by = self.long()? as i64;
        self.at = usize::try_from(i64::try_from(from).ok()?.checked_add(by)?).ok()?;
        self.long()
    }
}

/// One LZ4 block, or several when it is very long.
fn unpacked(d: &[u8], size: usize) -> Option<Vec<u8>> {
    let (chunks, mut rest) = d.split_first()?;
    // (one byte never unpacks to more than 255: a small file does not get all the memory)
    let mut out = Vec::with_capacity(size.min(d.len().saturating_mul(255)));
    if *chunks == 0 {
        lz4::unpack(rest, size, &mut out)?;
        return Some(out);
    }
    for _ in 0..*chunks {
        let (n, more) = rest.split_first_chunk::<4>()?;
        let (one, more) = more.split_at_checked(u32::from_le_bytes(*n) as usize)?;
        lz4::unpack(one, size - out.len(), &mut out)?;
        rest = more;
    }
    Some(out)
}

fn numbers(d: &[u8], n: usize) -> Option<Vec<i32>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let b = unpacked(d, 4 + n.div_ceil(4) + n.checked_mul(4)?)?;
    let (common, rest) = b.split_first_chunk::<4>()?;
    let common = i32::from_le_bytes(*common);
    let (codes, mut rest) = rest.split_at_checked(n.div_ceil(4))?;
    let mut out = Vec::with_capacity(n);
    let mut v = 0i32;
    for i in 0..n {
        let step = match codes[i / 4] >> (i % 4 * 2) & 3 {
            0 => common,
            1 => {
                let (b, more) = rest.split_first()?;
                rest = more;
                *b as i8 as i32
            }
            2 => {
                let (b, more) = rest.split_first_chunk()?;
                rest = more;
                i16::from_le_bytes(*b) as i32
            }
            _ => {
                let (b, more) = rest.split_first_chunk()?;
                rest = more;
                i32::from_le_bytes(*b)
            }
        };
        v = v.wrapping_add(step);
        out.push(v);
    }
    Some(out)
}

/// A number that says what a value is and where: a list or not, in the number itself or in the file, packed or not.
#[derive(Clone, Copy)]
struct Rep(u64);

impl Rep {
    fn list(self) -> bool {
        self.0 >> 63 & 1 == 1
    }
    fn here(self) -> bool {
        self.0 >> 62 & 1 == 1
    }
    fn packed(self) -> bool {
        self.0 >> 61 & 1 == 1
    }
    fn kind(self) -> u8 {
        (self.0 >> 48) as u8
    }
    fn place(self) -> usize {
        (self.0 & 0xffff_ffff_ffff) as usize
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Number {
    Byte,
    Int,
    Long,
    Half,
    Float,
    Double,
}

/// What numbers a kind of value has, and how many.
fn numbers_of(kind: u8) -> Option<(Number, usize)> {
    use Number::*;
    Some(match kind {
        1 | 2 => (Byte, 1),
        3 | 4 => (Int, 1),
        5 | 6 => (Long, 1),
        7 => (Half, 1),
        8 => (Float, 1),
        9 | 56 => (Double, 1),
        13 => (Double, 4),
        14 => (Double, 9),
        15 => (Double, 16),
        16 | 27 => (Double, 4),
        17 | 28 => (Float, 4),
        18 | 29 => (Half, 4),
        19 => (Double, 2),
        20 => (Float, 2),
        21 => (Half, 2),
        22 => (Int, 2),
        23 => (Double, 3),
        24 => (Float, 3),
        25 => (Half, 3),
        26 => (Int, 3),
        30 => (Int, 4),
        _ => return None,
    })
}

impl Number {
    fn size(self) -> usize {
        match self {
            Number::Byte => 1,
            Number::Half => 2,
            Number::Int | Number::Float => 4,
            Number::Long | Number::Double => 8,
        }
    }

    #[inline(always)]
    fn float(self, b: &[u8]) -> f32 {
        let long = || b.try_into().unwrap_or_default();
        match self {
            Number::Byte => b[0] as f32,
            Number::Half => half(u16::from_le_bytes([b[0], b[1]])),
            Number::Int => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Number::Float => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Number::Long => i64::from_le_bytes(long()) as f32,
            Number::Double => f64::from_le_bytes(long()) as f32,
        }
    }
}

impl Tables {
    fn word(&self, i: usize) -> Option<&str> {
        self.words.get(i).map(String::as_str)
    }

    fn string(&self, i: usize) -> Option<&str> {
        self.word(*self.strings.get(i)? as usize)
    }

    fn path(&self, i: usize) -> Option<String> {
        let mut parts = Vec::new();
        let mut at = i;
        while at < self.paths.len() && !self.paths[at].name.is_empty() && parts.len() < 1000 {
            parts.push(&self.paths[at]);
            at = self.paths[at].above as usize;
        }
        self.paths.get(i)?;
        let mut out = String::new();
        for p in parts.iter().rev() {
            if !p.name.starts_with('{') {
                out.push(if p.property { '.' } else { '/' });
            }
            out += &p.name;
        }
        Some(if out.is_empty() { "/".into() } else { out })
    }

    /// The rows of a list: how many, and a reader that stands at the first.
    fn list<'a>(&self, d: &'a [u8], r: Rep) -> Option<(usize, Reader<'a>)> {
        let mut from = Reader { d, at: r.place() };
        if from.at == 0 {
            return Some((0, from));
        }
        if self.version < [0, 5, 0] {
            from.whole()?;
        }
        let n = if self.version < [0, 7, 0] { from.whole()? as usize } else { from.size()? };
        Some((n, from))
    }

    pub fn floats(&self, d: &[u8], rep: u64, near: &Near) -> Option<Vec<f32>> {
        let r = Rep(rep);
        let (number, each) = numbers_of(r.kind())?;
        if !r.list() {
            if r.here() {
                let b = (r.0 as u32).to_le_bytes();
                return Some(match (number, each) {
                    // (small whole numbers for each part; of a matrix only those from corner to corner)
                    (_, 4 | 9 | 16) if matches!(r.kind(), 13..=15) => {
                        let side = each.isqrt();
                        (0..each).map(|i| if i % (side + 1) == 0 { b[(i / (side + 1)).min(3)] as i8 as f32 } else { 0.0 }).collect()
                    }
                    (Number::Double, 1) => vec![Number::Float.float(&b)],
                    (Number::Long, 1) => vec![Number::Int.float(&b)],
                    (n, 1) => vec![n.float(&b)],
                    (_, n) => b[..n.min(4)].iter().map(|b| *b as i8 as f32).collect(),
                });
            }
            let b = d.get(r.place()..)?.get(..number.size() * each)?;
            return Some(b.chunks_exact(number.size()).map(|b| number.float(b)).collect());
        }
        let (n, mut from) = self.list(d, r)?;
        // (short lists are not worth it, and stand as they are)
        if r.packed() && n >= 16 {
            near.take(n.checked_mul(4)?).ok()?;
            if number == Number::Int {
                return Some(from.numbers(n)?.into_iter().map(|v| v as f32).collect());
            }
            return match from.take(1)? {
                b"i" => Some(from.numbers(n)?.into_iter().map(|v| v as f32).collect()),
                b"t" => {
                    let few = from.whole()? as usize;
                    let table: Vec<f32> = from.take(few.checked_mul(number.size())?)?.chunks_exact(number.size()).map(|b| number.float(b)).collect();
                    from.numbers(n)?.into_iter().map(|i| table.get(usize::try_from(i).ok()?).copied()).collect()
                }
                _ => None,
            };
        }
        let b = from.take(n.checked_mul(number.size() * each)?)?;
        near.take(b.len()).ok()?;
        Some(b.par_chunks_exact(number.size()).with_min_len(1 << 14).map(|b| number.float(b)).collect())
    }

    pub fn whole(&self, d: &[u8], rep: u64, near: &Near) -> Option<Vec<i32>> {
        let r = Rep(rep);
        if !(r.list() && matches!(r.kind(), 3 | 4)) {
            return self.floats(d, rep, near).map(|v| v.into_iter().map(|v| v as i32).collect());
        }
        let (n, mut from) = self.list(d, r)?;
        near.take(n.checked_mul(4)?).ok()?;
        if r.packed() && n >= 16 {
            return from.numbers(n);
        }
        Some(from.take(n * 4)?.par_chunks_exact(4).with_min_len(1 << 14).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// Words, texts, names of files.
    pub fn texts(&self, d: &[u8], rep: u64) -> Option<Vec<String>> {
        let r = Rep(rep);
        let one = |i: u32| if r.kind() == 10 { self.string(i as usize) } else { self.word(i as usize) }.map(str::to_string);
        match r.kind() {
            10..=12 if r.here() && !r.list() => one(r.0 as u32).map(|v| vec![v]),
            10..=12 if r.list() => {
                let (n, mut from) = self.list(d, r)?;
                from.take(n.checked_mul(4)?)?.chunks_exact(4).map(|b| one(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect()
            }
            // (a list of words as a value of its own)
            41 => {
                let mut from = Reader { d, at: r.place() };
                let n = from.size()?;
                from.take(n.checked_mul(4)?)?.chunks_exact(4).map(|b| self.word(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).map(str::to_string)).collect()
            }
            _ => None,
        }
    }

    fn path_list(&self, d: &[u8], r: Rep) -> Option<Vec<String>> {
        let mut from = Reader { d, at: r.place() };
        let mut out = Vec::new();
        if r.kind() == 40 {
            for _ in 0..from.size()? {
                out.push(self.path(from.whole()? as usize)?);
            }
            return Some(out);
        }
        (r.kind() == 34).then_some(())?;
        listed(&mut from, |from| {
            out.push(self.path(from.whole()? as usize)?);
            Some(())
        })?;
        Some(out)
    }

    fn references(&self, d: &[u8], r: Rep) -> Option<Vec<Reference>> {
        let mut from = Reader { d, at: r.place() };
        let mut out = Vec::new();
        let more = r.kind() == 35;
        let mut one = |from: &mut Reader| {
            let file = self.string(from.whole()? as usize)?.to_string();
            let prim = self.path(from.whole()? as usize).filter(|p| p != "/").unwrap_or_default();
            // (how it is moved in time, and notes)
            if more || self.version >= [0, 8, 0] {
                from.take(16)?;
            }
            if more {
                for _ in 0..from.size()? {
                    from.whole()?;
                    from.away()?;
                }
            }
            out.push(Reference { file, prim });
            Some(())
        };
        match r.kind() {
            35 | 55 => listed(&mut from, one)?,
            47 => one(&mut from)?,
            _ => return None,
        }
        Some(out)
    }
}

/// The lists that say what is added to a list and what is taken away: those that add.
fn listed(from: &mut Reader, mut one: impl FnMut(&mut Reader) -> Option<()>) -> Option<()> {
    let has = from.take(1)?[0];
    // said, added, put in front, put behind (then: taken away, put in order)
    for bit in [2, 4, 32, 64] {
        if has & bit != 0 {
            for _ in 0..from.size()? {
                one(from)?;
            }
        }
    }
    Some(())
}

pub fn read(d: &[u8], near: &Near) -> Result<(Tree, Tables), Error> {
    if !d.starts_with(MAGIC) {
        return Err(Error::Unsupported);
    }
    near.take(d.len())?;
    tables(d).ok_or(Error::Unsupported)
}

fn tables(d: &[u8]) -> Option<(Tree, Tables)> {
    let mut t = Tables { version: [*d.get(8)?, *d.get(9)?, *d.get(10)?], ..Tables::default() };
    // (the first ones, never seen outside the studio that made them, had no packed tables)
    if t.version[0] != 0 || t.version < [0, 4, 0] {
        return None;
    }
    let mut toc = Reader { d, at: 16 };
    toc.at = toc.size()?;
    let mut sections = Vec::new();
    for _ in 0..toc.long()?.min(64) {
        let name = toc.take(16)?;
        sections.push((name, toc.size()?, toc.size()?));
    }
    let section = |name: &[u8]| sections.iter().find(|s| s.0.starts_with(name) && s.0.get(name.len()) == Some(&0)).map(|s| Reader { d, at: s.1 });
    // (nothing in the tables takes less than two bits, packed 255 times)
    let most = d.len().saturating_mul(1020);
    let count = |r: &mut Reader| r.size().filter(|n| *n <= most);

    let mut r = section(b"TOKENS")?;
    let n = count(&mut r)?;
    let size = count(&mut r)?;
    t.words = r.packed(size)?.split(|b| *b == 0).take(n).map(word_of).collect();
    if let Some(mut r) = section(b"STRINGS") {
        let n = r.size()?;
        t.strings = r.take(n.checked_mul(4)?)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    }

    let mut r = section(b"FIELDS")?;
    let n = count(&mut r)?;
    let names = r.numbers(n)?;
    let values = r.packed(n.checked_mul(8)?)?;
    let fields: Vec<(usize, Rep)> = names.iter().zip(values.chunks_exact(8)).map(|(n, v)| (*n as usize, Rep(u64::from_le_bytes(v.try_into().unwrap_or_default())))).collect();
    let mut r = section(b"FIELDSETS")?;
    let n = count(&mut r)?;
    let sets = r.numbers(n)?;

    // The tree, as it is walked from the top: for each place whether something is below it, and how far the next one beside it is.
    let mut r = section(b"PATHS")?;
    let all = count(&mut r)?;
    let n = count(&mut r)?;
    let (which, names, jumps) = (r.numbers(n)?, r.numbers(n)?, r.numbers(n)?);
    t.paths = vec![Path::default(); all];
    let mut order = Vec::with_capacity(n);
    let mut met = vec![false; n];
    let mut to_do = vec![(0usize, None::<u32>)];
    while let Some((mut i, mut above)) = to_do.pop() {
        while i < n && !std::mem::replace(&mut met[i], true) {
            let own = usize::try_from(which[i]).ok().filter(|p| *p < all)?;
            if let Some(above) = above {
                let word = t.words.get(names[i].unsigned_abs() as usize)?;
                t.paths[own] = Path { above, name: word.clone(), property: names[i] < 0 };
            }
            order.push(own);
            let (below, beside) = (jumps[i] > 0 || jumps[i] == -1, jumps[i] >= 0);
            if below && beside {
                to_do.push((i + jumps[i] as usize, above));
            }
            if below {
                above = Some(own as u32);
            } else if !beside {
                break;
            }
            i += 1;
        }
    }

    let mut r = section(b"SPECS")?;
    let n = count(&mut r)?;
    let (which, own_sets, kinds) = (r.numbers(n)?, r.numbers(n)?, r.numbers(n)?);
    let mut tree = Tree::default();
    let mut prims: Vec<Option<Prim>> = vec![None; all];
    let mut properties = Vec::new();
    for ((path, set), kind) in which.iter().zip(&own_sets).zip(&kinds) {
        let (path, set) = (usize::try_from(*path).ok().filter(|p| *p < all)?, usize::try_from(*set).ok()?);
        let own = sets.get(set..)?.iter().take_while(|f| **f != -1).filter_map(|f| fields.get(*f as usize));
        let own = own.filter_map(|(n, r)| Some((t.word(*n)?, *r)));
        match kind {
            // a thing, the top, or one of several to choose from
            6 | 7 | 10 => {
                let mut p = Prim { name: t.paths[path].name.clone(), ..Prim::default() };
                for (name, r) in own {
                    match name {
                        "specifier" => p.drawn = [Drawn::Yes, Drawn::Unsaid, Drawn::Never].get(r.0 as u32 as usize).copied().unwrap_or_default(),
                        "typeName" => p.kind = t.texts(d, r.0).and_then(|v| v.into_iter().next()).unwrap_or_default(),
                        "active" => p.active = Some(r.0 as u8 != 0),
                        "references" | "payload" => p.references.extend(t.references(d, r).unwrap_or_default()),
                        "inheritPaths" | "specializes" => p.inherits.extend(t.path_list(d, r).unwrap_or_default()),
                        "variantSelection" => {
                            let mut r = Reader { d, at: r.place() };
                            for _ in 0..r.long()?.min(1000) {
                                let (a, b) = (r.whole()? as usize, r.whole()? as usize);
                                p.chosen.push((t.string(a)?.to_string(), t.string(b)?.to_string()));
                            }
                        }
                        "upAxis" => tree.z_up = t.texts(d, r.0).is_some_and(|v| v == ["Z"]),
                        "defaultPrim" => tree.first = t.texts(d, r.0).and_then(|v| v.into_iter().next()).unwrap_or_default(),
                        "subLayers" => {
                            let mut from = Reader { d, at: r.place() };
                            let n = if r.kind() == 50 { from.size()? } else { 0 };
                            tree.below = from.take(n.checked_mul(4)?)?.chunks_exact(4).filter_map(|b| t.string(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)).map(str::to_string).collect();
                        }
                        _ => {}
                    }
                }
                prims[path] = Some(p);
            }
            // a value or a relation
            1 | 8 => {
                let mut p = Property::default();
                for (name, r) in own {
                    match name {
                        "default" if r.kind() != 51 => p.value = Some(Value::Packed(r.0)),
                        "timeSamples" if p.value.is_none() => p.value = moment(d, r).map(Value::Packed),
                        "interpolation" => p.per = t.texts(d, r.0).and_then(|v| v.into_iter().next()).unwrap_or_default(),
                        "connectionPaths" | "targetPaths" => p.paths = t.path_list(d, r).unwrap_or_default(),
                        _ => {}
                    }
                }
                properties.push((path, p));
            }
            _ => {}
        }
    }
    for (path, p) in properties {
        let Path { above, name, property: true } = &t.paths[path] else { continue };
        if let Some(Some(prim)) = prims.get_mut(*above as usize) {
            prim.properties.insert(name.clone(), p);
        }
    }
    // from the leaves up, each into the one above it
    for own in order.into_iter().rev() {
        let Some(mut p) = prims[own].take() else { continue };
        p.children.reverse();
        p.variants.reverse();
        let Path { above, name, .. } = &t.paths[own];
        if name.is_empty() {
            tree.root = p;
            break;
        }
        let Some(Some(to)) = prims.get_mut(*above as usize) else { continue };
        match name.strip_prefix('{').and_then(|n| n.strip_suffix('}')?.split_once('=')) {
            Some((set, one)) => {
                p.name = one.to_string();
                to.variants.push((set.to_string(), p));
            }
            None => to.children.push(p),
        }
    }
    Some((tree, t))
}

/// The first of the moments a value has.
fn moment(d: &[u8], r: Rep) -> Option<u64> {
    (r.kind() == 46).then_some(())?;
    let mut from = Reader { d, at: r.place() };
    from.away()?;
    let start = from.at;
    let by = from.long()?;
    from.at = start.checked_add(usize::try_from(by).ok()?)?;
    (from.long()? > 0).then(|| from.long())?
}
