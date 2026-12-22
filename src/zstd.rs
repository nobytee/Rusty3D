//! Unpacks Zstandard (RFC 8878), which Blender packs its files with since 3.0.
//!
//! WHY one of our own: the usual one is a C library, and this crate is also built for a web page, where there is no C compiler for it. It
//! only unpacks, knows no dictionaries, and does not look at the check sums (a broken file is noticed by what is in it).

use std::sync::atomic::AtomicBool;

use crate::{Error, going};

pub const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Everything in `data`, at most `max` bytes. `part`: as much as there is of a file that was not read to its end.
pub fn unpack(data: &[u8], max: usize, part: bool, cancel: &AtomicBool) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut from = data;
    while !from.is_empty() {
        match frame(&mut from, &mut out, max, cancel) {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(e),
            None if part => break,
            None => return Err(Error::Unsupported),
        }
    }
    Ok(out)
}

fn take<'a>(from: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (a, b) = from.split_at_checked(n)?;
    *from = b;
    Some(a)
}

/// A number of up to eight bytes, the lowest first.
fn little(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |v, b| v << 8 | *b as u64)
}

/// `None`: it is broken, or ends too early.
fn frame(from: &mut &[u8], out: &mut Vec<u8>, max: usize, cancel: &AtomicBool) -> Option<Result<(), Error>> {
    let magic = little(take(from, 4)?) as u32;
    // (a frame that carries something for the program: Blender's list of where the frames begin)
    if magic & 0xffff_fff0 == 0x184d_2a50 {
        let n = little(take(from, 4)?) as usize;
        take(from, n)?;
        return Some(Ok(()));
    }
    if magic != u32::from_le_bytes(MAGIC) {
        return None;
    }
    let how = take(from, 1)?[0];
    let single = how >> 5 & 1 == 1;
    if !single {
        take(from, 1)?;
    }
    if how & 3 != 0 && take(from, [0, 1, 2, 4][how as usize & 3])?.iter().any(|b| *b != 0) {
        return None;
    }
    take(from, [single as usize, 2, 4, 8][how as usize >> 6])?;
    let begin = out.len();
    let mut state = State { huffman: Vec::new(), tables: Default::default(), back: [1, 4, 8] };
    loop {
        if let Err(e) = going(cancel) {
            return Some(Err(e));
        }
        let head = little(take(from, 3)?) as usize;
        let size = head >> 3;
        if out.len() + size.max(1 << 17) > max.saturating_add(1 << 17) {
            return Some(Err(Error::TooBig));
        }
        match head >> 1 & 3 {
            0 => out.extend_from_slice(take(from, size)?),
            1 => {
                let b = take(from, 1)?[0];
                out.resize(out.len() + size, b);
            }
            2 => state.block(take(from, size)?, out, begin)?,
            _ => return None,
        }
        if head & 1 == 1 {
            break;
        }
    }
    if how >> 2 & 1 == 1 {
        take(from, 4)?;
    }
    Some(Ok(()))
}

/// Reads bits from the end of a run of bytes to its beginning.
struct Back<'a> {
    data: &'a [u8],
    /// Bits not read yet; below zero once more were asked for than there are (those are zeros).
    left: i64,
}

impl<'a> Back<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        // (the highest bit that is set only says where the others begin)
        let last = *data.last().filter(|b| **b != 0)?;
        Some(Back { data, left: data.len() as i64 * 8 - 1 - last.leading_zeros() as i64 })
    }

    fn see(&self, n: u32) -> usize {
        let from = self.left - n as i64;
        if from < 0 {
            let there = (n as i64 + from).max(0) as u32;
            return if there == 0 { 0 } else { self.at(0, there) << -from };
        }
        self.at(from as usize, n)
    }

    /// (up to 56 bits)
    fn at(&self, from: usize, n: u32) -> usize {
        let rest = &self.data[from / 8..];
        let v = rest.first_chunk::<8>().map_or_else(|| little(rest), |b| u64::from_le_bytes(*b));
        (v >> (from % 8) & ((1 << n) - 1)) as usize
    }

    fn read(&mut self, n: u32) -> usize {
        let v = self.see(n);
        self.left -= n as i64;
        v
    }
}

/// One entry of a table of the "finite state" code: what it stands for, and how to come to the next.
#[derive(Clone, Copy, Default)]
struct Step {
    symbol: u8,
    bits: u8,
    base: u16,
}

#[derive(Clone, Default)]
struct Table {
    log: u32,
    steps: Vec<Step>,
}

impl Table {
    /// `shares`: how many entries each symbol has, -1 for one that is rarer than that.
    fn new(log: u32, shares: &[i16]) -> Option<Table> {
        let size = 1usize << log;
        let mut steps = vec![Step::default(); size];
        let mut next = [0u16; 256];
        let mut high = size;
        for (s, n) in shares.iter().enumerate() {
            if *n == -1 {
                high = high.checked_sub(1)?;
                steps[high].symbol = s as u8;
                next[s] = 1;
            } else {
                next[s] = *n as u16;
            }
        }
        let (wide, mut at) = ((size >> 1) + (size >> 3) + 3, 0);
        for (s, n) in shares.iter().enumerate() {
            for _ in 0..(*n).max(0) {
                steps[at].symbol = s as u8;
                loop {
                    at = (at + wide) & (size - 1);
                    if at < high || high == 0 {
                        break;
                    }
                }
            }
        }
        if at != 0 {
            return None;
        }
        for s in &mut steps {
            let n = &mut next[s.symbol as usize];
            s.bits = (log - n.checked_ilog2()?) as u8;
            s.base = (((*n as usize) << s.bits) - size) as u16;
            *n += 1;
        }
        Some(Table { log, steps })
    }

    fn one(symbol: u8) -> Table {
        Table { log: 0, steps: vec![Step { symbol, bits: 0, base: 0 }] }
    }

    /// Reads how often each symbol comes, and leaves `from` behind that.
    fn read(from: &mut &[u8], most_log: u32, most: usize) -> Option<Table> {
        let data = *from;
        let mut at = 0usize;
        let bits = |at: usize, n: u32| -> usize { (little(&data[(at / 8).min(data.len())..(at / 8 + 4).min(data.len())]) >> (at % 8)) as usize & ((1 << n) - 1) };
        let log = bits(at, 4) as u32 + 5;
        at += 4;
        if log > most_log {
            return None;
        }
        let mut left = 1i32 << log;
        let mut shares: Vec<i16> = Vec::new();
        while left > 0 {
            if shares.len() > most {
                return None;
            }
            let n = (left as u32 + 1).ilog2() + 1;
            let v = bits(at, n);
            let low = v & ((1 << (n - 1)) - 1);
            let short = (1usize << n) - 1 - (left as usize + 1);
            let v = if low < short {
                at += n as usize - 1;
                low
            } else {
                at += n as usize;
                if v >= 1 << (n - 1) { v - short } else { v }
            };
            let share = v as i32 - 1;
            left -= share.abs();
            shares.push(share as i16);
            if share == 0 {
                loop {
                    let more = bits(at, 2);
                    at += 2;
                    shares.resize(shares.len() + more, 0);
                    if more < 3 {
                        break;
                    }
                }
            }
        }
        if left != 0 || shares.len() > most + 1 {
            return None;
        }
        take(from, at.div_ceil(8))?;
        Table::new(log, &shares)
    }

    fn step(&self, at: usize) -> Step {
        self.steps[at]
    }
}

const LITERALS: [i16; 36] = [4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1];
const OFFSETS: [i16; 29] = [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1];
const MATCHES: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
/// For each table: the most bits, the most symbols, and the table when the block brings none.
const KINDS: [(u32, usize, u32, &[i16]); 3] = [(9, 35, 6, &LITERALS), (8, 31, 5, &OFFSETS), (9, 52, 6, &MATCHES)];

/// A length by its code: where it begins and how many bits are added.
fn literal_length(c: u8) -> Option<(usize, u32)> {
    const LONG: [(usize, u32); 20] =
        [(16, 1), (18, 1), (20, 1), (22, 1), (24, 2), (28, 2), (32, 3), (40, 3), (48, 4), (64, 6), (128, 7), (256, 8), (512, 9), (1024, 10), (2048, 11), (4096, 12), (8192, 13), (16384, 14), (32768, 15), (65536, 16)];
    if c < 16 { Some((c as usize, 0)) } else { LONG.get(c as usize - 16).copied() }
}

fn match_length(c: u8) -> Option<(usize, u32)> {
    const LONG: [(usize, u32); 21] =
        [(35, 1), (37, 1), (39, 1), (41, 1), (43, 2), (47, 2), (51, 3), (59, 3), (67, 4), (83, 4), (99, 5), (131, 7), (259, 8), (515, 9), (1027, 10), (2051, 11), (4099, 12), (8195, 13), (16387, 14), (32771, 15), (65539, 16)];
    if c < 32 { Some((c as usize + 3, 0)) } else { LONG.get(c as usize - 32).copied() }
}

/// What a block leaves for the next one.
struct State {
    /// By the next bits: the symbol and how many of the bits are its own. As many entries as the longest code has places.
    huffman: Vec<(u8, u8)>,
    tables: [Option<Table>; 3],
    /// The last three distances.
    back: [usize; 3],
}

impl State {
    fn block(&mut self, mut data: &[u8], out: &mut Vec<u8>, begin: usize) -> Option<()> {
        let literals = self.literals(&mut data)?;
        let mut literals = literals.as_slice();
        let n = match take(&mut data, 1)?[0] as usize {
            n @ 0..128 => n,
            255 => little(take(&mut data, 2)?) as usize + 0x7f00,
            n => (n - 128) << 8 | take(&mut data, 1)?[0] as usize,
        };
        if n == 0 {
            out.extend_from_slice(literals);
            return data.is_empty().then_some(());
        }
        let how = take(&mut data, 1)?[0];
        for (i, (most_log, most, log, usual)) in KINDS.into_iter().enumerate() {
            match how >> (6 - 2 * i) & 3 {
                0 => self.tables[i] = Table::new(log, usual),
                1 => self.tables[i] = Some(Table::one(*take(&mut data, 1)?.first().filter(|s| **s as usize <= most)?)),
                2 => self.tables[i] = Some(Table::read(&mut data, most_log, most)?),
                _ => {}
            }
        }
        let [Some(ll), Some(of), Some(ml)] = &self.tables else { return None };
        let mut bits = Back::new(data)?;
        let (mut l, mut o, mut m) = (bits.read(ll.log), bits.read(of.log), bits.read(ml.log));
        for i in 0..n {
            let (a, b, c) = (ll.step(l), of.step(o), ml.step(m));
            if b.symbol > 31 {
                return None;
            }
            let far = (1usize << b.symbol) + bits.read(b.symbol as u32);
            let (base, more) = match_length(c.symbol)?;
            let long = base + bits.read(more);
            let (base, more) = literal_length(a.symbol)?;
            let fresh = base + bits.read(more);
            if i + 1 < n {
                l = a.base as usize + bits.read(a.bits as u32);
                m = c.base as usize + bits.read(c.bits as u32);
                o = b.base as usize + bits.read(b.bits as u32);
            }
            if bits.left < 0 {
                return None;
            }
            out.extend_from_slice(take(&mut literals, fresh)?);
            // (small numbers mean one of the last distances)
            let back = &mut self.back;
            let far = match if far > 3 { 4 } else { far - 1 + (fresh == 0) as usize } {
                0 => back[0],
                1 => {
                    back.swap(0, 1);
                    back[0]
                }
                n => {
                    let far = match n {
                        2 => back[2],
                        3 => back[0].checked_sub(1)?,
                        _ => far - 3,
                    };
                    *back = [far, back[0], back[1]];
                    far
                }
            };
            let from = out.len().checked_sub(far).filter(|f| far > 0 && *f >= begin)?;
            if far >= long {
                out.extend_from_within(from..from + long);
            } else {
                // (it goes on into what it writes itself)
                (from..from + long).for_each(|i| out.push(out[i]));
            }
        }
        out.extend_from_slice(literals);
        (bits.left == 0).then_some(())
    }

    fn literals(&mut self, data: &mut &[u8]) -> Option<Vec<u8>> {
        // (a block has no more than 128 KB)
        const MOST: usize = 1 << 17;
        let (kind, form) = (data.first()? & 3, data.first()? >> 2 & 3);
        if kind < 2 {
            let (bytes, shift) = [(1, 3), (2, 4), (1, 3), (3, 4)][form as usize];
            let n = little(take(data, bytes)?) as usize >> shift;
            if n > MOST {
                return None;
            }
            return Some(if kind == 0 { take(data, n)?.to_vec() } else { vec![take(data, 1)?[0]; n] });
        }
        let (bytes, wide) = [(3, 10), (3, 10), (4, 14), (5, 18)][form as usize];
        let head = little(take(data, bytes)?) >> 4;
        let (n, packed) = (head as usize & ((1 << wide) - 1), (head >> wide) as usize & ((1 << wide) - 1));
        if n > MOST {
            return None;
        }
        let mut data = take(data, packed)?;
        if kind == 2 {
            self.huffman = huffman(&mut data)?;
        }
        let mut out = Vec::with_capacity(n);
        if form == 0 {
            self.stream(data, n, &mut out)?;
        } else {
            let sizes = take(&mut data, 6)?;
            for i in 0..3 {
                let one = take(&mut data, little(&sizes[2 * i..2 * i + 2]) as usize)?;
                self.stream(one, n.div_ceil(4), &mut out)?;
            }
            self.stream(data, n.checked_sub(3 * n.div_ceil(4))?, &mut out)?;
        }
        Some(out)
    }

    fn stream(&self, data: &[u8], n: usize, out: &mut Vec<u8>) -> Option<()> {
        let log = self.huffman.len().checked_ilog2()?;
        let mut bits = Back::new(data)?;
        for _ in 0..n {
            let (symbol, own) = self.huffman[bits.see(log)];
            bits.left -= own as i64;
            out.push(symbol);
        }
        (bits.left == 0).then_some(())
    }
}

/// The table of a Huffman code, by the next bits.
fn huffman(data: &mut &[u8]) -> Option<Vec<(u8, u8)>> {
    let head = take(data, 1)?[0] as usize;
    let mut weights: Vec<u8> = Vec::new();
    if head >= 128 {
        let n = head - 127;
        weights.extend(take(data, n.div_ceil(2))?.iter().flat_map(|b| [b >> 4, b & 15]).take(n));
    } else {
        let mut own = take(data, head)?;
        let t = Table::read(&mut own, 6, 255)?;
        let mut bits = Back::new(own)?;
        let mut at = [bits.read(t.log), bits.read(t.log)];
        // (two take turns, until the bits run out)
        for turn in 0.. {
            let s = t.step(at[turn % 2]);
            weights.push(s.symbol);
            at[turn % 2] = s.base as usize + bits.read(s.bits as u32);
            if bits.left < 0 {
                weights.push(t.step(at[(turn + 1) % 2]).symbol);
                break;
            }
            if weights.len() > 254 {
                return None;
            }
        }
    }
    let sum: usize = weights.iter().map(|w| if *w > 0 { 1usize << (w - 1) } else { 0 }).sum();
    let log = sum.checked_ilog2()? + 1;
    let rest = (1usize << log) - sum;
    // (the last one is not written: it has what the others leave)
    if log > 11 || !rest.is_power_of_two() || weights.len() > 255 || weights.iter().any(|w| *w as u32 > log) {
        return None;
    }
    weights.push(rest.ilog2() as u8 + 1);
    let mut out = Vec::with_capacity(1 << log);
    for w in 1..=log as u8 {
        for (s, _) in weights.iter().enumerate().filter(|(_, x)| **x == w) {
            out.resize(out.len() + (1 << (w - 1)), (s as u8, log as u8 + 1 - w));
        }
    }
    (out.len() == 1 << log).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn back(data: &[u8]) -> Result<Vec<u8>, Error> {
        unpack(data, 1 << 30, false, &AtomicBool::new(false))
    }

    #[test]
    fn what_the_library_packs_is_unpacked() {
        // text, noise, a wave of numbers, long runs, and few symbols: each uses other parts of the format
        let mut noise = 1u32;
        let mut random = || {
            noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
            noise >> 24
        };
        let samples: [Vec<u8>; 7] = [
            Vec::new(),
            b"a".to_vec(),
            (0..30_000).flat_map(|i| format!("vertex {} {}\n", i * 7 % 1013, i / 3).into_bytes()).collect(),
            (0..200_000).map(|_| random() as u8).collect(),
            (0..120_000).flat_map(|i| (i as f32 * 0.01).sin().to_le_bytes()).collect(),
            [vec![7u8; 400_000], (0..=255).collect(), vec![0; 300_000]].concat(),
            (0..300_000).map(|_| b"abbbbcccd"[random() as usize % 9]).collect(),
        ];
        for (i, s) in samples.iter().enumerate() {
            for level in [-5, 1, 3, 9, 19] {
                let packed = zstd::bulk::compress(s, level).unwrap();
                assert!(back(&packed).unwrap() == *s, "sample {i} at level {level}");
            }
        }
        // frames one after the other with one to skip between them, as Blender writes them
        let two = [zstd::bulk::compress(&samples[2], 3).unwrap(), vec![0x5e, 0x2a, 0x4d, 0x18, 3, 0, 0, 0, 1, 2, 3], zstd::bulk::compress(&samples[4], 3).unwrap()].concat();
        assert!(back(&two).unwrap() == [samples[2].clone(), samples[4].clone()].concat());
        // of a file that was only begun: what is whole
        let part = unpack(&two[..two.len() - 9], 1 << 30, true, &AtomicBool::new(false)).unwrap();
        assert!(part.starts_with(&samples[2]));
        assert!(matches!(unpack(&two, 1000, false, &AtomicBool::new(false)), Err(Error::TooBig)));
        assert!(matches!(unpack(&two, 1 << 30, false, &AtomicBool::new(true)), Err(Error::Cancelled)));
    }

    #[test]
    fn a_broken_one_is_an_error_and_nothing_worse() {
        let good = zstd::bulk::compress(&(0..40_000).flat_map(|i| format!("{} ", i * 31 % 977).into_bytes()).collect::<Vec<_>>(), 5).unwrap();
        for cut in [1, 5, 9, 20, good.len() / 2, good.len() - 1] {
            assert!(back(&good[..cut]).is_err(), "{cut}");
        }
        let mut seed = 7usize;
        for _ in 0..3000 {
            let mut bad = good.clone();
            for _ in 0..3 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let at = (seed >> 20) % if seed & 1 == 0 { 200 } else { bad.len() };
                bad[at] = (seed >> 50) as u8;
            }
            let _ = unpack(&bad, 1 << 20, false, &AtomicBool::new(false));
        }
    }
}
