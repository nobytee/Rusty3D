//! Unpacks one long deflate stream with several threads.
//!
//! WHY: the model of a 3MF is one part of a zip, and a stream can only be unpacked from its beginning on: a piece of it says "the 20
//! letters from 3000 letters ago" and nobody knows these yet. That took longer than all the rest of the reading together.
//!
//! HOW: the stream is made of blocks that begin at any bit, without a mark. But the head of a block has so many rules that random bits
//! hardly ever keep to all of them, so a block can be found by trying each bit. Several threads begin at one block each. What a piece
//! takes from before its own beginning is noted as a place in the 32 KB before it (a value from 256 on), and put in once the piece
//! before is known.
//!
//! Whatever is unusual here gives `None`, and the caller unpacks as everybody does. The check sum decides whether all went well.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use flate2::Crc;
use rayon::prelude::*;

/// How far back a stream can reach.
const WINDOW: usize = 1 << 15;
/// Shorter ones are not worth it.
const LEAST: usize = 128 << 10;
/// How many bytes of the stream a thread takes at a time.
const PIECE: usize = 96 << 10;
/// What unpacks to more than this many times its length is not text of a model.
const MOST: usize = 40;
/// How much one step of the inner loop may write at most, with what it writes too much.
const ROOM: usize = 512;

/// Unpacks `data`, which has to give `size` bytes with the check sum `crc`.
pub fn unpack(data: &[u8], size: usize, crc: u32, cancel: &AtomicBool) -> Option<Vec<u8>> {
    if data.len() < LEAST || size / data.len() > MOST || rayon::current_num_threads() < 4 {
        return None;
    }
    let piece = (data.len() / 32).clamp(PIECE / 2, PIECE);
    let search = |i: usize| if i == 0 { Some(0) } else { find(data, i * piece * 8, ((i + 1) * piece).min(data.len()) * 8, cancel) };
    let search = |these: Range<usize>| these.into_par_iter().with_max_len(1).filter_map(search).collect::<Vec<usize>>();
    // (the first block begins where the stream does; and where none is found for long, the stream has none that can be found)
    let (first, all) = (8, data.len().div_ceil(piece));
    let mut starts = search(0..first.min(all));
    if starts.len() < 2 {
        return None;
    }
    starts.extend(search(first.min(all)..all));
    let n = starts.len();
    if n < 3 {
        return None;
    }
    starts.push(usize::MAX);

    // (it is not believed, but no more than MOST times what is there)
    let mut out = vec![0; size];
    // (no more memory than a sound stream needs, whatever this one says)
    let room = AtomicI64::new((2 * size + n * 2 * WINDOW) as i64);
    let work = Mutex::new(Work { next: 0, after: 0, waiting: (0..n).map(|_| None).collect(), rest: &mut out, window: vec![0; WINDOW], ready: Vec::new(), free: Vec::new(), sums: (0..n).map(|_| None).collect(), failed: false });
    let more = Condvar::new();
    let share = |i: usize| ((starts[i + 1].min(data.len() * 8) - starts[i]) as u64 / 8 * size as u64 / data.len() as u64) as usize;
    let help = || -> Option<()> {
        let _end = Fell(&work, &more);
        let mut w = work.lock().ok()?;
        loop {
            if w.failed {
                return None;
            }
            // (first what is nearly done: its memory is needed for the next)
            if let Some((i, p, len, table, to)) = w.ready.pop() {
                drop(w);
                let mut sum = Crc::new();
                for (to, from) in to.chunks_mut(1 << 14).zip(p[WINDOW..WINDOW + len].chunks(1 << 14)) {
                    to.iter_mut().zip(from).for_each(|(to, v)| *to = table.0[*v as usize]);
                    sum.update(to);
                }
                w = work.lock().ok()?;
                w.sums[i] = Some(sum);
                w.free.push(p);
            } else if w.next < n {
                let i = w.next;
                w.next += 1;
                let mut p = w.free.pop().unwrap_or_default();
                drop(w);
                let len = begin(&mut p, share(i), &room).and_then(|_| piece_of(data, starts[i], starts[i + 1], &mut p, &room, cancel));
                w = work.lock().ok()?;
                let went = len.and_then(|len| w.came(i, p, len));
                w.failed |= went.is_none();
                more.notify_all();
            } else if w.after < n {
                // (another one is at a piece that all behind it wait for: it goes on whatever we do)
                w = more.wait(w).ok()?;
            } else {
                return Some(());
            }
        }
    };
    (0..rayon::current_num_threads().min(n)).into_par_iter().with_max_len(1).try_for_each(|_| help())?;
    let w = work.into_inner().ok()?;
    crate::let_go(w.free);
    let mut sum = Crc::new();
    for s in &w.sums {
        sum.combine(s.as_ref()?);
    }
    (w.rest.is_empty() && sum.sum() == crc).then_some(out)
}

/// What the threads know together.
struct Work<'a> {
    /// The next piece to unpack.
    next: usize,
    /// The first piece of which it is not known yet what stands before it.
    after: usize,
    /// Those unpacked that wait for the ones before them, and how many letters they have.
    waiting: Vec<Option<(Vec<u16>, usize)>>,
    /// Where they go, from `after` on.
    rest: &'a mut [u8],
    /// The last letters before `after`.
    window: Vec<u8>,
    /// Those whose places can be put in.
    #[allow(clippy::type_complexity)]
    ready: Vec<(usize, Vec<u16>, usize, Known, &'a mut [u8])>,
    /// Memory that was used already.
    free: Vec<Vec<u16>>,
    sums: Vec<Option<Crc>>,
    failed: bool,
}

/// Tells the others when a thread falls over, or they would wait for its piece for ever.
struct Fell<'a, 'b>(&'a Mutex<Work<'b>>, &'a Condvar);

impl Drop for Fell<'_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).failed = true;
            self.1.notify_all();
        }
    }
}

impl Work<'_> {
    /// Piece `i` is unpacked. `None`: there is more than there should be.
    fn came(&mut self, i: usize, p: Vec<u16>, len: usize) -> Option<()> {
        self.waiting[i] = Some((p, len));
        while let Some((p, len)) = self.waiting.get_mut(self.after).and_then(Option::take) {
            // (its last letters are all that is needed to go on with the next, so this is little)
            let table = Known::new(&self.window);
            self.window.iter_mut().zip(&p[len..]).for_each(|(to, v)| *to = table.0[*v as usize]);
            let (this, more) = std::mem::take(&mut self.rest).split_at_mut_checked(len)?;
            self.rest = more;
            self.ready.push((self.after, p, len, table, this));
            self.after += 1;
        }
        Some(())
    }
}

/// What each value of a piece stands for, once the letters before it are known.
struct Known(Box<[u8; 1 << 16]>);

impl Known {
    fn new(window: &[u8]) -> Known {
        let mut all = Box::new([0; 1 << 16]);
        (0..256).for_each(|i| all[i] = i as u8);
        all[256..256 + WINDOW].copy_from_slice(window);
        Known(all)
    }
}

/// Makes room for a piece of about `share` letters, behind the places they may stand for.
fn begin(out: &mut Vec<u16>, share: usize, room: &AtomicI64) -> Option<()> {
    if out.is_empty() {
        // (some more than its share: a longer list costs nothing until it is written to)
        grow(out, WINDOW + ROOM + share * 5 / 4, room)?;
        (0..WINDOW).for_each(|k| out[k] = 256 + k as u16);
    }
    Some(())
}

fn grow(out: &mut Vec<u16>, to: usize, room: &AtomicI64) -> Option<()> {
    let more = to.checked_sub(out.len())? as i64;
    if room.fetch_sub(more, Ordering::Relaxed) < more {
        return None;
    }
    if out.is_empty() {
        *out = vec![0; to];
    } else {
        out.resize(to, 0);
    }
    Some(())
}

/// How much of 128 four lengths of codes fill, each of three bits.
const FILLED: [u16; 1 << 12] = {
    let mut all = [0; 1 << 12];
    let mut i = 0;
    while i < 4 << 12 {
        let len = (i >> 2) >> (3 * (i & 3)) & 7;
        if len > 0 {
            all[i >> 2] += 128 >> len;
        }
        i += 1;
    }
    all
};

/// Where between two bits a block begins, as far as its head tells. (Only of those with codes of their own, and not the last one: the
/// others have no rules to be known by.)
fn find(data: &[u8], from: usize, to: usize, cancel: &AtomicBool) -> Option<usize> {
    let mut lens = [0; 320];
    // (five bytes at a time, as the head is looked at up to its 17th bit)
    const STEP: usize = 5;
    for (n, byte) in (from / 8..to / 8).step_by(STEP).enumerate() {
        if n % 1024 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        let w = u64::from_le_bytes(*data.get(byte..)?.first_chunk()?);
        // for each bit at once: not the last block, codes of its own; no more of the ones and of the others than there are
        let mut may = !w & !(w >> 1) & w >> 2 & !(w >> 4 & w >> 5 & w >> 6 & w >> 7) & !(w >> 9 & w >> 10 & w >> 11 & w >> 12) & ((1 << (8 * STEP)) - 1);
        while may != 0 {
            let bit = may.trailing_zeros() as usize;
            may &= may - 1;
            let at = byte * 8 + bit;
            let w = w >> bit;
            // (nearly all others end here: the codes for the lengths of the codes have to fill what there is exactly)
            let mut r = Bits::new(data, at + 17);
            r.fill();
            let own = r.word & ((1 << (3 * ((w >> 13 & 15) + 4))) - 1);
            if (0..5).map(|i| FILLED[(own >> (12 * i) & 0xfff) as usize] as u32).sum::<u32>() != 128 {
                continue;
            }
            let mut r = Bits::new(data, at + 3);
            if let Some((n, _)) = lengths(&mut r, &mut lens)
                && r.at() <= data.len() * 8
                // (one of 256 letters and more is the end; a block that has no other is none)
                && lens[..n].iter().filter(|l| **l > 0).count() > 1
            {
                return Some(at);
            }
        }
    }
    None
}

/// The stream bit by bit.
struct Bits<'a> {
    data: &'a [u8],
    /// The bits read ahead, the next one lowest.
    word: u64,
    have: u32,
    /// The next byte to read ahead.
    next: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], at: usize) -> Self {
        let mut r = Bits { data, word: 0, have: 0, next: at / 8 };
        r.fill();
        r.skip((at % 8) as u32);
        r
    }

    /// Reads ahead: at least 56 bits are there then. (Behind the end there are zeros; who reads asks [`Bits::at`] now and then.)
    #[inline(always)]
    fn fill(&mut self) {
        let word = match self.data.get(self.next..self.next + 8) {
            Some(b) => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            None => self.last(),
        };
        self.word |= word << self.have;
        self.next += (63 - self.have as usize) >> 3;
        self.have |= 56;
    }

    #[cold]
    fn last(&self) -> u64 {
        self.data.get(self.next..).unwrap_or_default().iter().take(8).enumerate().map(|(i, b)| (*b as u64) << (8 * i)).sum()
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.word >>= n;
        self.have -= n;
    }

    #[inline(always)]
    fn take(&mut self, n: u32) -> usize {
        let v = self.word & ((1 << n) - 1);
        self.skip(n);
        v as usize
    }

    /// The bit that comes next.
    fn at(&self) -> usize {
        self.next * 8 - self.have as usize
    }
}

/// The lengths of the codes of a block, those of its letters and those of its distances behind them: how many there are of the first and
/// of the second kind.
fn lengths(r: &mut Bits, lens: &mut [u8; 320]) -> Option<(usize, usize)> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    r.fill();
    let (letters, distances, codes) = (r.take(5) + 257, r.take(5) + 1, r.take(4) + 4);
    if letters > 286 || distances > 30 {
        return None;
    }
    let mut own = [0u8; 19];
    r.fill();
    for i in &ORDER[..codes.min(17)] {
        own[*i] = r.take(3) as u8;
    }
    r.fill();
    for i in &ORDER[codes.min(17)..codes] {
        own[*i] = r.take(3) as u8;
    }
    let own = Code::new(&own)?;
    if !own.full {
        return None;
    }
    let mut table = [(0u8, 0u8); 128];
    own.each(|symbol, len, code| (code..128).step_by(1 << len).for_each(|i| table[i] = (symbol as u8, len as u8)));
    let mut n = 0;
    while n < letters + distances {
        r.fill();
        let (symbol, len) = table[(r.word & 127) as usize];
        r.skip(len as u32);
        let (value, times) = match symbol {
            0..16 => (symbol, 1),
            16 => (lens[n.checked_sub(1)?], 3 + r.take(2)),
            17 => (0, 3 + r.take(3)),
            _ => (0, 11 + r.take(7)),
        };
        if n + times > letters + distances {
            return None;
        }
        lens[n..n + times].fill(value);
        n += times;
    }
    // (a block without an end is none)
    if lens[256] == 0 {
        return None;
    }
    Code::new(&lens[..letters])?;
    Code::new(&lens[letters..n])?;
    Some((letters, distances))
}

/// A set of codes, which follow from their lengths alone.
struct Code {
    /// How many there are of each length.
    count: [u16; 16],
    /// What they stand for, in the order of the codes.
    symbols: [u16; 320],
    /// There is no row of bits that begins with none of them.
    full: bool,
}

impl Code {
    /// `None` when there are more codes than can be told apart, or fewer than there have to be. (A single one may stand alone.)
    fn new(lens: &[u8]) -> Option<Code> {
        let mut count = [0u16; 16];
        lens.iter().for_each(|l| count[*l as usize] += 1);
        count[0] = 0;
        let filled: u32 = (1..16).map(|l| (count[l] as u32) << (15 - l)).sum();
        let full = filled == 1 << 15;
        if !full && (filled > 1 << 15 || count[2..].iter().any(|n| *n > 0)) {
            return None;
        }
        let mut from = [0u16; 16];
        (1..16).for_each(|l| from[l] = from[l - 1] + count[l - 1]);
        let mut symbols = [0; 320];
        for (symbol, l) in lens.iter().enumerate().filter(|(_, l)| **l > 0) {
            symbols[from[*l as usize] as usize] = symbol as u16;
            from[*l as usize] += 1;
        }
        Some(Code { count, symbols, full })
    }

    /// Each symbol, how long its code is, and the code as it stands in the stream, its first bit lowest.
    fn each(&self, mut f: impl FnMut(u16, u32, usize)) {
        let (mut code, mut i) = (0u32, 0);
        for len in 1..16u32 {
            for _ in 0..self.count[len as usize] {
                f(self.symbols[i], len, (code << (32 - len)).reverse_bits() as usize);
                (code, i) = (code + 1, i + 1);
            }
            code <<= 1;
        }
    }

    /// Reads a code bit by bit.
    fn slow(&self, word: u64) -> Option<(u16, u32)> {
        let (mut code, mut first, mut i) = (0u32, 0u32, 0u32);
        for len in 1..16 {
            code |= (word >> (len - 1) & 1) as u32;
            let n = self.count[len] as u32;
            if code < first + n {
                return Some((self.symbols[(i + code - first) as usize], len as u32));
            }
            (i, first, code) = (i + n, (first + n) << 1, code << 1);
        }
        None
    }
}

const LETTER_BITS: u32 = 12;
const DISTANCE_BITS: u32 = 10;

// An entry of the tables: in its lowest byte how many bits it takes. That of a length or a distance has in the next byte how many more
// bits belong to it, and from bit 16 on the least it stands for.
/// One letter from bit 8 on or two, the second from bit 16 on.
const LETTERS: u32 = 1 << 31;
const TWO: u32 = 1 << 30;
const END: u32 = 1 << 29;

fn letter(symbol: u16, len: u32) -> Option<u32> {
    Some(match symbol {
        0..256 => LETTERS | (symbol as u32) << 8 | len,
        256 => END | len,
        257..265 => (symbol as u32 - 254) << 16 | len,
        285 => 258 << 16 | len,
        265..285 => {
            let (step, more) = ((symbol as u32 - 261) % 4, (symbol as u32 - 261) / 4);
            (3 + ((4 + step) << more)) << 16 | more << 8 | len
        }
        _ => return None,
    })
}

fn distance(symbol: u16, len: u32) -> Option<u32> {
    let s = symbol as u32;
    Some(match s {
        0..4 => (s + 1) << 16 | len,
        4..30 => {
            let more = s / 2 - 1;
            (1 + ((2 + s % 2) << more)) << 16 | more << 8 | len
        }
        _ => return None,
    })
}

/// The codes of a block, and what the next bits mean for all short ones (0: a long one, or none).
struct Codes {
    letters: Code,
    distances: Code,
    letter: [u32; 1 << LETTER_BITS],
    distance: [u32; 1 << DISTANCE_BITS],
}

impl Codes {
    fn new(lens: &[u8], letters: usize) -> Option<Box<Codes>> {
        let mut c = Box::new(Codes {
            letters: Code::new(&lens[..letters])?,
            distances: Code::new(&lens[letters..])?,
            letter: [0; 1 << LETTER_BITS],
            distance: [0; 1 << DISTANCE_BITS],
        });
        let Codes { letters, distances, letter: by_letter, distance: by_distance } = &mut *c;
        letters.each(|symbol, len, code| {
            if len <= LETTER_BITS
                && let Some(e) = letter(symbol, len)
            {
                (code..by_letter.len()).step_by(1 << len).for_each(|i| by_letter[i] = e);
            }
        });
        distances.each(|symbol, len, code| {
            if len <= DISTANCE_BITS
                && let Some(e) = distance(symbol, len)
            {
                (code..by_distance.len()).step_by(1 << len).for_each(|i| by_distance[i] = e);
            }
        });
        // two letters at once where both fit (from the end on: those looked up are further ahead, and still have one)
        for i in (0..by_letter.len()).rev() {
            let one = by_letter[i];
            if one & LETTERS != 0 {
                let two = by_letter[i >> (one & 0xff)];
                if two & LETTERS != 0 && (one & 0xff) + (two & 0xff) <= LETTER_BITS {
                    by_letter[i] = (one + (two & 0xff)) | TWO | (two & 0xff00) << 8;
                }
            }
        }
        Some(c)
    }

    /// Those a block without its own has.
    fn usual() -> Option<&'static Codes> {
        static USUAL: OnceLock<Option<Box<Codes>>> = OnceLock::new();
        let made = USUAL.get_or_init(|| {
            let mut lens = [5; 288 + 32];
            lens[..144].fill(8);
            lens[144..256].fill(9);
            lens[256..280].fill(7);
            lens[280..288].fill(8);
            Codes::new(&lens, 288)
        });
        made.as_deref()
    }

    #[cold]
    fn slow_letter(&self, word: u64) -> Option<u32> {
        self.letters.slow(word).and_then(|(s, len)| letter(s, len))
    }

    #[cold]
    fn slow_distance(&self, word: u64) -> Option<u32> {
        self.distances.slow(word).and_then(|(s, len)| distance(s, len))
    }
}

/// Unpacks the blocks from one bit to another (or to the end of the stream) behind the places in `out`: how many letters these are.
fn piece_of(data: &[u8], from: usize, to: usize, out: &mut Vec<u16>, room: &AtomicI64, cancel: &AtomicBool) -> Option<usize> {
    let mut r = Bits::new(data, from);
    let mut lens = [0; 320];
    let mut at = WINDOW;
    // (nothing stands before the first piece)
    let floor = if from == 0 { WINDOW } else { 0 };
    loop {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        r.fill();
        let last = r.take(1) == 1;
        match r.take(2) {
            0 => {
                r.skip(r.have % 8);
                let start = r.at() / 8;
                let head = data.get(start..start + 4)?;
                let len = u16::from_le_bytes([head[0], head[1]]);
                if len != !u16::from_le_bytes([head[2], head[3]]) {
                    return None;
                }
                let bytes = data.get(start + 4..start + 4 + len as usize)?;
                if at + bytes.len() + ROOM > out.len() {
                    grow(out, (at + bytes.len() + ROOM).max(out.len() + out.len() / 2), room)?;
                }
                out[at..at + bytes.len()].iter_mut().zip(bytes).for_each(|(to, b)| *to = *b as u16);
                at += bytes.len();
                r = Bits::new(data, (start + 4 + bytes.len()) * 8);
            }
            1 => at = block(&mut r, Codes::usual()?, out, at, floor, room)?,
            2 => {
                let (letters, distances) = lengths(&mut r, &mut lens)?;
                at = block(&mut r, &*Codes::new(&lens[..letters + distances], letters)?, out, at, floor, room)?;
            }
            _ => return None,
        }
        // (one that goes past the beginning of the next piece: what was found there was none)
        let end = r.at();
        if end > data.len() * 8 || end > to || last && to != usize::MAX {
            return None;
        }
        if last || end == to {
            return Some(at - WINDOW);
        }
    }
}

fn block(r: &mut Bits, c: &Codes, all: &mut Vec<u16>, mut at: usize, floor: usize, room: &AtomicI64) -> Option<usize> {
    const LETTER: u64 = (1 << LETTER_BITS) - 1;
    const DISTANCE: u64 = (1 << DISTANCE_BITS) - 1;
    loop {
        if at + ROOM > all.len() {
            if r.next > r.data.len() + 8 {
                return None;
            }
            grow(all, all.len() + all.len() / 2, room)?;
        }
        let out = all.as_mut_slice();
        // as long as there is room
        while at + ROOM <= out.len() {
            r.fill();
            let mut e = c.letter[(r.word & LETTER) as usize];
            // (up to three times two letters with what was read ahead)
            for _ in 0..3 {
                if e & LETTERS == 0 {
                    break;
                }
                let to = &mut out[at..at + 2];
                (to[0], to[1]) = ((e >> 8 & 0xff) as u16, (e >> 16 & 0xff) as u16);
                at += 1 + (e >> 30 & 1) as usize;
                r.skip(e & 0xff);
                e = c.letter[(r.word & LETTER) as usize];
            }
            r.fill();
            if e == 0 {
                e = c.slow_letter(r.word)?;
            }
            if e & LETTERS != 0 {
                let to = &mut out[at..at + 2];
                (to[0], to[1]) = ((e >> 8 & 0xff) as u16, (e >> 16 & 0xff) as u16);
                at += 1 + (e >> 30 & 1) as usize;
                r.skip(e & 0xff);
                continue;
            }
            r.skip(e & 0xff);
            if e & END != 0 {
                return Some(at);
            }
            let len = (e >> 16) as usize + r.take(e >> 8 & 0xff);
            let mut d = c.distance[(r.word & DISTANCE) as usize];
            if d == 0 {
                d = c.slow_distance(r.word)?;
            }
            r.skip(d & 0xff);
            let back = (d >> 16) as usize + r.take(d >> 8 & 0xff);
            let from = at.checked_sub(back).filter(|f| *f >= floor)?;
            if back >= 8 {
                // (eight at a time, and some too many: they are written over)
                let mut k = 0;
                while k < len {
                    let eight: [u16; 8] = *out[from + k..].first_chunk()?;
                    *out[at + k..].first_chunk_mut()? = eight;
                    k += 8;
                }
            } else {
                (0..len).for_each(|k| out[at + k] = out[from + k]);
            }
            at += len;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn packed(text: &[u8], level: u32) -> Vec<u8> {
        let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(level));
        e.write_all(text).unwrap();
        e.finish().unwrap()
    }

    fn sum(text: &[u8]) -> u32 {
        let mut c = Crc::new();
        c.update(text);
        c.sum()
    }

    fn text(n: usize) -> Vec<u8> {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 12
        };
        (0..n).flat_map(|_| format!("<vertex x=\"{}\" y=\"{}.{}\" z=\"1\"/>\n", next(), next() % 90, next()).into_bytes()).collect()
    }

    fn many(data: &[u8], size: usize, crc: u32) -> Option<Vec<u8>> {
        // (as many threads on every computer: with too few of them it does nothing)
        rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap().install(|| unpack(data, size, crc, &AtomicBool::new(false)))
    }

    #[test]
    fn many_threads_unpack_what_one_does() {
        let mut t = text(120_000);
        // (letters that cannot be packed, rows of the same one, and text again)
        let noise: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8 ^ (i >> 7) as u8).collect();
        t.extend(&noise);
        t.extend(vec![b' '; 300_000]);
        t.extend(text(30_000));
        for level in [3, 6, 9] {
            let p = packed(&t, level);
            assert!(many(&p, t.len(), sum(&t)).is_some_and(|m| m == t), "{level}");
        }
        // (the quickest way to pack makes blocks that cannot be found)
        assert!(many(&packed(&t, 1), t.len(), sum(&t)).is_none_or(|m| m == t));
    }

    /// Blocks of each kind: bytes as they are, with the codes all know, with codes of their own.
    #[test]
    fn every_kind_of_block() {
        let mut t = text(20_000);
        t.extend((0..100_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8));
        t.extend(b"abcabcabcababababaaaaaaaaaaaaaaaa".repeat(50));
        for level in 0..10 {
            let (p, mut out) = (packed(&t, level), Vec::new());
            let (room, stop) = (AtomicI64::new(1 << 30), AtomicBool::new(false));
            begin(&mut out, 1000, &room).unwrap();
            let len = piece_of(&p, 0, usize::MAX, &mut out, &room, &stop);
            assert_eq!(len, Some(t.len()), "{level}");
            assert!(out[WINDOW..WINDOW + t.len()].iter().zip(&t).all(|(a, b)| *a == *b as u16), "{level}");
            // cut off anywhere: an end, and no fall
            for i in 1..60 {
                assert_eq!(piece_of(&p[..p.len() * i / 60], 0, usize::MAX, &mut out, &room, &stop), None);
            }
        }
    }

    #[test]
    fn what_is_wrong_is_left_to_the_usual_way() {
        let t = text(60_000);
        let p = packed(&t, 6);
        assert!(many(&p, t.len(), sum(&t)).is_some());
        assert!(many(&p, t.len(), sum(&t) ^ 1).is_none());
        assert!(many(&p, t.len() - 1, sum(&t)).is_none() && many(&p, t.len() + 1, sum(&t)).is_none());
        assert!(many(&p[..p.len() - 9], t.len(), sum(&t)).is_none());
        for i in 0..40 {
            let mut b = p.clone();
            let at = b.len() / 41 * (i + 1);
            b[at] ^= 1 << (i % 8);
            assert!(many(&b, t.len(), sum(&t)).is_none(), "{i}");
        }
        assert!(many(&packed(&vec![0; 200 << 20], 6), 200 << 20, 0).is_none());
        assert!(many(&vec![0xff; 1 << 20], 9 << 20, 0).is_none());
    }
}
