//! Transposition table shared by all search threads.
//!
//! Each entry is two `AtomicU64`: `key ^ data` and `data`. A reader accepts
//! an entry only if the two words still agree with its key, so an entry torn
//! by two threads writing at once reads as a miss instead of as garbage
//! (the "lockless hashing" trick of chess engines).
//!
//! Entries are grouped in 4-slot (64-byte cache-line) buckets to reduce hash
//! collisions under multi-threaded Lazy SMP search.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

/// Selectivity level for 100% exact endgame entries (fits in 3 bits `0..=7`).
pub const SEL_EXACT: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The score is at least this (a beta cut-off).
    Lower = 1,
    /// The score is at most this (no move raised alpha).
    Upper = 2,
    Exact = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
    /// Best move (square), 64 for none.
    pub mv: u8,
    /// Selectivity confidence (`0` = midgame, `1..6` = selective endgame, `7` = exact).
    pub sel: u8,
}

pub struct Tt {
    slots: Vec<[AtomicU64; 2]>,
    /// Buckets of four 16-byte slots (one 64-byte cache line).
    mask: usize,
    generation: AtomicU64,
}

impl Tt {
    /// A table of about `megabytes` (rounded down to a power of two).
    pub fn new(megabytes: usize) -> Self {
        let slots = ((megabytes.max(1) << 20) / 16).max(4);
        let slots = 1usize << (usize::BITS - 1 - slots.leading_zeros());
        Tt {
            slots: (0..slots).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect(),
            mask: (slots - 1) & !3,
            generation: AtomicU64::new(1),
        }
    }

    /// Start a new search: older entries become the first to be replaced.
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Relaxed);
    }

    pub fn clear(&self) {
        for slot in &self.slots {
            slot[0].store(0, Relaxed);
            slot[1].store(0, Relaxed);
        }
    }

    fn generation(&self) -> u64 {
        self.generation.load(Relaxed) & 0x3F
    }

    #[inline(always)]
    fn read(&self, i: usize) -> (u64, u64) {
        let data = self.slots[i][1].load(Relaxed);
        (self.slots[i][0].load(Relaxed) ^ data, data)
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let i = key as usize & self.mask;
        for j in i..i + 4 {
            let (k, data) = self.read(j);
            if k == key && data != 0 {
                return Some(decode(data));
            }
        }
        None
    }

    #[inline]
    pub fn store(&self, key: u64, score: i32, depth: i32, bound: Bound, mv: u8) {
        self.store_sel(key, score, depth, bound, mv, 0);
    }

    #[inline]
    pub fn store_sel(&self, key: u64, score: i32, depth: i32, bound: Bound, mv: u8, sel: u8) {
        let i = key as usize & self.mask;
        let generation = self.generation();
        let mut victim = i;
        let mut worst = i32::MAX;
        for j in i..i + 4 {
            let (k, d) = self.read(j);
            if d == 0 {
                victim = j;
                break;
            }
            if k == key {
                let old = decode(d);
                let old_gen = (d >> 33) & 0x3F;
                let keep_mv = if mv < 64 { mv } else { old.mv };
                // Avoid overwriting a deeper/more-selective entry from the same search
                // with a shallower bound (e.g., from a ProbCut or LMR probe).
                if old_gen == generation
                    && bound != Bound::Exact
                    && (depth < old.depth || (depth == old.depth && sel < old.sel))
                {
                    return;
                }
                let data = encode(score, depth, bound, keep_mv, generation, sel);
                self.slots[j][0].store(key ^ data, Relaxed);
                self.slots[j][1].store(data, Relaxed);
                return;
            }
            let old = decode(d);
            let same_gen = i32::from(((d >> 33) & 0x3F) == generation);
            let prio = same_gen * 4096 + old.depth * 8 + i32::from(old.sel);
            if prio < worst {
                worst = prio;
                victim = j;
            }
        }
        let data = encode(score, depth, bound, mv, generation, sel);
        self.slots[victim][0].store(key ^ data, Relaxed);
        self.slots[victim][1].store(data, Relaxed);
    }
}

fn encode(score: i32, depth: i32, bound: Bound, mv: u8, generation: u64, sel: u8) -> u64 {
    u64::from(score as i16 as u16)
        | (depth.clamp(0, 255) as u64) << 16
        | (bound as u64) << 24
        | u64::from(mv & 0x7F) << 26
        | generation << 33
        | u64::from(sel & 7) << 39
}

fn decode(data: u64) -> Entry {
    Entry {
        score: i32::from(data as u16 as i16),
        depth: ((data >> 16) & 0xFF) as i32,
        bound: match (data >> 24) & 3 {
            1 => Bound::Lower,
            2 => Bound::Upper,
            _ => Bound::Exact,
        },
        mv: ((data >> 26) & 0x7F) as u8,
        sel: ((data >> 39) & 7) as u8,
    }
}
