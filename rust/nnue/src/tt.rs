//! Transposition table shared by all search threads.
//!
//! Each entry is two `AtomicU64`: `key ^ data` and `data`. A reader accepts
//! an entry only if the two words still agree with its key, so an entry torn
//! by two threads writing at once reads as a miss instead of as garbage
//! (the "lockless hashing" trick of chess engines).

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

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
}

pub struct Tt {
    slots: Vec<[AtomicU64; 2]>,
    /// Buckets of two slots: one kept by depth, one always replaced.
    mask: usize,
    generation: AtomicU64,
}

impl Tt {
    /// A table of about `megabytes` (rounded down to a power of two).
    pub fn new(megabytes: usize) -> Self {
        let slots = (megabytes.max(1) << 20) / 16;
        let slots = 1usize << (usize::BITS - 1 - slots.leading_zeros());
        Tt {
            slots: (0..slots).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect(),
            mask: (slots - 1) & !1,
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

    fn read(&self, i: usize) -> (u64, u64) {
        let data = self.slots[i][1].load(Relaxed);
        (self.slots[i][0].load(Relaxed) ^ data, data)
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        let i = key as usize & self.mask;
        for j in [i, i + 1] {
            let (k, data) = self.read(j);
            if k == key && data != 0 {
                return Some(decode(data));
            }
        }
        None
    }

    pub fn store(&self, key: u64, score: i32, depth: i32, bound: Bound, mv: u8) {
        let i = key as usize & self.mask;
        let generation = self.generation();
        let (k0, d0) = self.read(i);
        let old = decode(d0);
        // Slot 0 keeps the deepest entry of the current search; anything
        // else goes to slot 1.
        let j = if k0 == key || d0 == 0 || (d0 >> 33) & 0x3F != generation || depth >= old.depth {
            i
        } else {
            i + 1
        };
        let data = encode(score, depth, bound, mv, generation);
        self.slots[j][0].store(key ^ data, Relaxed);
        self.slots[j][1].store(data, Relaxed);
    }
}

fn encode(score: i32, depth: i32, bound: Bound, mv: u8, generation: u64) -> u64 {
    u64::from(score as i16 as u16)
        | (depth.clamp(0, 255) as u64) << 16
        | (bound as u64) << 24
        | u64::from(mv & 0x7F) << 26
        | generation << 33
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
    }
}
