//! Bitboard move generation for `(me, opp)` boards.

/// Columns 1–6: discs a horizontal or diagonal line can run through
/// without wrapping around the edge of the board.
const INNER_COLUMNS: u64 = 0x7E7E_7E7E_7E7E_7E7E;
const INNER: u64 = 0x007E_7E7E_7E7E_7E00;

pub const CORNERS: u64 = 0x8100_0000_0000_0081;

/// Legal moves of the side to move.
#[inline]
pub fn moves(me: u64, opp: u64) -> u64 {
    let empty = !(me | opp);
    let h = opp & INNER_COLUMNS;
    let d = opp & INNER;
    (lines(me, h, 1) | lines(me, opp, 8) | lines(me, d, 7) | lines(me, d, 9)) & empty
}

/// Squares just past a run of `mask` discs that starts next to one of `me`,
/// in both directions of the line with step `s`.
#[inline(always)]
fn lines(me: u64, mask: u64, s: u32) -> u64 {
    let mut l = mask & (me << s);
    let mut r = mask & (me >> s);
    for _ in 0..5 {
        l |= mask & (l << s);
        r |= mask & (r >> s);
    }
    (l << s) | (r >> s)
}

/// Discs flipped when the side to move plays `sq` (0 if the move is illegal).
#[inline]
pub fn flips(me: u64, opp: u64, sq: u32) -> u64 {
    let x = 1u64 << sq;
    let h = opp & INNER_COLUMNS;
    let d = opp & INNER;
    ray_up(me, h, x, 1)
        | ray_down(me, h, x, 1)
        | ray_up(me, opp, x, 8)
        | ray_down(me, opp, x, 8)
        | ray_up(me, d, x, 7)
        | ray_down(me, d, x, 7)
        | ray_up(me, d, x, 9)
        | ray_down(me, d, x, 9)
}

#[inline(always)]
fn ray_up(me: u64, mask: u64, x: u64, s: u32) -> u64 {
    let mut flipped = 0;
    let mut t = (x << s) & mask;
    while t != 0 {
        flipped |= t;
        t <<= s;
        if t & me != 0 {
            return flipped;
        }
        t &= mask;
    }
    0
}

#[inline(always)]
fn ray_down(me: u64, mask: u64, x: u64, s: u32) -> u64 {
    let mut flipped = 0;
    let mut t = (x >> s) & mask;
    while t != 0 {
        flipped |= t;
        t >>= s;
        if t & me != 0 {
            return flipped;
        }
        t &= mask;
    }
    0
}

/// The board after the side to move plays `sq` flipping `flipped`, from the
/// opponent's point of view.
#[inline(always)]
pub fn play(me: u64, opp: u64, sq: u32, flipped: u64) -> (u64, u64) {
    (opp & !flipped, me | flipped | (1u64 << sq))
}

/// A 64-bit hash of the position (the side to move is implied by `me`).
#[inline(always)]
pub fn hash(me: u64, opp: u64) -> u64 {
    let mut x = me.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ opp.rotate_left(29);
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ opp.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

const ROW_0: u64 = 0x0000_0000_0000_00FF;
const ROW_7: u64 = 0xFF00_0000_0000_0000;
const COL_0: u64 = 0x0101_0101_0101_0101;
const COL_7: u64 = 0x8080_8080_8080_8080;
const TOP_OR_LEFT: u64 = ROW_0 | COL_0;
const BOT_OR_RIGHT: u64 = ROW_7 | COL_7;
const TOP_OR_RIGHT: u64 = ROW_0 | COL_7;
const BOT_OR_LEFT: u64 = ROW_7 | COL_0;

/// Conservative bitmask of discs in `side` that can never be flipped for the
/// rest of the game (corners, full-line discs, and discs anchored on all four
/// axes by stable neighbours or full lines).
#[inline]
pub fn stable_discs(side: u64, opp: u64) -> u64 {
    let occ = side | opp;
    // Fast exit: without any corner or full edge, stability is almost always empty.
    if side & (CORNERS | ROW_0 | ROW_7 | COL_0 | COL_7) == 0 {
        return 0;
    }

    // Full horizontal rows and vertical columns.
    let mut fh = occ;
    fh &= fh >> 4;
    fh &= fh >> 2;
    fh &= fh >> 1;
    let full_h = (fh & COL_0).wrapping_mul(0xFF);

    let mut fv = occ;
    fv &= fv >> 32;
    fv &= fv >> 16;
    fv &= fv >> 8;
    let full_v = (fv & ROW_0).wrapping_mul(COL_0);

    // Full diagonals (both directions must be occupied to the board border).
    let (mut nw, mut se, mut ne, mut sw) = (occ, occ, occ, occ);
    for _ in 0..7 {
        nw &= (nw << 9) | TOP_OR_LEFT;
        se &= (se >> 9) | BOT_OR_RIGHT;
        ne &= (ne << 7) | TOP_OR_RIGHT;
        sw &= (sw >> 7) | BOT_OR_LEFT;
    }
    let full_d9 = nw & se;
    let full_d7 = ne & sw;

    let mut s = side & (CORNERS | (full_h & full_v & full_d7 & full_d9));
    // Propagate stability from corners and full lines until fixed point.
    loop {
        let h = full_h | COL_0 | COL_7 | ((s << 1) & !COL_0) | ((s >> 1) & !COL_7);
        let v = full_v | ROW_0 | ROW_7 | (s << 8) | (s >> 8);
        let d9 = full_d9
            | TOP_OR_LEFT
            | BOT_OR_RIGHT
            | ((s << 9) & !TOP_OR_LEFT)
            | ((s >> 9) & !BOT_OR_RIGHT);
        let d7 = full_d7
            | TOP_OR_RIGHT
            | BOT_OR_LEFT
            | ((s << 7) & !TOP_OR_RIGHT)
            | ((s >> 7) & !BOT_OR_LEFT);
        let next = s | (side & h & v & d9 & d7);
        if next == s {
            return s;
        }
        s = next;
    }
}
