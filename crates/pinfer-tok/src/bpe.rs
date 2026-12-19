//! Byte-pair merging with a priority queue.
//!
//! The rule is the usual one: repeatedly merge the adjacent pair with the
//! lowest rank, leftmost first when ranks tie (what HF `tokenizers` does).
//! A doubly linked list of symbols plus a min-heap of candidate pairs makes
//! it O(n log n) in the word length, so a megabyte of `a` costs no more than
//! the same text split into short words.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

const NONE: u32 = u32::MAX;

/// A fast hasher for the packed `(left, right)` pair keys. The pair table has
/// ~150k entries and is probed once per candidate pair, so SipHash would
/// dominate encode time.
#[derive(Default, Clone, Copy)]
pub(crate) struct MixHasher(u64);

impl Hasher for MixHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, i: u64) {
        // splitmix64 finaliser: every output bit depends on every input bit.
        let mut z = (self.0 ^ i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<MixHasher>>;

/// `(left id, right id)` → `(rank, merged id)`.
pub(crate) struct MergeTable {
    map: FastMap<u64, (u32, u32)>,
}

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

impl MergeTable {
    pub(crate) fn with_capacity(n: usize) -> MergeTable {
        MergeTable {
            map: FastMap::with_capacity_and_hasher(n, BuildHasherDefault::default()),
        }
    }

    /// Add a rule. If the pair is listed twice the later rule replaces the
    /// earlier one, as in HF `tokenizers` and the original GPT-2 code.
    pub(crate) fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
        self.map.insert(pair_key(left, right), (rank, merged));
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        self.map.get(&pair_key(left, right)).copied()
    }
}

/// A candidate merge of the symbol at `left` with the one after it. The ids
/// let a popped entry be recognised as stale if either side has changed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: u32,
    left_id: u32,
    right_id: u32,
    merged: u32,
}

/// Reusable buffers, so encoding a long text allocates once.
#[derive(Default)]
pub(crate) struct Scratch {
    id: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    heap: BinaryHeap<Reverse<Candidate>>,
}

impl MergeTable {
    /// Merge `ids` (one id per byte of a word) and append the result to `out`.
    pub(crate) fn merge_into(&self, ids: &[u32], out: &mut Vec<u32>, s: &mut Scratch) {
        let n = ids.len();
        if n < 2 {
            out.extend_from_slice(ids);
            return;
        }
        // Ids are u32 and so are list links; a word of 2^32 bytes would
        // need a 96 GiB buffer first. Fall back to plain bytes rather than wrap.
        if u32::try_from(n).is_err() || n >= NONE as usize {
            out.extend_from_slice(ids);
            return;
        }
        s.id.clear();
        s.id.extend_from_slice(ids);
        s.next.clear();
        s.next
            .extend((1..=n as u32).map(|i| if i as usize == n { NONE } else { i }));
        s.prev.clear();
        s.prev
            .extend((0..n as u32).map(|i| if i == 0 { NONE } else { i - 1 }));
        s.heap.clear();
        for (i, w) in ids.windows(2).enumerate() {
            self.push(&mut s.heap, i as u32, w[0], w[1]);
        }

        while let Some(Reverse(c)) = s.heap.pop() {
            let l = c.left as usize;
            if s.id[l] != c.left_id {
                continue;
            }
            let r = s.next[l];
            if r == NONE || s.id[r as usize] != c.right_id {
                continue;
            }
            let r = r as usize;
            s.id[l] = c.merged;
            let after = s.next[r];
            s.next[l] = after;
            if after != NONE {
                s.prev[after as usize] = l as u32;
            }
            s.id[r] = NONE; // dead: no live symbol has this id
            let before = s.prev[l];
            if before != NONE {
                let (bid, lid) = (s.id[before as usize], s.id[l]);
                self.push(&mut s.heap, before, bid, lid);
            }
            if after != NONE {
                let (lid, aid) = (s.id[l], s.id[after as usize]);
                self.push(&mut s.heap, l as u32, lid, aid);
            }
        }

        let mut i = 0u32;
        while i != NONE {
            out.push(s.id[i as usize]);
            i = s.next[i as usize];
        }
    }

    fn push(
        &self,
        heap: &mut BinaryHeap<Reverse<Candidate>>,
        left: u32,
        left_id: u32,
        right_id: u32,
    ) {
        if let Some((rank, merged)) = self.get(left_id, right_id) {
            heap.push(Reverse(Candidate {
                rank,
                left,
                left_id,
                right_id,
                merged,
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ids: 0..=3 are a,b,c,d; 10 = ab, 11 = bc, 12 = abc, 13 = cd.
    fn table(rules: &[(u32, u32, u32)]) -> MergeTable {
        let mut t = MergeTable::with_capacity(rules.len());
        for (rank, &(l, r, m)) in rules.iter().enumerate() {
            t.insert(l, r, rank as u32, m);
        }
        t
    }

    fn run(t: &MergeTable, ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        t.merge_into(ids, &mut out, &mut Scratch::default());
        out
    }

    #[test]
    fn lowest_rank_first() {
        // bc (rank 0) beats ab (rank 1): "abc" -> a, bc
        let t = table(&[(1, 2, 11), (0, 1, 10)]);
        assert_eq!(run(&t, &[0, 1, 2]), [0, 11]);
        // ab (rank 0) beats bc (rank 1): -> ab, c
        let t = table(&[(0, 1, 10), (1, 2, 11)]);
        assert_eq!(run(&t, &[0, 1, 2]), [10, 2]);
    }

    #[test]
    fn merged_symbols_keep_merging() {
        let t = table(&[(0, 1, 10), (10, 2, 12)]);
        assert_eq!(run(&t, &[0, 1, 2]), [12]);
        assert_eq!(run(&t, &[2, 0, 1, 2]), [2, 12]);
    }

    #[test]
    fn ties_go_leftmost() {
        // Rule a+a; "aaa" must merge the left pair first: (aa)a, not a(aa).
        let t = table(&[(0, 0, 10), (10, 0, 11), (0, 10, 12)]);
        assert_eq!(run(&t, &[0, 0, 0]), [11]);
        // With only a+a, "aaaa" -> aa aa.
        let t = table(&[(0, 0, 10)]);
        assert_eq!(run(&t, &[0, 0, 0, 0]), [10, 10]);
        assert_eq!(run(&t, &[0, 0, 0]), [10, 0]);
    }

    #[test]
    fn no_rules_no_change() {
        let t = table(&[]);
        assert_eq!(run(&t, &[3, 2, 1]), [3, 2, 1]);
        assert_eq!(run(&t, &[]), Vec::<u32>::new());
        assert_eq!(run(&t, &[7]), [7]);
    }

    #[test]
    fn stale_candidates_are_skipped() {
        // "abcd" with rules bc, ab, cd: bc merges first, so ab and cd are stale.
        let t = table(&[(1, 2, 11), (0, 1, 10), (2, 3, 13)]);
        assert_eq!(run(&t, &[0, 1, 2, 3]), [0, 11, 3]);
    }

    #[test]
    fn long_words_are_fast_and_correct() {
        let t = table(&[(0, 0, 10), (10, 10, 11), (11, 11, 12)]);
        let ids = vec![0u32; 1 << 20];
        let out = run(&t, &ids);
        assert_eq!(out.len(), (1 << 20) / 8);
        assert!(out.iter().all(|&x| x == 12));
    }
}
