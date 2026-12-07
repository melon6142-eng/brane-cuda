//! Prompt-lookup / suffix n-gram drafter. Longest of n = 6, 5, 4, 3.
//! Open-addressed rolling hash. Propose is a handful of probes, aimed at < 10 µs.

const NS: [usize; 4] = [6, 5, 4, 3];
const BASE: u64 = 0x9E37_79B1_85EB_CA87;
const MAX_K: usize = 7;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramProposal {
    pub tokens: Vec<i64>,
    pub matched_n: usize,
    pub hits: u32,
}

#[derive(Clone, Copy)]
struct Entry {
    used: bool,
    hash: u64,
    n: u8,
    pos: u32,
    prev: u32,
    count: u32,
}

pub struct NgramDrafter {
    buf: Vec<i64>,
    table: Vec<Entry>,
    mask: usize,
}

impl NgramDrafter {
    pub fn new() -> Self {
        Self::with_token_capacity(16_384)
    }

    pub fn with_token_capacity(tokens: usize) -> Self {
        let slots = (tokens.max(8) * NS.len() * 2).next_power_of_two();
        Self {
            buf: Vec::with_capacity(tokens),
            table: vec![Entry { used: false, hash: 0, n: 0, pos: 0, prev: u32::MAX, count: 0 }; slots],
            mask: slots - 1,
        }
    }

    pub fn tokens(&self) -> &[i64] {
        &self.buf
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        for e in &mut self.table {
            e.used = false;
        }
    }

    /// Replace the buffer and rebuild the index.
    pub fn ingest(&mut self, tokens: &[i64]) {
        self.clear();
        self.buf.extend_from_slice(tokens);
        self.reindex_all();
    }

    /// Append prompt, generated, or corpus tokens and index only the new windows.
    pub fn append(&mut self, tokens: &[i64]) {
        if tokens.is_empty() {
            return;
        }
        let start = self.buf.len();
        self.buf.extend_from_slice(tokens);
        self.grow_if_needed();
        for &n in &NS {
            if self.buf.len() < n {
                continue;
            }
            let from = start.saturating_sub(n - 1);
            self.index_range(n, from);
        }
    }

    /// Up to `max_k` (capped at 7) tokens that followed an earlier copy of the longest suffix.
    pub fn propose(&self, max_k: usize) -> Option<NgramProposal> {
        let k = max_k.min(MAX_K);
        if k == 0 {
            return None;
        }
        for &n in &NS {
            if self.buf.len() < n + 1 {
                continue;
            }
            let suffix_at = self.buf.len() - n;
            let h = mix(raw_hash(&self.buf[suffix_at..suffix_at + n]), n);
            if let Some((pos, hits)) = self.find_earlier(h, n, suffix_at) {
                let from = pos + n;
                if from >= self.buf.len() {
                    continue;
                }
                let take = k.min(self.buf.len() - from);
                if take == 0 {
                    continue;
                }
                return Some(NgramProposal {
                    tokens: self.buf[from..from + take].to_vec(),
                    matched_n: n,
                    hits,
                });
            }
        }
        None
    }

    fn grow_if_needed(&mut self) {
        let need = (self.buf.len().max(8) * NS.len() * 2).next_power_of_two();
        if need <= self.table.len() {
            return;
        }
        self.table = vec![Entry { used: false, hash: 0, n: 0, pos: 0, prev: u32::MAX, count: 0 }; need];
        self.mask = need - 1;
        self.reindex_all();
    }

    fn reindex_all(&mut self) {
        for e in &mut self.table {
            e.used = false;
        }
        for &n in &NS {
            if self.buf.len() >= n {
                self.index_range(n, 0);
            }
        }
    }

    fn index_range(&mut self, n: usize, from: usize) {
        let last = self.buf.len() - n;
        if from > last {
            return;
        }
        let mut h = raw_hash(&self.buf[from..from + n]);
        let pow = pow_base(n - 1);
        for pos in from..=last {
            if pos != from {
                let leave = self.buf[pos - 1] as u64;
                let enter = self.buf[pos + n - 1] as u64;
                h = h.wrapping_sub(leave.wrapping_mul(pow)).wrapping_mul(BASE).wrapping_add(enter);
            }
            self.insert_occ(mix(h, n), n as u8, pos as u32);
        }
    }

    fn insert_occ(&mut self, hash: u64, n: u8, pos: u32) {
        let mut i = (hash as usize) & self.mask;
        for _ in 0..self.table.len() {
            if !self.table[i].used {
                self.table[i] = Entry { used: true, hash, n, pos, prev: u32::MAX, count: 1 };
                return;
            }
            let same_key = self.table[i].hash == hash && self.table[i].n == n;
            if same_key && self.same(self.table[i].pos, pos, n) {
                self.table[i].prev = self.table[i].pos;
                self.table[i].pos = pos;
                self.table[i].count = self.table[i].count.saturating_add(1);
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn find_earlier(&self, hash: u64, n: usize, suffix_at: usize) -> Option<(usize, u32)> {
        let mut i = (hash as usize) & self.mask;
        for _ in 0..self.table.len() {
            let e = self.table[i];
            if !e.used {
                return None;
            }
            if e.hash == hash && e.n as usize == n {
                let (pos, hits) = if e.pos as usize == suffix_at {
                    if e.prev == u32::MAX {
                        return None;
                    }
                    (e.prev, e.count.saturating_sub(1))
                } else {
                    (e.pos, e.count)
                };
                if hits > 0 && self.tokens_eq(pos, suffix_at, n) {
                    return Some((pos as usize, hits));
                }
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    fn same(&self, a: u32, b: u32, n: u8) -> bool {
        self.tokens_eq(a, b as usize, n as usize)
    }

    fn tokens_eq(&self, pos: u32, at: usize, n: usize) -> bool {
        let p = pos as usize;
        if p + n > self.buf.len() || at + n > self.buf.len() {
            return false;
        }
        self.buf[p..p + n] == self.buf[at..at + n]
    }
}

impl Default for NgramDrafter {
    fn default() -> Self {
        Self::new()
    }
}

fn raw_hash(tokens: &[i64]) -> u64 {
    let mut h = 0u64;
    for &t in tokens {
        h = h.wrapping_mul(BASE).wrapping_add(t as u64);
    }
    h
}

fn mix(h: u64, n: usize) -> u64 {
    h ^ (n as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

fn pow_base(exp: usize) -> u64 {
    let mut p = 1u64;
    for _ in 0..exp {
        p = p.wrapping_mul(BASE);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn longest_suffix_beats_shorter_and_skips_self() {
        let mut d = NgramDrafter::new();
        let buf = vec![1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3, 4, 5, 6];
        d.ingest(&buf);
        let p = d.propose(7).unwrap();
        assert_eq!(p.matched_n, 6);
        assert_eq!(p.tokens, vec![9, 9, 1, 2, 3, 4, 5]);
        assert!(p.hits >= 1);
        d.append(&[7, 8]);
        assert!(d.propose(7).is_none());
    }

    #[test]
    fn unique_suffix_is_none_and_repeat_can_short_circuit() {
        let mut d = NgramDrafter::new();
        d.ingest(&[1, 2, 3, 4, 5, 6, 7]);
        assert!(d.propose(7).is_none());
        d.ingest(&[8, 8, 8, 1, 2, 3, 8, 8, 8]);
        let p = d.propose(7).unwrap();
        assert_eq!(p.matched_n, 3);
        assert_eq!(p.tokens, vec![1, 2, 3, 8, 8, 8]);
        assert!(p.tokens.len() <= 7);
    }

    #[test]
    fn prefers_n6_over_a_longer_n3_continuation() {
        let mut d = NgramDrafter::new();
        // n=3 match would continue with 100s, but n=6 also matches and must win.
        let mut buf = vec![4, 4, 4, 100, 100, 100, 100];
        buf.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        buf.extend_from_slice(&[9, 9, 9, 1, 2, 3, 4, 5, 6]);
        d.ingest(&buf);
        let p = d.propose(7).unwrap();
        assert_eq!(p.matched_n, 6);
        assert_eq!(p.tokens, vec![7, 9, 9, 9, 1, 2, 3]);
    }

    #[test]
    fn sixteen_k_ingest_and_propose_latency() {
        let mut src = Vec::with_capacity(16_384);
        let mut x: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..16_000 {
            x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            src.push((x >> 33) as i64);
        }
        // Plant a known 6-gram plus 7 followers at the start, then repeat the 6-gram at the end.
        let pattern = [-101i64, -102, -103, -104, -105, -106];
        let follow = [-201i64, -202, -203, -204, -205, -206, -207];
        src[..6].copy_from_slice(&pattern);
        src[6..13].copy_from_slice(&follow);
        src.truncate(16_384 - 6);
        while src.len() < 16_384 - 6 {
            src.push(0);
        }
        src.extend_from_slice(&pattern);
        assert_eq!(src.len(), 16_384);

        let mut d = NgramDrafter::with_token_capacity(16_384);
        let t0 = Instant::now();
        d.ingest(&src);
        let ingest_us = t0.elapsed().as_secs_f64() * 1e6;
        for _ in 0..64 {
            let _ = d.propose(7);
        }
        let loops = 2_000u32;
        let t1 = Instant::now();
        let mut sink = 0i64;
        for _ in 0..loops {
            let p = std::hint::black_box(d.propose(7)).unwrap();
            sink = std::hint::black_box(sink.wrapping_add(p.tokens[0]));
        }
        let propose_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(loops);
        assert_eq!(sink, follow[0] * i64::from(loops));
        eprintln!("ingest_us {ingest_us:.1} propose_us {propose_us:.3} matched {}", d.propose(7).unwrap().matched_n);
        assert!(propose_us < 10.0, "propose {propose_us:.3} µs");
        assert_eq!(d.propose(7).unwrap().tokens, follow.to_vec());
        assert_eq!(d.propose(7).unwrap().matched_n, 6);
    }
}
