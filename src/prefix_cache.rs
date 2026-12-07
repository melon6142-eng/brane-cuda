//! Radix prefix-state cache. 64-token blocks, 128-bit hash, full token compare.
//! Byte budget is virtual (GDN/PLE + KV). Snapshots themselves are not stored here.

pub const BLOCK: usize = 64;
const GDN_PLE_BYTES: u64 = 62 * 1024 * 1024;
const QSA_PER_POS: u64 = 20 * 1024;
const DFLASH_PER_POS: u64 = 10 * 1024;
const META_TAIL: u64 = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub pos: usize,
    pub idx_k: u64,
    pub idx_raw: u64,
    pub multi_keep: u64,
    pub last_token: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixHit {
    pub slot_id: usize,
    pub matched_len: usize,
    pub last_token: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocPlan {
    pub slot_id: usize,
    pub evict_slots: Vec<usize>,
    pub bytes: u64,
    pub inserted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub live_slots: usize,
    pub bytes_used: u64,
    pub budget: u64,
    pub pinned: usize,
}

/// ~62 MiB GDN+PLE, plus per-position QSA BF16 KV and DFlash2 KV, plus the four scalars.
pub fn slot_state_bytes(pos: usize) -> u64 {
    GDN_PLE_BYTES + (pos as u64) * (QSA_PER_POS + DFLASH_PER_POS) + META_TAIL
}

/// 128-bit hash. No external crate. Not a cryptographic MAC.
pub fn hash128(tokens: &[i64]) -> u128 {
    let mut a: u64 = 0x6a09_e667_f3bc_c909;
    let mut b: u64 = 0xbb67_ae85_84ca_a73b;
    for &t in tokens {
        let x = t as u64;
        a = a.wrapping_mul(0x9E37_79B1_85EB_CA87).wrapping_add(x ^ b.rotate_left(7));
        b = (b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ x).rotate_left(13);
    }
    a ^= (tokens.len() as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    b ^= a.rotate_left(17);
    ((a as u128) << 64) | (b as u128)
}

/// Hash match is not enough. Different tokens with the same hash are a miss.
pub fn confirm_block(stored_hash: u128, stored: &[i64], query_hash: u128, query: &[i64]) -> bool {
    stored_hash == query_hash && stored == query
}

struct Node {
    children: Vec<Child>,
    /// Slot whose key ends on this block boundary. `None` if only a waypoint.
    boundary_slot: Option<usize>,
    /// Slots whose key ends in the partial tail under this node.
    partials: Vec<Partial>,
}

struct Child {
    hash: u128,
    block: Vec<i64>,
    node: usize,
}

struct Partial {
    hash: u128,
    tail: Vec<i64>,
    slot: usize,
}

struct Slot {
    live: bool,
    pinned: bool,
    bytes: u64,
    last_used: u64,
    node: usize,
    /// `None` when the key ends on a block boundary.
    partial_idx: Option<usize>,
    tokens: Vec<i64>,
    meta: SlotMeta,
}

pub struct PrefixCache {
    budget: u64,
    used: u64,
    clock: u64,
    nodes: Vec<Node>,
    slots: Vec<Slot>,
    free: Vec<usize>,
}

impl PrefixCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget: budget_bytes,
            used: 0,
            clock: 1,
            nodes: vec![Node { children: Vec::new(), boundary_slot: None, partials: Vec::new() }],
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub fn slot_meta(&self, slot_id: usize) -> Option<&SlotMeta> {
        self.slots.get(slot_id).filter(|s| s.live).map(|s| &s.meta)
    }

    pub fn stats(&self) -> CacheStats {
        let live_slots = self.slots.iter().filter(|s| s.live).count();
        let pinned = self.slots.iter().filter(|s| s.live && s.pinned).count();
        CacheStats { live_slots, bytes_used: self.used, budget: self.budget, pinned }
    }

    pub fn clear(&mut self) {
        self.used = 0;
        self.nodes.clear();
        self.nodes.push(Node { children: Vec::new(), boundary_slot: None, partials: Vec::new() });
        self.slots.clear();
        self.free.clear();
    }

    pub fn pin(&mut self, slot_id: usize) {
        if let Some(s) = self.slots.get_mut(slot_id) {
            if s.live {
                s.pinned = true;
            }
        }
    }

    pub fn unpin(&mut self, slot_id: usize) {
        if let Some(s) = self.slots.get_mut(slot_id) {
            if s.live {
                s.pinned = false;
            }
        }
    }

    pub fn touch(&mut self, slot_id: usize) {
        if self.slots.get(slot_id).map(|s| s.live).unwrap_or(false) {
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot_id].last_used = self.clock;
        }
    }

    /// Longest cached prefix. `matched_len` is at most `tokens.len() - 1`, so the
    /// last prompt token is always recomputed. Empty input, or a match that would
    /// clamp to zero, is a miss.
    pub fn lookup_longest(&mut self, tokens: &[i64]) -> Option<PrefixHit> {
        if tokens.is_empty() {
            return None;
        }
        let (slot_id, covered) = self.find_longest(tokens)?;
        let matched_len = covered.min(tokens.len() - 1);
        if matched_len == 0 {
            return None;
        }
        self.touch(slot_id);
        Some(PrefixHit { slot_id, matched_len, last_token: tokens[matched_len - 1] })
    }

    pub fn insert(&mut self, tokens: &[i64], meta: SlotMeta) -> AllocPlan {
        if tokens.is_empty() {
            return AllocPlan { slot_id: usize::MAX, evict_slots: Vec::new(), bytes: 0, inserted: false };
        }
        let bytes = slot_state_bytes(meta.pos);
        if let Some(existing) = self.slot_covering_exact(tokens) {
            return self.replace_existing(existing, tokens, meta, bytes);
        }
        if bytes > self.budget {
            return AllocPlan { slot_id: usize::MAX, evict_slots: Vec::new(), bytes, inserted: false };
        }
        let mut evict_slots = Vec::new();
        while self.used + bytes > self.budget {
            match self.lru_unpinned() {
                Some(id) => {
                    self.evict(id);
                    evict_slots.push(id);
                }
                None => {
                    return AllocPlan { slot_id: usize::MAX, evict_slots, bytes, inserted: false };
                }
            }
        }
        let slot_id = self.alloc_slot(tokens.to_vec(), meta, bytes);
        self.attach(slot_id);
        AllocPlan { slot_id, evict_slots, bytes, inserted: true }
    }

    fn find_longest(&self, tokens: &[i64]) -> Option<(usize, usize)> {
        let mut node = 0usize;
        let mut off = 0usize;
        let mut best: Option<(usize, usize)> = None;
        loop {
            if off + BLOCK <= tokens.len() {
                let block = &tokens[off..off + BLOCK];
                let h = hash128(block);
                if let Some(ci) = self.child_confirmed(node, h, block) {
                    node = self.nodes[node].children[ci].node;
                    off += BLOCK;
                    if let Some(sid) = self.nodes[node].boundary_slot {
                        if self.slots[sid].live && self.slots[sid].tokens.len() == off {
                            best = Some((sid, off));
                        }
                    }
                    continue;
                }
            }
            break;
        }
        let remain = &tokens[off..];
        let mut best_len = best.map(|(_, n)| n).unwrap_or(0);
        for p in &self.nodes[node].partials {
            if p.tail.len() > remain.len() || p.tail.len() + off <= best_len {
                continue;
            }
            let h = hash128(&remain[..p.tail.len()]);
            if confirm_block(p.hash, &p.tail, h, &remain[..p.tail.len()]) && self.slots[p.slot].live {
                best_len = off + p.tail.len();
                best = Some((p.slot, best_len));
            }
        }
        best
    }

    fn child_confirmed(&self, node: usize, hash: u128, block: &[i64]) -> Option<usize> {
        for (i, c) in self.nodes[node].children.iter().enumerate() {
            if confirm_block(c.hash, &c.block, hash, block) {
                return Some(i);
            }
        }
        None
    }

    fn slot_covering_exact(&self, tokens: &[i64]) -> Option<usize> {
        let (sid, n) = self.find_longest(tokens)?;
        if n == tokens.len() && self.slots[sid].tokens == tokens {
            Some(sid)
        } else {
            None
        }
    }

    fn replace_existing(&mut self, slot_id: usize, tokens: &[i64], meta: SlotMeta, bytes: u64) -> AllocPlan {
        let old = self.slots[slot_id].bytes;
        if bytes > old && self.used - old + bytes > self.budget {
            let mut evict_slots = Vec::new();
            while self.used - old + bytes > self.budget {
                match self.lru_unpinned_except(slot_id) {
                    Some(id) => {
                        self.evict(id);
                        evict_slots.push(id);
                    }
                    None => {
                        return AllocPlan { slot_id, evict_slots, bytes, inserted: false };
                    }
                }
            }
        }
        self.used = self.used - old + bytes;
        self.clock = self.clock.wrapping_add(1);
        let pinned = self.slots[slot_id].pinned;
        let node = self.slots[slot_id].node;
        let partial_idx = self.slots[slot_id].partial_idx;
        self.slots[slot_id] = Slot {
            live: true,
            pinned,
            bytes,
            last_used: self.clock,
            node,
            partial_idx,
            tokens: tokens.to_vec(),
            meta,
        };
        AllocPlan { slot_id, evict_slots: Vec::new(), bytes, inserted: true }
    }

    fn alloc_slot(&mut self, tokens: Vec<i64>, meta: SlotMeta, bytes: u64) -> usize {
        self.clock = self.clock.wrapping_add(1);
        self.used += bytes;
        let slot = Slot {
            live: true,
            pinned: false,
            bytes,
            last_used: self.clock,
            node: 0,
            partial_idx: None,
            tokens,
            meta,
        };
        if let Some(id) = self.free.pop() {
            self.slots[id] = slot;
            id
        } else {
            self.slots.push(slot);
            self.slots.len() - 1
        }
    }

    fn attach(&mut self, slot_id: usize) {
        let tokens = self.slots[slot_id].tokens.clone();
        let mut node = 0usize;
        let mut off = 0usize;
        while off + BLOCK <= tokens.len() {
            let block = tokens[off..off + BLOCK].to_vec();
            let h = hash128(&block);
            if let Some(ci) = self.child_confirmed(node, h, &block) {
                node = self.nodes[node].children[ci].node;
            } else {
                let new_id = self.nodes.len();
                self.nodes.push(Node { children: Vec::new(), boundary_slot: None, partials: Vec::new() });
                self.nodes[node].children.push(Child { hash: h, block, node: new_id });
                node = new_id;
            }
            off += BLOCK;
        }
        self.slots[slot_id].node = node;
        if off == tokens.len() {
            self.nodes[node].boundary_slot = Some(slot_id);
            self.slots[slot_id].partial_idx = None;
        } else {
            let tail = tokens[off..].to_vec();
            let hash = hash128(&tail);
            let idx = self.nodes[node].partials.len();
            self.nodes[node].partials.push(Partial { hash, tail, slot: slot_id });
            self.slots[slot_id].partial_idx = Some(idx);
        }
    }

    fn lru_unpinned(&self) -> Option<usize> {
        self.lru_unpinned_except(usize::MAX)
    }

    fn lru_unpinned_except(&self, except: usize) -> Option<usize> {
        let mut best: Option<(u64, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if i == except || !s.live || s.pinned {
                continue;
            }
            if best.map(|(u, _)| s.last_used < u).unwrap_or(true) {
                best = Some((s.last_used, i));
            }
        }
        best.map(|(_, i)| i)
    }

    fn evict(&mut self, slot_id: usize) {
        if !self.slots[slot_id].live {
            return;
        }
        let node = self.slots[slot_id].node;
        let bytes = self.slots[slot_id].bytes;
        let partial_idx = self.slots[slot_id].partial_idx;
        if self.nodes[node].boundary_slot == Some(slot_id) {
            self.nodes[node].boundary_slot = None;
        }
        if let Some(idx) = partial_idx {
            if self.nodes[node].partials.get(idx).map(|p| p.slot) == Some(slot_id) {
                self.nodes[node].partials.remove(idx);
                for s in &mut self.slots {
                    if s.live && s.node == node {
                        if let Some(pi) = s.partial_idx {
                            if pi > idx {
                                s.partial_idx = Some(pi - 1);
                            }
                        }
                    }
                }
            }
        }
        self.used -= bytes;
        self.slots[slot_id].live = false;
        self.slots[slot_id].pinned = false;
        self.slots[slot_id].tokens.clear();
        self.free.push(slot_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(pos: usize, last: i64) -> SlotMeta {
        SlotMeta { pos, idx_k: 1, idx_raw: 2, multi_keep: 3, last_token: last }
    }

    fn seq(n: usize) -> Vec<i64> {
        (0..n as i64).collect()
    }

    #[test]
    fn empty_prompt_misses() {
        let mut c = PrefixCache::new(slot_state_bytes(8) * 4);
        assert!(c.lookup_longest(&[]).is_none());
        let plan = c.insert(&[], meta(0, 0));
        assert!(!plan.inserted);
        assert!(c.lookup_longest(&seq(1)).is_none());
    }

    #[test]
    fn full_match_clips_last_token() {
        let mut c = PrefixCache::new(slot_state_bytes(128) * 2);
        let t = seq(128);
        assert!(c.insert(&t, meta(128, t[127])).inserted);
        let hit = c.lookup_longest(&t).unwrap();
        assert_eq!(hit.matched_len, 127);
        assert!(hit.matched_len <= t.len() - 1);
        assert_eq!(hit.last_token, t[126]);
        let longer = seq(200);
        let hit = c.lookup_longest(&longer).unwrap();
        assert_eq!(hit.matched_len, 128);
        assert_eq!(hit.last_token, longer[127]);
    }

    #[test]
    fn multiturn_grows_the_hit() {
        let mut c = PrefixCache::new(slot_state_bytes(256) * 4);
        let turn1 = seq(80);
        let turn2 = seq(160);
        let a = c.insert(&turn1, meta(80, turn1[79]));
        let b = c.insert(&turn2, meta(160, turn2[159]));
        assert!(a.inserted && b.inserted);
        assert_ne!(a.slot_id, b.slot_id);
        let h1 = c.lookup_longest(&turn1).unwrap();
        assert_eq!(h1.slot_id, a.slot_id);
        assert_eq!(h1.matched_len, 79);
        let h2 = c.lookup_longest(&turn2).unwrap();
        assert_eq!(h2.slot_id, b.slot_id);
        assert_eq!(h2.matched_len, 159);
        let mid = seq(100);
        let hm = c.lookup_longest(&mid).unwrap();
        assert_eq!(hm.slot_id, a.slot_id);
        assert_eq!(hm.matched_len, 80);
    }

    #[test]
    fn budget_evicts_lru_and_respects_pins() {
        let bytes = slot_state_bytes(64);
        let mut c = PrefixCache::new(bytes * 2 + 10);
        let a = c.insert(&seq(64), meta(64, 63));
        let b = c.insert(&(64..128).collect::<Vec<_>>(), meta(64, 127));
        assert!(a.inserted && b.inserted);
        assert!(c.stats().bytes_used <= c.stats().budget);
        c.touch(a.slot_id);
        let third: Vec<i64> = (128..192).collect();
        let plan = c.insert(&third, meta(64, 191));
        assert!(plan.inserted);
        assert_eq!(plan.evict_slots, vec![b.slot_id]);
        assert!(c.lookup_longest(&(64..128).collect::<Vec<_>>()).is_none());
        assert!(c.lookup_longest(&seq(64)).is_some());

        c.pin(a.slot_id);
        let fourth: Vec<i64> = (192..256).collect();
        let plan = c.insert(&fourth, meta(64, 255));
        assert!(plan.inserted);
        assert!(!plan.evict_slots.contains(&a.slot_id));
        assert!(c.lookup_longest(&seq(64)).unwrap().slot_id == a.slot_id);
        c.unpin(a.slot_id);
        c.clear();
        assert_eq!(c.stats().live_slots, 0);
        assert_eq!(c.stats().bytes_used, 0);
    }

    #[test]
    fn hash_collision_does_not_cross_hit() {
        assert!(!confirm_block(7, &[1, 2, 3], 7, &[1, 2, 9]));
        assert!(confirm_block(7, &[1, 2, 3], 7, &[1, 2, 3]));
        assert!(!confirm_block(7, &[1, 2, 3], 8, &[1, 2, 3]));

        let mut c = PrefixCache::new(slot_state_bytes(64) * 4);
        let mut x = vec![1i64; 64];
        let mut y = vec![1i64; 64];
        x[63] = 2;
        y[63] = 3;
        assert_ne!(hash128(&x), hash128(&y));
        let sx = c.insert(&x, meta(64, 2));
        let sy = c.insert(&y, meta(64, 3));
        assert_eq!(c.lookup_longest(&x).unwrap().slot_id, sx.slot_id);
        assert_eq!(c.lookup_longest(&y).unwrap().slot_id, sy.slot_id);
        let mut z = x.clone();
        z[63] = 4;
        assert!(c.lookup_longest(&z).is_none());

        // Same hash, different body: confirm_block refuses, so a forged child is invisible.
        let mut z = x.clone();
        z[0] = 99;
        c.nodes[0].children.push(Child { hash: hash128(&x), block: z.clone(), node: 0 });
        assert_eq!(c.lookup_longest(&x).unwrap().slot_id, sx.slot_id);
        let forged = c.child_confirmed(0, hash128(&x), &z).unwrap();
        assert_eq!(c.nodes[0].children[forged].block, z);
        assert_ne!(c.nodes[0].children[forged].block, x);
        assert!(c.lookup_longest(&z).is_none());
    }

    #[test]
    fn one_token_prompt_cannot_skip_itself() {
        let mut c = PrefixCache::new(slot_state_bytes(1) * 2);
        assert!(c.insert(&[42], meta(1, 42)).inserted);
        assert!(c.lookup_longest(&[42]).is_none());
    }
}
