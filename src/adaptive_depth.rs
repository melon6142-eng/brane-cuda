//! Cost-based draft depth. Geometric accept rate, no external crates.
//! k_draft is the number of drafted tokens. The verified width is k_draft + 1.

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveCosts {
    pub verify_one_ms: f64,
    pub verify_row_ms: f64,
    pub draft_base_ms: f64,
    pub draft_per_k_ms: f64,
    pub accept_p: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DepthChoice {
    pub k_draft: i32,
    pub block: i32,
    pub expect_tokens: f64,
    pub ms: f64,
    pub tok_per_s: f64,
}

/// Expected generated tokens for k drafted tokens at constant accept probability p.
/// Counts the chain 1 + p + ... + p^k, which is the usual speculative yield
/// (accepted drafts plus the bonus / repaired target token).
pub fn expect_tokens(k: i32, p: f64) -> f64 {
    let p = p.clamp(0.0, 0.999_999);
    let kk = k.max(0);
    if p >= 0.999_999 {
        return (kk + 1) as f64;
    }
    (1.0 - p.powi(kk + 1)) / (1.0 - p)
}

pub fn t_draft_ms(c: &AdaptiveCosts, k: i32) -> f64 {
    c.draft_base_ms + c.draft_per_k_ms * k as f64
}

pub fn t_verify_ms(c: &AdaptiveCosts, k: i32) -> f64 {
    // T_verify(k + 1) = first row + k extra rows.
    c.verify_one_ms + c.verify_row_ms * k as f64
}

pub fn throughput(c: &AdaptiveCosts, k: i32) -> f64 {
    let ms = t_draft_ms(c, k) + t_verify_ms(c, k);
    if ms <= 0.0 {
        return 0.0;
    }
    expect_tokens(k, c.accept_p) / ms * 1000.0
}

pub fn choose(c: &AdaptiveCosts) -> DepthChoice {
    let mut best_k = 3;
    let mut best_tp = -1.0;
    for k in 3..=7 {
        let tp = throughput(c, k);
        if tp > best_tp {
            best_tp = tp;
            best_k = k;
        }
    }
    let ms = t_draft_ms(c, best_k) + t_verify_ms(c, best_k);
    DepthChoice {
        k_draft: best_k,
        block: best_k + 1,
        expect_tokens: expect_tokens(best_k, c.accept_p),
        ms,
        tok_per_s: best_tp,
    }
}

/// Map an observed average accepted length at a long horizon to a geometric p.
pub fn p_from_al(al: f64) -> f64 {
    if al <= 1.0 {
        return 0.0;
    }
    (1.0 - 1.0 / al).clamp(0.0, 0.999_999)
}

#[repr(C)]
pub struct EmaAccept {
    pub p: f64,
    pub beta: f64,
}

impl EmaAccept {
    pub fn new(p0: f64, beta: f64) -> Self {
        Self {
            p: p0.clamp(0.0, 0.999_999),
            beta: beta.clamp(0.0, 0.999_999),
        }
    }
    pub fn observe(&mut self, accepted: u32, drafted: u32) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted as f64 / drafted as f64).clamp(0.0, 1.0);
        self.p = self.beta * self.p + (1.0 - self.beta) * rate;
    }
}

#[no_mangle]
pub extern "C" fn adaptive_depth_choose(c: *const AdaptiveCosts, out: *mut DepthChoice) -> i32 {
    if c.is_null() || out.is_null() {
        return 1;
    }
    unsafe {
        *out = choose(&*c);
    }
    0
}

#[no_mangle]
pub extern "C" fn adaptive_depth_expect(k: i32, p: f64) -> f64 {
    expect_tokens(k, p)
}

#[no_mangle]
pub extern "C" fn adaptive_set_costs(
    verify_one_ms: f64,
    verify_row_ms: f64,
    draft_base_ms: f64,
    draft_per_k_ms: f64,
    accept_p: f64,
) -> AdaptiveCosts {
    AdaptiveCosts {
        verify_one_ms,
        verify_row_ms,
        draft_base_ms,
        draft_per_k_ms,
        accept_p,
    }
}

#[cfg(test)]
fn scenario(al: f64) -> AdaptiveCosts {
    // Illustrative verify/draft costs for the unit test, not a measured GPU run.
    AdaptiveCosts {
        verify_one_ms: 8.0,
        verify_row_ms: 0.85,
        draft_base_ms: 1.15,
        draft_per_k_ms: 0.22,
        accept_p: p_from_al(al),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn yield_matches_closed_form() {
        let p: f64 = 0.5;
        let mut s = 0.0;
        for i in 0..=5 {
            s += p.powi(i);
        }
        let got = expect_tokens(5, p);
        assert!((got - s).abs() < 1e-12, "{got} vs {s}");
    }

    #[test]
    fn essay_beats_fixed_m8_code_and_math_go_deeper() {
        let essay = scenario(2.4);
        let code = scenario(3.2);
        let math = scenario(5.3);
        let e = choose(&essay);
        let c = choose(&code);
        let m = choose(&math);
        let essay_fixed = throughput(&essay, 7);
        let code_fixed = throughput(&code, 7);
        let math_fixed = throughput(&math, 7);
        eprintln!(
            "essay k {} tp {:.1} fixed {:.1} p {:.4}",
            e.k_draft, e.tok_per_s, essay_fixed, essay.accept_p
        );
        eprintln!(
            "code  k {} tp {:.1} fixed {:.1} p {:.4}",
            c.k_draft, c.tok_per_s, code_fixed, code.accept_p
        );
        eprintln!(
            "math  k {} tp {:.1} fixed {:.1} p {:.4}",
            m.k_draft, m.tok_per_s, math_fixed, math.accept_p
        );
        assert!(e.k_draft >= 3 && e.k_draft <= 7);
        assert!(e.block == e.k_draft + 1);
        assert!(e.tok_per_s + 1e-6 >= essay_fixed);
        assert!(c.tok_per_s + 1e-6 >= code_fixed);
        assert!(m.tok_per_s + 1e-6 >= math_fixed);
        assert!(m.k_draft >= e.k_draft, "higher accept rate should not pick a shorter draft");
        assert!(e.tok_per_s > essay_fixed * 1.01 || e.k_draft == 7);
    }

    #[test]
    fn ema_moves_toward_observation() {
        let mut ema = EmaAccept::new(0.5, 0.5);
        ema.observe(9, 10);
        assert!(ema.p > 0.5 && ema.p < 0.9);
    }

    #[test]
    fn choose_under_one_microsecond() {
        let c = scenario(3.2);
        let n = 200_000i32;
        let t0 = Instant::now();
        let mut sink = 0i32;
        for _ in 0..n {
            sink = sink.wrapping_add(choose(&c).k_draft);
        }
        let ns = t0.elapsed().as_nanos() as f64 / n as f64;
        eprintln!("choose_ns {ns:.1} sink {sink}");
        assert!(ns < 1000.0, "choose took {ns} ns");
    }

    #[test]
    fn c_abi_roundtrip() {
        let c = scenario(2.4);
        let mut out = DepthChoice {
            k_draft: 0,
            block: 0,
            expect_tokens: 0.0,
            ms: 0.0,
            tok_per_s: 0.0,
        };
        assert_eq!(adaptive_depth_choose(&c, &mut out), 0);
        assert_eq!(out.k_draft, choose(&c).k_draft);
        assert!((adaptive_depth_expect(4, 0.5) - expect_tokens(4, 0.5)).abs() < 1e-12);
    }
}
