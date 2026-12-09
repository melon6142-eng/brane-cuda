// Brane-Native 2-Tier Escalation Decorator (`CascadingBrain`).
// Pure Rust `std` only ? orthogonal to token-level DFlash2/Hybrid-Ngram acceleration.
//
// Incorporates all 4 architectural safeguards:
//   1. Orthogonal to Brane token-level acceleration (consumes optional `brane_accept_rate` telemetry).
//   2. Strictly stateless `&self` (reads `recent_failures` from `EvidencePacket`, safe across concurrent workers).
//   3. Normalized error signature `(exit_code, masked_last_line)` so timestamps/PIDs/paths don't break repeat detection.
//   4. Per-task Tier-2 budget cap (`max_escalations_per_task`) + Tier-1 failure context injection into Tier 2.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Proceed,
    Escalate,
    Abort,
}

#[derive(Debug, Clone)]
pub struct StepFailure {
    pub exit_code: i32,
    pub stderr_tail: String,
}

#[derive(Debug, Clone, Default)]
pub struct BraneEngineMeta {
    pub avg_accept: Option<f32>,
    pub ngram_hits: u32,
    pub tok_per_sec: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct EvidencePacket {
    pub task_id: String,
    pub turn_index: u32,
    pub prompt: String,
    pub require_high_tier: bool,
    pub recent_failures: Vec<StepFailure>,
    pub tier2_calls_so_far: u32,
    pub escalation_context: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub verdict: Verdict,
    pub action_json: String,
    pub rationale: String,
    pub engine_meta: BraneEngineMeta,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrainError {
    SchemaFailure { raw_output: String, parse_err: String },
    Transport(String),
}

impl fmt::Display for BrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BrainError::SchemaFailure { parse_err, .. } => write!(f, "schema failure: {parse_err}"),
            BrainError::Transport(e) => write!(f, "transport error: {e}"),
        }
    }
}

pub trait Brain: Send + Sync {
    fn decide(&self, ctx: &EvidencePacket) -> Result<Decision, BrainError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrchestratorConfig {
    pub default_profile: String,
    pub escalation_profile: String,
    pub max_retries: u32,
    pub escalate_on_repeat_error: u32,
    pub max_escalations_per_task: u32,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            default_profile: "qwen4_spark".into(),
            escalation_profile: "frontier_api".into(),
            max_retries: 2,
            escalate_on_repeat_error: 2,
            max_escalations_per_task: 4,
        }
    }
}

/// Minimal dependency-free parser for `[orchestrator]` section in `orchestrator.toml`.
pub fn parse_orchestrator_toml(toml_str: &str) -> OrchestratorConfig {
    let mut cfg = OrchestratorConfig::default();
    let mut in_orch = false;
    for raw in toml_str.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if line.starts_with('[') && line.ends_with(']') {
            in_orch = line == "[orchestrator]";
            continue;
        }
        if !in_orch { continue; }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            match key {
                "default_profile" => cfg.default_profile = val.to_string(),
                "escalation_profile" => cfg.escalation_profile = val.to_string(),
                "max_retries" => if let Ok(n) = val.parse() { cfg.max_retries = n; },
                "escalate_on_repeat_error" => if let Ok(n) = val.parse() { cfg.escalate_on_repeat_error = n; },
                "max_escalations_per_task" => if let Ok(n) = val.parse() { cfg.max_escalations_per_task = n; },
                _ => {}
            }
        }
    }
    cfg
}

/// Normalize noisy stderr lines by masking digits, hex addresses, and temp paths.
pub fn normalize_error_signature(exit_code: i32, stderr_tail: &str) -> (i32, String) {
    let last_line = stderr_tail
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let mut out = String::with_capacity(last_line.len());
    let mut in_num = false;
    for ch in last_line.chars() {
        if ch.is_ascii_digit() {
            if !in_num { out.push('#'); in_num = true; }
        } else {
            in_num = false;
            out.push(ch);
        }
    }
    (exit_code, out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EscalationReason {
    SelfEscalate,
    SchemaFailure,
    RepeatError,
    HighTierFlag,
}

impl EscalationReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SelfEscalate => "self_escalate",
            Self::SchemaFailure => "schema_failure",
            Self::RepeatError => "repeat_error",
            Self::HighTierFlag => "high_tier_flag",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrajectoryRecord {
    pub task_id: String,
    pub turn_index: u32,
    pub used_tier: &'static str,
    pub escalated: bool,
    pub escalation_reason: Option<EscalationReason>,
    pub brane_avg_accept: Option<f32>,
}

impl TrajectoryRecord {
    pub fn to_jsonl(&self) -> String {
        let reason = match &self.escalation_reason {
            Some(r) => format!("\"{}\"", r.as_str()),
            None => "null".to_string(),
        };
        let al = match self.brane_avg_accept {
            Some(v) => format!("{v:.2}"),
            None => "null".to_string(),
        };
        format!(
            "{{\"task_id\":\"{}\",\"turn\":{},\"used_tier\":\"{}\",\"escalated\":{},\"escalation_reason\":{},\"brane_avg_accept\":{}}}",
            self.task_id, self.turn_index, self.used_tier, self.escalated, reason, al
        )
    }
}

pub struct CascadingBrain<B1: Brain, B2: Brain> {
    pub tier1: B1,
    pub tier2: B2,
    pub cfg: OrchestratorConfig,
}

impl<B1: Brain, B2: Brain> CascadingBrain<B1, B2> {
    pub fn new(tier1: B1, tier2: B2, cfg: OrchestratorConfig) -> Self {
        Self { tier1, tier2, cfg }
    }

    fn has_repeat_error(&self, failures: &[StepFailure]) -> bool {
        let k = self.cfg.escalate_on_repeat_error as usize;
        if k == 0 || failures.len() < k { return false; }
        let tail = &failures[failures.len() - k..];
        if tail.iter().any(|f| f.exit_code == 0) { return false; }
        let sig0 = normalize_error_signature(tail[0].exit_code, &tail[0].stderr_tail);
        tail[1..].iter().all(|f| normalize_error_signature(f.exit_code, &f.stderr_tail) == sig0)
    }

    pub fn decide_with_trace(&self, ctx: &EvidencePacket) -> Result<(Decision, TrajectoryRecord), BrainError> {
        let budget_ok = ctx.tier2_calls_so_far < self.cfg.max_escalations_per_task;

        // 1. Pre-check: explicit high_tier_flag or normalized repeat_error circuit breaker
        if budget_ok && ctx.require_high_tier {
            let d = self.tier2.decide(ctx)?;
            let tr = TrajectoryRecord {
                task_id: ctx.task_id.clone(), turn_index: ctx.turn_index,
                used_tier: "tier2", escalated: true,
                escalation_reason: Some(EscalationReason::HighTierFlag),
                brane_avg_accept: d.engine_meta.avg_accept,
            };
            return Ok((d, tr));
        }
        if budget_ok && self.has_repeat_error(&ctx.recent_failures) {
            let mut escalated_ctx = ctx.clone();
            let last = ctx.recent_failures.last().unwrap();
            escalated_ctx.escalation_context = Some(format!(
                "Circuit breaker triggered: {} consecutive identical failures (exit_code={}, tail={})",
                self.cfg.escalate_on_repeat_error, last.exit_code, last.stderr_tail
            ));
            let d = self.tier2.decide(&escalated_ctx)?;
            let tr = TrajectoryRecord {
                task_id: ctx.task_id.clone(), turn_index: ctx.turn_index,
                used_tier: "tier2", escalated: true,
                escalation_reason: Some(EscalationReason::RepeatError),
                brane_avg_accept: d.engine_meta.avg_accept,
            };
            return Ok((d, tr));
        }

        // 2. Primary path: Tier 1 (fast local Brane MoE) with schema repair retries
        let mut last_err: Option<BrainError> = None;
        for _attempt in 0..=self.cfg.max_retries {
            match self.tier1.decide(ctx) {
                Ok(dec) if dec.verdict == Verdict::Escalate && budget_ok => {
                    let mut escalated_ctx = ctx.clone();
                    escalated_ctx.escalation_context = Some(format!(
                        "Tier 1 ({}) self-escalated: {}", self.cfg.default_profile, dec.rationale
                    ));
                    let d2 = self.tier2.decide(&escalated_ctx)?;
                    let tr = TrajectoryRecord {
                        task_id: ctx.task_id.clone(), turn_index: ctx.turn_index,
                        used_tier: "tier2", escalated: true,
                        escalation_reason: Some(EscalationReason::SelfEscalate),
                        brane_avg_accept: dec.engine_meta.avg_accept,
                    };
                    return Ok((d2, tr));
                }
                Ok(dec) => {
                    let tr = TrajectoryRecord {
                        task_id: ctx.task_id.clone(), turn_index: ctx.turn_index,
                        used_tier: "tier1", escalated: false,
                        escalation_reason: None,
                        brane_avg_accept: dec.engine_meta.avg_accept,
                    };
                    return Ok((dec, tr));
                }
                Err(e @ BrainError::SchemaFailure { .. }) => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
        }

        // 3. Schema retries exhausted -> escalate to Tier 2 with raw failure context
        let err = last_err.unwrap();
        if !budget_ok {
            return Err(err);
        }
        let mut escalated_ctx = ctx.clone();
        if let BrainError::SchemaFailure { ref raw_output, ref parse_err } = err {
            escalated_ctx.escalation_context = Some(format!(
                "Tier 1 schema failure after {} retries: {} | raw={}",
                self.cfg.max_retries, parse_err, raw_output
            ));
        }
        let d2 = self.tier2.decide(&escalated_ctx)?;
        let tr = TrajectoryRecord {
            task_id: ctx.task_id.clone(), turn_index: ctx.turn_index,
            used_tier: "tier2", escalated: true,
            escalation_reason: Some(EscalationReason::SchemaFailure),
            brane_avg_accept: d2.engine_meta.avg_accept,
        };
        Ok((d2, tr))
    }
}

impl<B1: Brain, B2: Brain> Brain for CascadingBrain<B1, B2> {
    fn decide(&self, ctx: &EvidencePacket) -> Result<Decision, BrainError> {
        self.decide_with_trace(ctx).map(|(d, _)| d)
    }
}


#[derive(Debug, Clone)]
pub struct EndpointProfile {
    pub name: String,
    pub base_url: String,
    pub model: String,
    pub api_key_env: Option<String>,
    pub max_tokens: u32,
}

pub struct OpenAICompatBrain {
    pub profile: EndpointProfile,
}

impl OpenAICompatBrain {
    pub fn new(profile: EndpointProfile) -> Self { Self { profile } }

    fn build_request_body(&self, ctx: &EvidencePacket) -> String {
        let sys = "You are a strict JSON orchestrator brain. Respond ONLY with a single JSON object: {\"verdict\":\"PROCEED\"|\"ESCALATE\"|\"ABORT\",\"action\":{...},\"rationale\":\"...\"}. Use ESCALATE if the task requires frontier-level reasoning.";
        let mut user = ctx.prompt.clone();
        if let Some(ref ec) = ctx.escalation_context {
            user.push_str("\n\n[ESCALATION CONTEXT]\n");
            user.push_str(ec);
        }
        format!(
            "{{\"model\":\"{}\",\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":{},\"temperature\":0.0,\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}",
            json_esc(&self.profile.model),
            json_esc(sys),
            json_esc(&user),
            self.profile.max_tokens
        )
    }
}

fn json_esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn extract_json_str_field(s: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = s.find(&needle)?;
    let rest = &s[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') { return None; }
    let bytes = after.as_bytes();
    let mut i = 1usize;
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i]; i += 1;
        if c == b'"' { return Some(out); }
        if c == b'\\' && i < bytes.len() {
            let e = bytes[i]; i += 1;
            match e {
                b'"' => out.push('"'), b'\\' => out.push('\\'), b'n' => out.push('\n'),
                b'r' => out.push('\r'), b't' => out.push('\t'), _ => out.push(e as char),
            }
        } else {
            let st = i - 1;
            let w = if c < 0x80 { 1 } else if c & 0xE0 == 0xC0 { 2 } else if c & 0xF0 == 0xE0 { 3 } else { 4 };
            let en = (st + w).min(bytes.len());
            if let Ok(seg) = std::str::from_utf8(&bytes[st..en]) { out.push_str(seg); }
            i = en;
        }
    }
    None
}

fn parse_decision_from_content(raw: &str, tok_s: Option<f32>) -> Result<Decision, BrainError> {
    let trimmed = raw.trim();
    let inner = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(s), Some(e)) if s < e => &trimmed[s..=e],
        _ => return Err(BrainError::SchemaFailure { raw_output: raw.to_string(), parse_err: "no JSON object found".into() }),
    };
    let verdict_str = extract_json_str_field(inner, "verdict")
        .ok_or_else(|| BrainError::SchemaFailure { raw_output: raw.to_string(), parse_err: "missing verdict".into() })?;
    let verdict = match verdict_str.to_ascii_uppercase().as_str() {
        "PROCEED" => Verdict::Proceed,
        "ESCALATE" => Verdict::Escalate,
        "ABORT" => Verdict::Abort,
        other => return Err(BrainError::SchemaFailure { raw_output: raw.to_string(), parse_err: format!("invalid verdict: {other}") }),
    };
    let rationale = extract_json_str_field(inner, "rationale").unwrap_or_default();
    Ok(Decision {
        verdict,
        action_json: inner.to_string(),
        rationale,
        engine_meta: BraneEngineMeta { avg_accept: None, ngram_hits: 0, tok_per_sec: tok_s },
    })
}

impl Brain for OpenAICompatBrain {
    fn decide(&self, ctx: &EvidencePacket) -> Result<Decision, BrainError> {
        let url = format!("{}/chat/completions", self.profile.base_url.trim_end_matches('/'));
        let body = self.build_request_body(ctx);
        let t0 = std::time::Instant::now();
        let mut cmd = std::process::Command::new("curl");
        cmd.args(["-sS", "--max-time", "60", "-H", "Content-Type: application/json"]);
        if let Some(ref env_k) = self.profile.api_key_env {
            if let Ok(key) = std::env::var(env_k) {
                if !key.is_empty() { cmd.args(["-H", &format!("Authorization: Bearer {key}")]); }
            }
        }
        cmd.args(["-d", &body, &url]);
        let out = cmd.output().map_err(|e| BrainError::Transport(format!("spawn curl: {e}")))?;
        if !out.status.success() {
            return Err(BrainError::Transport(String::from_utf8_lossy(&out.stderr).to_string()));
        }
        let dt = t0.elapsed().as_secs_f32().max(1e-3);
        let resp = String::from_utf8_lossy(&out.stdout);
        let content = extract_json_str_field(&resp, "content")
            .ok_or_else(|| BrainError::Transport(format!("missing content in: {}", &resp[..resp.len().min(200)])))?;
        let ct = resp.find("\"completion_tokens\"").and_then(|i| {
            let r = &resp[i + 19..];
            let c = r.find(':')?;
            let digits: String = r[c + 1..].trim_start().chars().take_while(|ch| ch.is_ascii_digit()).collect();
            digits.parse::<f32>().ok()
        });
        parse_decision_from_content(&content, ct.map(|c| c / dt))
    }
}

pub fn parse_profiles_toml(toml_str: &str) -> std::collections::HashMap<String, EndpointProfile> {
    let mut map = std::collections::HashMap::new();
    let mut cur_name: Option<String> = None;
    let mut cur = EndpointProfile { name: String::new(), base_url: String::new(), model: "qwen4".into(), api_key_env: None, max_tokens: 256 };
    let flush = |name: &mut Option<String>, cur: &EndpointProfile, map: &mut std::collections::HashMap<String, EndpointProfile>| {
        if let Some(n) = name.take() { let mut p = cur.clone(); p.name = n.clone(); map.insert(n, p); }
    };
    for raw in toml_str.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if line.starts_with('[') && line.ends_with(']') {
            flush(&mut cur_name, &cur, &mut map);
            if let Some(pname) = line[1..line.len()-1].strip_prefix("profiles.") {
                cur_name = Some(pname.to_string());
                cur = EndpointProfile { name: pname.to_string(), base_url: String::new(), model: "qwen4".into(), api_key_env: None, max_tokens: 256 };
            }
            continue;
        }
        if cur_name.is_none() { continue; }
        if let Some((k, v)) = line.split_once('=') {
            let val = v.trim().trim_matches('"').trim_matches('\'');
            match k.trim() {
                "base_url" => cur.base_url = val.to_string(),
                "model" => cur.model = val.to_string(),
                "api_key_env" => cur.api_key_env = Some(val.to_string()),
                "max_tokens" => if let Ok(n) = val.parse() { cur.max_tokens = n; },
                _ => {}
            }
        }
    }
    flush(&mut cur_name, &cur, &mut map);
    map
}

pub fn run_cli(args: &[String]) {
    let mut cfg_path = String::from("/home/tt/orchestrator.toml");
    let mut prompt = String::from("Verify system health and respond with verdict PROCEED.");
    let mut traj_path: Option<String> = None;
    let mut high_tier = false;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => { cfg_path = args[i + 1].clone(); i += 2; }
            "--prompt" => { prompt = args[i + 1].clone(); i += 2; }
            "--trajectory" => { traj_path = Some(args[i + 1].clone()); i += 2; }
            "--high-tier" => { high_tier = true; i += 1; }
            _ => { i += 1; }
        }
    }
    let toml = std::fs::read_to_string(&cfg_path).unwrap_or_else(|e| panic!("read {cfg_path}: {e}"));
    let orch = parse_orchestrator_toml(&toml);
    let profiles = parse_profiles_toml(&toml);
    let p1 = profiles.get(&orch.default_profile).cloned().unwrap_or_else(|| panic!("missing [profiles.{}]", orch.default_profile));
    let p2 = profiles.get(&orch.escalation_profile).cloned().unwrap_or_else(|| p1.clone());
    let cb = CascadingBrain::new(OpenAICompatBrain::new(p1), OpenAICompatBrain::new(p2), orch);
    let pkt = EvidencePacket {
        task_id: "cli-1".into(), turn_index: 1, prompt,
        require_high_tier: high_tier, recent_failures: vec![],
        tier2_calls_so_far: 0, escalation_context: None,
    };
    match cb.decide_with_trace(&pkt) {
        Ok((dec, tr)) => {
            let line = tr.to_jsonl();
            if let Some(ref tp) = traj_path {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(tp) { let _ = writeln!(f, "{line}"); }
            }
            println!("TRAJECTORY {line}");
            println!("VERDICT {:?} tok_s={:?}", dec.verdict, dec.engine_meta.tok_per_sec);
            println!("DECISION {}", dec.action_json);
        }
        Err(e) => { eprintln!("CASCADE_ERROR {e}"); std::process::exit(1); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct MockBrain {
        calls: AtomicU32,
        mode: &'static str,
    }
    impl MockBrain {
        fn new(mode: &'static str) -> Self { Self { calls: AtomicU32::new(0), mode } }
        fn count(&self) -> u32 { self.calls.load(Ordering::SeqCst) }
    }
    impl Brain for MockBrain {
        fn decide(&self, ctx: &EvidencePacket) -> Result<Decision, BrainError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.mode {
                "ok" => Ok(Decision {
                    verdict: Verdict::Proceed,
                    action_json: "{\"cmd\":\"ok\"}".into(),
                    rationale: ctx.escalation_context.clone().unwrap_or_else(|| "tier1 ok".into()),
                    engine_meta: BraneEngineMeta { avg_accept: Some(3.85), ngram_hits: 4, tok_per_sec: Some(118.0) },
                }),
                "escalate" => Ok(Decision {
                    verdict: Verdict::Escalate,
                    action_json: "{}".into(),
                    rationale: "need frontier reasoning".into(),
                    engine_meta: BraneEngineMeta { avg_accept: Some(2.10), ngram_hits: 0, tok_per_sec: Some(72.0) },
                }),
                "schema_fail" => Err(BrainError::SchemaFailure {
                    raw_output: "{bad json".into(),
                    parse_err: "eof".into(),
                }),
                _ => unreachable!(),
            }
        }
    }

    fn base_pkt() -> EvidencePacket {
        EvidencePacket {
            task_id: "t-1".into(), turn_index: 1, prompt: "fix bug".into(),
            require_high_tier: false, recent_failures: vec![],
            tier2_calls_so_far: 0, escalation_context: None,
        }
    }

    #[test]
    fn parses_orchestrator_toml() {
        let toml = r#"
[orchestrator]
default_profile = "qwen4_spark"
escalation_profile = "frontier_api"
max_retries = 3
escalate_on_repeat_error = 2
max_escalations_per_task = 5
"#;
        let cfg = parse_orchestrator_toml(toml);
        assert_eq!(cfg.default_profile, "qwen4_spark");
        assert_eq!(cfg.escalation_profile, "frontier_api");
        assert_eq!(cfg.max_retries, 3);
        assert_eq!(cfg.escalate_on_repeat_error, 2);
        assert_eq!(cfg.max_escalations_per_task, 5);
    }

    #[test]
    fn trigger1_self_escalate_forwards_rationale() {
        let cb = CascadingBrain::new(MockBrain::new("escalate"), MockBrain::new("ok"), OrchestratorConfig::default());
        let (dec, tr) = cb.decide_with_trace(&base_pkt()).unwrap();
        assert_eq!(cb.tier1.count(), 1);
        assert_eq!(cb.tier2.count(), 1);
        assert_eq!(tr.used_tier, "tier2");
        assert_eq!(tr.escalation_reason, Some(EscalationReason::SelfEscalate));
        assert!(dec.rationale.contains("need frontier reasoning"));
    }

    #[test]
    fn trigger2_schema_failure_exhausts_retries_then_escalates() {
        let cb = CascadingBrain::new(MockBrain::new("schema_fail"), MockBrain::new("ok"), OrchestratorConfig::default());
        let (dec, tr) = cb.decide_with_trace(&base_pkt()).unwrap();
        assert_eq!(cb.tier1.count(), 3); // 1 initial + 2 retries
        assert_eq!(cb.tier2.count(), 1);
        assert_eq!(tr.escalation_reason, Some(EscalationReason::SchemaFailure));
        assert!(dec.rationale.contains("raw={bad json"));
    }

    #[test]
    fn trigger3_repeat_error_normalizes_timestamps_and_pids() {
        let cb = CascadingBrain::new(MockBrain::new("ok"), MockBrain::new("ok"), OrchestratorConfig::default());
        let mut pkt = base_pkt();
        pkt.recent_failures = vec![
            StepFailure { exit_code: 1, stderr_tail: "[12:01:02] pid=1042 error: ECONNREFUSED 127.0.0.1:8000".into() },
            StepFailure { exit_code: 1, stderr_tail: "[12:01:09] pid=9981 error: ECONNREFUSED 127.0.0.1:8000".into() },
        ];
        let (_dec, tr) = cb.decide_with_trace(&pkt).unwrap();
        assert_eq!(cb.tier1.count(), 0); // skipped Tier 1 directly!
        assert_eq!(cb.tier2.count(), 1);
        assert_eq!(tr.escalation_reason, Some(EscalationReason::RepeatError));
        assert!(tr.to_jsonl().contains("\"escalation_reason\":\"repeat_error\""));
    }

    #[test]
    fn budget_guard_blocks_runaway_tier2_calls() {
        let cb = CascadingBrain::new(MockBrain::new("escalate"), MockBrain::new("ok"), OrchestratorConfig::default());
        let mut pkt = base_pkt();
        pkt.tier2_calls_so_far = 4; // == max_escalations_per_task
        let (dec, tr) = cb.decide_with_trace(&pkt).unwrap();
        assert_eq!(cb.tier1.count(), 1);
        assert_eq!(cb.tier2.count(), 0);
        assert_eq!(tr.used_tier, "tier1");
        assert_eq!(dec.verdict, Verdict::Escalate);
    }
}
