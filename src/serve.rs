use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;

pub const THINK_OPEN: u32 = 248068;
pub const THINK_CLOSE: u32 = 248069;
pub const TOOL_CALL_OPEN: u32 = 248058;
pub const TOOL_CALL_CLOSE: u32 = 248059;
pub const IM_END: u32 = 248046;

#[derive(Clone, Debug)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
}

impl Delta {
    fn empty() -> Self {
        Self { reasoning: String::new(), content: String::new() }
    }
    fn join(mut self, other: Delta) -> Delta {
        self.reasoning.push_str(&other.reasoning);
        self.content.push_str(&other.content);
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase { Hold, Explicit, Content, Done }

pub struct ThinkSplitter {
    phase: Phase,
    pending: String,
    reasoning: String,
    content: String,
    finished: bool,
    pending_tokens: usize,
    reasoning_tokens: usize,
}

impl ThinkSplitter {
    pub fn new() -> Self {
        Self {
            phase: Phase::Hold, pending: String::new(), reasoning: String::new(), content: String::new(),
            finished: false, pending_tokens: 0, reasoning_tokens: 0,
        }
    }
    pub fn new_content() -> Self {
        Self {
            phase: Phase::Content, pending: String::new(), reasoning: String::new(), content: String::new(),
            finished: false, pending_tokens: 0, reasoning_tokens: 0,
        }
    }
    pub fn reasoning(&self) -> &str { &self.reasoning }
    pub fn content(&self) -> &str { &self.content }
    pub fn reasoning_tokens(&self) -> usize { self.reasoning_tokens }

    pub fn push_token(&mut self, id: u32, piece: &str) -> Delta {
        if self.finished { return Delta::empty(); }
        if id == IM_END { return self.finish(); }
        if id == THINK_OPEN { return self.on_open(); }
        if id == THINK_CLOSE { return self.on_close(); }
        if id == TOOL_CALL_OPEN || id == TOOL_CALL_CLOSE { return self.push_piece(piece); }
        if id >= 248044 { return Delta::empty(); }
        self.push_piece(piece)
    }

    pub fn push_token_live(&mut self, id: u32, piece: &str) -> Delta {
        if self.phase == Phase::Hold && id != THINK_CLOSE && id != THINK_OPEN && id != IM_END && (id < 248044 || id == TOOL_CALL_OPEN || id == TOOL_CALL_CLOSE) {
            self.phase = Phase::Explicit;
        }
        self.push_token(id, piece)
    }

    pub fn finish(&mut self) -> Delta {
        if self.finished { return Delta::empty(); }
        self.finished = true;
        if self.phase == Phase::Hold {
            let reasoning = std::mem::take(&mut self.pending);
            self.reasoning_tokens += std::mem::take(&mut self.pending_tokens);
            self.reasoning.push_str(&reasoning);
            self.phase = Phase::Done;
            Delta { reasoning, content: String::new() }
        } else {
            self.phase = Phase::Done;
            Delta::empty()
        }
    }

    fn push_piece(&mut self, piece: &str) -> Delta {
        if self.finished { return Delta::empty(); }
        match self.phase {
            Phase::Hold => {
                self.pending_tokens += 1;
                if !piece.is_empty() { self.pending.push_str(piece); }
                Delta::empty()
            }
            Phase::Explicit => {
                self.reasoning_tokens += 1;
                if piece.is_empty() { return Delta::empty(); }
                self.reasoning.push_str(piece);
                Delta { reasoning: piece.to_string(), content: String::new() }
            }
            Phase::Content => {
                if piece.is_empty() { return Delta::empty(); }
                self.content.push_str(piece);
                Delta { reasoning: String::new(), content: piece.to_string() }
            }
            Phase::Done => Delta::empty(),
        }
    }

    fn on_open(&mut self) -> Delta {
        if self.phase != Phase::Hold && self.phase != Phase::Explicit { return Delta::empty(); }
        let pending = std::mem::take(&mut self.pending);
        self.reasoning_tokens += std::mem::take(&mut self.pending_tokens);
        self.reasoning.push_str(&pending);
        self.phase = Phase::Explicit;
        Delta { reasoning: pending, content: String::new() }
    }

    fn on_close(&mut self) -> Delta {
        match self.phase {
            Phase::Hold => {
                let reasoning = std::mem::take(&mut self.pending);
                self.reasoning_tokens += std::mem::take(&mut self.pending_tokens);
                self.reasoning.push_str(&reasoning);
                self.phase = Phase::Content;
                Delta { reasoning, content: String::new() }
            }
            Phase::Explicit => { self.phase = Phase::Content; Delta::empty() }
            Phase::Content | Phase::Done => Delta::empty(),
        }
    }
}

pub struct Sampler {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self { temperature, top_k, top_p, state: seed }
    }
    pub fn filtered(&self, logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        if self.top_k > 0 && self.top_k < idx.len() {
            let k = self.top_k;
            idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            idx.truncate(k);
            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        }
        let mut scores: Vec<f32> = idx.iter().map(|&i| logits[i] / self.temperature).collect();
        let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for score in &mut scores { *score = (*score - max).exp(); }
        if self.top_p < 1.0 {
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let sum: f32 = scores.iter().sum();
            let mut cum = 0.0f32;
            let mut keep = 1usize;
            for (n, &j) in order.iter().enumerate() {
                cum += scores[j] / sum.max(1e-12);
                keep = n + 1;
                if cum >= self.top_p { break; }
            }
            let mut kept = vec![false; scores.len()];
            for &j in order.iter().take(keep) { kept[j] = true; }
            for (j, score) in scores.iter_mut().enumerate() {
                if !kept[j] { *score = 0.0; }
            }
        }
        (idx, scores)
    }
    pub fn sample(&mut self, logits: &[f32]) -> usize {
        if logits.is_empty() { return 0; }
        if self.temperature <= 0.0 { return argmax(logits); }
        let (idx, scores) = self.filtered(logits);
        self.draw(&idx, &scores)
    }
    pub fn can_use_topk128(&self) -> bool {
        self.temperature > 0.0 && (self.top_p < 1.0 || (self.top_k > 0 && self.top_k <= 128))
    }
    pub fn filtered_sparse(&self, ids: &[i32], vals: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let mut n = ids.len().min(vals.len());
        if self.top_k > 0 && self.top_k < n {
            n = self.top_k;
        }
        if n == 0 { return (Vec::new(), Vec::new()); }
        let idx: Vec<usize> = ids[..n].iter().map(|&id| id.max(0) as usize).collect();
        let mut scores: Vec<f32> = vals[..n].iter().map(|&v| v / self.temperature).collect();
        let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for score in &mut scores { *score = (*score - max).exp(); }
        if self.top_p < 1.0 {
            let sum: f32 = scores.iter().sum();
            let mut cum = 0.0f32;
            let mut keep = 1usize;
            for (j, &score) in scores.iter().enumerate() {
                cum += score / sum.max(1e-12);
                keep = j + 1;
                if cum >= self.top_p { break; }
            }
            for score in scores.iter_mut().skip(keep) { *score = 0.0; }
        }
        (idx, scores)
    }
    pub fn sample_sparse(&mut self, ids: &[i32], vals: &[f32]) -> usize {
        if ids.is_empty() || vals.is_empty() { return 0; }
        if self.temperature <= 0.0 { return ids[0].max(0) as usize; }
        let (idx, scores) = self.filtered_sparse(ids, vals);
        self.draw(&idx, &scores)
    }
    pub fn unit(&mut self) -> f64 { self.next_unit() }
    pub fn prob_of(idx: &[usize], scores: &[f32], token: usize) -> f32 {
        let sum: f32 = scores.iter().sum();
        if sum <= 0.0 || !sum.is_finite() { return 0.0; }
        for (j, &i) in idx.iter().enumerate() {
            if i == token { return scores[j] / sum; }
        }
        0.0
    }
    pub fn draw_except(&mut self, idx: &[usize], scores: &[f32], banned: usize) -> usize {
        let mut scores = scores.to_vec();
        for (j, &i) in idx.iter().enumerate() {
            if i == banned { scores[j] = 0.0; }
        }
        self.draw(idx, &scores)
    }
    fn draw(&mut self, idx: &[usize], scores: &[f32]) -> usize {
        if idx.is_empty() { return 0; }
        let sum: f32 = scores.iter().sum();
        if sum <= 0.0 || !sum.is_finite() { return idx[argmax(scores)]; }
        let draw = self.next_unit() * f64::from(sum);
        let mut acc = 0.0f64;
        for (j, score) in scores.iter().enumerate() {
            acc += f64::from(*score);
            if draw < acc { return idx[j]; }
        }
        idx[idx.len() - 1]
    }
    fn next_unit(&mut self) -> f64 {
        self.state = splitmix64(self.state);
        (self.state >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..values.len() {
        if values[i] > values[best] { best = i; }
    }
    best
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: String,
}

pub fn read_http(sock: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut header_end = None;
    while header_end.is_none() {
        let n = sock.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        buf.extend_from_slice(&tmp[..n]);
        header_end = buf.windows(4).position(|w| w == b"\r\n\r\n");
        if buf.len() > 8_000_000 { return Err("request too large".into()); }
    }
    let sep = header_end.ok_or("incomplete headers")?;
    let head = String::from_utf8_lossy(&buf[..sep]).to_string();
    let mut body = buf[sep + 4..].to_vec();
    let need = content_length(&head);
    while body.len() < need {
        let n = sock.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        body.extend_from_slice(&tmp[..n]);
    }
    if body.len() > need { body.truncate(need); }
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    Ok(HttpRequest { method, path, body: String::from_utf8_lossy(&body).to_string() })
}

fn content_length(head: &str) -> usize {
    for line in head.split("\r\n") {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            if let Ok(n) = rest.trim().parse() { return n; }
        }
    }
    0
}

pub fn write_http(sock: &mut TcpStream, content_type: &str, payload: &str) -> Result<(), String> {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    sock.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    sock.write_all(payload.as_bytes()).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())
}

pub fn write_error(sock: &mut TcpStream, status: &str, msg: &str) {
    let body = format!("{{\"error\":{}}}", json_escape(msg));
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = sock.write_all(head.as_bytes());
    let _ = sock.write_all(body.as_bytes());
}

pub fn json_compact(v: &crate::Json) -> String {
    match v {
        crate::Json::Null => "null".to_string(),
        crate::Json::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        crate::Json::Num(n) => {
            if n.is_finite() && n.fract() == 0.0 && (-9007199254740992.0..=9007199254740992.0).contains(n) {
                format!("{}", *n as i64)
            } else if n.is_finite() {
                format!("{n}")
            } else {
                "null".to_string()
            }
        }
        crate::Json::Str(s) => json_escape(s),
        crate::Json::Arr(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&json_compact(item));
            }
            out.push(']');
            out
        }
        crate::Json::Obj(entries) => {
            let mut out = String::from("{");
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&json_escape(k));
                out.push(':');
                out.push_str(&json_compact(val));
            }
            out.push('}');
            out
        }
    }
}

/// Serialize JSON matching Python `json.dumps(v, ensure_ascii=False)` default separators (`", "`, `": "`).
pub fn json_python_dumps(v: &crate::Json) -> String {
    match v {
        crate::Json::Null => "null".to_string(),
        crate::Json::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        crate::Json::Num(n) => {
            if n.is_finite() && n.fract() == 0.0 && (-9007199254740992.0..=9007199254740992.0).contains(n) {
                format!("{}", *n as i64)
            } else if n.is_finite() {
                format!("{n}")
            } else {
                "null".to_string()
            }
        }
        crate::Json::Str(s) => json_escape(s),
        crate::Json::Arr(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                out.push_str(&json_python_dumps(item));
            }
            out.push(']');
            out
        }
        crate::Json::Obj(entries) => {
            let mut out = String::from("{");
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                out.push_str(&json_escape(k));
                out.push_str(": ");
                out.push_str(&json_python_dumps(val));
            }
            out.push('}');
            out
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

fn strip_single_edge_newline(s: &str) -> &str {
    let s = if let Some(rest) = s.strip_prefix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_prefix('\n') {
        rest
    } else {
        s
    };
    if let Some(rest) = s.strip_suffix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_suffix('\n') {
        rest
    } else {
        s
    }
}

fn encode_xml_param(val: &str, schema_type: Option<&str>) -> String {
    match schema_type {
        Some("integer") => {
            let t = val.trim();
            if t.parse::<i64>().is_ok() { t.to_string() } else { json_escape(val) }
        }
        Some("number") => {
            let t = val.trim();
            if let Ok(v) = t.parse::<f64>() {
                if v.is_finite() { return t.to_string(); }
            }
            json_escape(val)
        }
        Some("boolean") => {
            let t = val.trim();
            if t == "true" || t == "false" { t.to_string() } else { json_escape(val) }
        }
        Some("object") | Some("array") => {
            let t = val.trim();
            if !t.is_empty() && std::panic::catch_unwind(|| crate::parse_json(t)).is_ok() {
                t.to_string()
            } else {
                json_escape(val)
            }
        }
        _ => json_escape(val),
    }
}

fn parse_xml_tool_call(
    block: &str,
    param_types: &HashMap<(String, String), String>,
) -> Option<ParsedToolCall> {
    let fn_pos = block.find("<function=")?;
    let after_prefix = &block[fn_pos + "<function=".len()..];
    let gt = after_prefix.find('>')?;
    let name = after_prefix[..gt].trim().to_string();
    if name.is_empty() { return None; }
    let after_gt = &after_prefix[gt + 1..];
    let fn_end = after_gt.find("</function>").unwrap_or(after_gt.len());
    let body = &after_gt[..fn_end];
    let mut kv_json: Vec<String> = Vec::new();
    let mut cur = 0usize;
    while let Some(rel_p) = body[cur..].find("<parameter=") {
        let k_start = cur + rel_p + "<parameter=".len();
        let Some(rel_k_end) = body[k_start..].find('>') else { break; };
        let k_end = k_start + rel_k_end;
        let key = body[k_start..k_end].trim();
        let v_start = k_end + 1;
        let Some(rel_v_end) = body[v_start..].find("</parameter>") else { break; };
        let v_end = v_start + rel_v_end;
        let raw_val = strip_single_edge_newline(&body[v_start..v_end]);
        let ty = param_types.get(&(name.clone(), key.to_string())).map(|s| s.as_str());
        kv_json.push(format!("{}:{}", json_escape(key), encode_xml_param(raw_val, ty)));
        cur = v_end + "</parameter>".len();
    }
    let arguments_json = format!("{{{}}}", kv_json.join(","));
    Some(ParsedToolCall { name, arguments_json })
}

fn parse_json_tool_call_fallback(block: &str) -> Option<ParsedToolCall> {
    let trimmed = block.trim();
    if !trimmed.starts_with('{') { return None; }
    let Ok(parsed) = std::panic::catch_unwind(|| crate::parse_json(trimmed)) else {
        return None;
    };
    let name = parsed.get("name")?.str()?.to_string();
    if name.is_empty() { return None; }
    let arguments_json = match parsed.get("arguments") {
        Some(v @ crate::Json::Obj(_)) => json_compact(v),
        Some(crate::Json::Str(s)) => s.clone(),
        Some(crate::Json::Null) | None => "{}".to_string(),
        Some(other) => json_compact(other),
    };
    Some(ParsedToolCall { name, arguments_json })
}

pub fn parse_tool_calls(
    content: &str,
    param_types: &HashMap<(String, String), String>,
) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut cur = 0usize;
    while let Some(rel_open) = content[cur..].find("<tool_call>") {
        let open_pos = cur + rel_open;
        visible.push_str(&content[cur..open_pos]);
        let inner_start = open_pos + "<tool_call>".len();
        let (block, next_cur) = if let Some(rel_close) = content[inner_start..].find("</tool_call>") {
            let close_pos = inner_start + rel_close;
            (&content[inner_start..close_pos], close_pos + "</tool_call>".len())
        } else {
            let tail = &content[inner_start..];
            if tail.contains("<function=") && tail.contains("</function>") {
                (tail, content.len())
            } else {
                visible.push_str(&content[open_pos..]);
                cur = content.len();
                break;
            }
        };
        if let Some(tc) = parse_xml_tool_call(block, param_types)
            .or_else(|| parse_json_tool_call_fallback(block))
        {
            calls.push(tc);
        } else {
            visible.push_str(&content[open_pos..next_cur]);
        }
        cur = next_cur;
    }
    if cur < content.len() {
        visible.push_str(&content[cur..]);
    }
    if calls.is_empty() {
        return (content.to_string(), calls);
    }
    (visible.trim().to_string(), calls)
}

fn usage(prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize, cached_tokens: u32) -> String {
    let cached = (cached_tokens as usize).min(prompt_tokens);
    format!(
        "{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"reasoning_tokens\":{reasoning_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":{cached}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}}}}",
        prompt_tokens + completion_tokens
    )
}

pub fn chat_body(
    model: &str, content: &str, reasoning: &str, ids: &[i64],
    prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize,
    finish: &str, cached_tokens: u32,
    tool_param_types: &HashMap<(String, String), String>,
) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let u = usage(prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens);
    let (visible, calls) = parse_tool_calls(content, tool_param_types);
    if !calls.is_empty() {
        let eff_finish = if finish == "stop" { "tool_calls" } else { finish };
        let tc_json: Vec<String> = calls.iter().enumerate().map(|(i, tc)| {
            format!(
                "{{\"id\":\"call_{i}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_escape(&tc.name), json_escape(&tc.arguments_json)
            )
        }).collect();
        return format!(
            "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"reasoning_content\":{},\"tool_calls\":[{}]}},\"finish_reason\":\"{eff_finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{u}}}",
            json_escape(model), json_escape(&visible), json_escape(reasoning), tc_json.join(",")
        );
    }
    format!(
        "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"reasoning_content\":{}}},\"finish_reason\":\"{finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{u}}}",
        json_escape(model), json_escape(content), json_escape(reasoning)
    )
}

pub fn chat_sse(model: &str, deltas: &[(String, String)], ids: &[i64], prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize, finish: &str, cached_tokens: u32) -> String {
    let mut sse = String::new();
    let n = deltas.len().max(1);
    if deltas.is_empty() {
        sse.push_str(&format!(
            "data: {{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
            json_escape(model)
        ));
    }
    for (i, (reasoning, content)) in deltas.iter().enumerate() {
        let last = i + 1 == deltas.len();
        let fin = if last { format!("\"{finish}\"") } else { "null".into() };
        let id_field = if last {
            let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
            format!(",\"token_ids\":[{id_json}]")
        } else { String::new() };
        let usage_field = if last { format!(",\"usage\":{}", usage(prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens)) } else { String::new() };
        sse.push_str(&format!(
            "data: {{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{},\"reasoning_content\":{}}},\"finish_reason\":{fin}{id_field}}}]{usage_field}}}\n\n",
            json_escape(model), json_escape(content), json_escape(reasoning)
        ));
    }
    let _ = n;
    sse.push_str("data: [DONE]\n\n");
    sse
}

pub fn completion_body(model: &str, text: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, finish: &str, cached_tokens: u32) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    format!(
        "{{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":\"{finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{}}}",
        json_escape(model), json_escape(text), usage(prompt_tokens, completion_tokens, 0, cached_tokens)
    )
}

pub fn logprobs_json_list(vals: &[Option<f32>]) -> String {
    let mut s = String::from("[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 { s.push(','); }
        match v {
            Some(x) => {
                if x.is_finite() {
                    s.push_str(&format!("{:.10}", x));
                } else {
                    s.push_str("null");
                }
            }
            None => s.push_str("null"),
        }
    }
    s.push(']');
    s
}

pub fn completion_body_with_logprobs(model: &str, text: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, finish: &str, cached_tokens: u32, vals: &[Option<f32>]) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let lp = logprobs_json_list(vals);
    format!(
        "{{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":\"{finish}\",\"logprobs\":{{\"token_logprobs\":{lp}}},\"token_ids\":[{id_json}]}}],\"usage\":{}}}",
        json_escape(model), json_escape(text), usage(prompt_tokens, completion_tokens, 0, cached_tokens)
    )
}

pub fn completion_finish_json_logprobs(model: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, finish: &str, cached_tokens: u32, vals: &[Option<f32>]) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let lp = logprobs_json_list(vals);
    format!(
        "{{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{finish}\",\"logprobs\":{{\"token_logprobs\":{lp}}},\"token_ids\":[{id_json}]}}],\"usage\":{}}}",
        json_escape(model), usage(prompt_tokens, completion_tokens, 0, cached_tokens)
    )
}

pub fn write_sse_open(sock: &mut TcpStream) -> Result<(), String> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    sock.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())
}

pub fn write_sse_event(sock: &mut TcpStream, json: &str) -> Result<(), String> {
    sock.write_all(b"data: ").map_err(|e| e.to_string())?;
    sock.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
    sock.write_all(b"\n\n").map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())
}

pub fn chat_role_json(model: &str) -> String {
    format!(
        "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
        json_escape(model)
    )
}

pub fn chat_delta_json(model: &str, reasoning: &str, content: &str) -> String {
    format!(
        "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{},\"reasoning_content\":{}}},\"finish_reason\":null}}]}}",
        json_escape(model), json_escape(content), json_escape(reasoning)
    )
}

pub fn chat_tool_call_delta_json(model: &str, index: usize, tc: &ParsedToolCall) -> String {
    format!(
        "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\"call_{index}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}",
        json_escape(model), json_escape(&tc.name), json_escape(&tc.arguments_json)
    )
}

pub struct StreamToolParser {
    buf: String,
    in_tool: bool,
    emitted: usize,
}

impl StreamToolParser {
    pub fn new() -> Self {
        Self { buf: String::new(), in_tool: false, emitted: 0 }
    }

    pub fn emitted_count(&self) -> usize {
        self.emitted
    }

    pub fn push(
        &mut self,
        content: &str,
        param_types: &HashMap<(String, String), String>,
    ) -> (String, Vec<(usize, ParsedToolCall)>) {
        let mut out_content = String::new();
        let mut out_calls = Vec::new();
        if content.is_empty() {
            return (out_content, out_calls);
        }
        self.buf.push_str(content);
        const OPEN: &str = "<tool_call>";
        const CLOSE: &str = "</tool_call>";
        loop {
            if !self.in_tool {
                if let Some(pos) = self.buf.find(OPEN) {
                    if pos > 0 {
                        out_content.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos);
                    }
                    self.in_tool = true;
                    continue;
                }
                let max_keep = (OPEN.len() - 1).min(self.buf.len());
                let mut keep = 0usize;
                for len in (1..=max_keep).rev() {
                    let start = self.buf.len() - len;
                    if self.buf.is_char_boundary(start) && OPEN.starts_with(&self.buf[start..]) {
                        keep = len;
                        break;
                    }
                }
                let flush_len = self.buf.len() - keep;
                if flush_len > 0 {
                    out_content.push_str(&self.buf[..flush_len]);
                    self.buf.drain(..flush_len);
                }
                break;
            } else {
                if let Some(end_rel) = self.buf.find(CLOSE) {
                    let block_end = end_rel + CLOSE.len();
                    let block = self.buf[..block_end].to_string();
                    self.buf.drain(..block_end);
                    self.in_tool = false;
                    let (vis, calls) = parse_tool_calls(&block, param_types);
                    if !calls.is_empty() {
                        for tc in calls {
                            let idx = self.emitted;
                            self.emitted += 1;
                            out_calls.push((idx, tc));
                        }
                    } else if !vis.is_empty() {
                        out_content.push_str(&vis);
                    }
                    continue;
                }
                break;
            }
        }
        (out_content, out_calls)
    }

    pub fn finish(
        &mut self,
        param_types: &HashMap<(String, String), String>,
    ) -> (String, Vec<(usize, ParsedToolCall)>) {
        if self.buf.is_empty() {
            return (String::new(), Vec::new());
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_tool {
            self.in_tool = false;
            let (vis, calls) = parse_tool_calls(&rem, param_types);
            if !calls.is_empty() {
                let mut out_calls = Vec::with_capacity(calls.len());
                for tc in calls {
                    let idx = self.emitted;
                    self.emitted += 1;
                    out_calls.push((idx, tc));
                }
                return (vis, out_calls);
            }
            return (rem, Vec::new());
        }
        (rem, Vec::new())
    }
}

/// Conservative degenerate repetition-loop detector for generated token IDs.
/// Triggers only if the tail contains >= max(8 * period, 96) tokens repeating
/// an exact cycle of length `period` in 1..=32.
pub fn detect_repetition_loop(ids: &[i64]) -> bool {
    let n = ids.len();
    if n < 96 {
        return false;
    }
    for period in 1..=32usize {
        let min_span = (period * 8).max(96);
        if n < min_span {
            continue;
        }
        let start = n - min_span;
        let mut matched = true;
        for i in (start + period)..n {
            if ids[i] != ids[i - period] {
                matched = false;
                break;
            }
        }
        if matched {
            return true;
        }
    }
    false
}

pub fn chat_finish_json(
    model: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize, finish: &str,
    prefill_s: f64, tok_s: f64, tokens_per_round: f64, accepted: u32, drafted: u32, rounds: u32,
    prefix_cached_tokens: u32,
) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    format!(
        "{{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{},\"timing\":{{\"prefill_seconds\":{prefill_s:.6},\"tokens_per_second\":{tok_s:.6},\"prefix_cached_tokens\":{prefix_cached_tokens}}},\"tensorfold\":{{\"prefill_seconds\":{prefill_s:.6},\"tokens_per_second\":{tok_s:.6},\"prefix_cached_tokens\":{prefix_cached_tokens}}},\"speculative\":{{\"tokens_per_round\":{tokens_per_round:.6},\"accepted\":{accepted},\"drafted\":{drafted},\"rounds\":{rounds}}}}}",
        json_escape(model), usage(prompt_tokens, completion_tokens, reasoning_tokens, prefix_cached_tokens)
    )
}

pub fn completion_delta_json(model: &str, text: &str) -> String {
    format!(
        "{{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
        json_escape(model), json_escape(text)
    )
}

pub fn completion_finish_json(model: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, finish: &str, cached_tokens: u32) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    format!(
        "{{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{}}}",
        json_escape(model), usage(prompt_tokens, completion_tokens, 0, cached_tokens)
    )
}

pub fn completion_sse(model: &str, text: &str, ids: &[i64], prompt_tokens: usize, completion_tokens: usize, finish: &str, cached_tokens: u32) -> String {
    let id_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    format!(
        "data: {{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":\"{finish}\",\"token_ids\":[{id_json}]}}],\"usage\":{}}}\n\ndata: [DONE]\n\n",
        json_escape(model), json_escape(text), usage(prompt_tokens, completion_tokens, 0, cached_tokens)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_xml_tool_call_types_and_whitespace() {
        let mut types = HashMap::new();
        types.insert(("read_file".into(), "path".into()), "string".into());
        types.insert(("read_file".into(), "offset".into()), "integer".into());
        types.insert(("read_file".into(), "limit".into()), "integer".into());
        let raw = "Checking now.\n<tool_call>\n<function=read_file>\n<parameter=path>\n  indented/file.go\n</parameter>\n<parameter=offset>\n0\n</parameter>\n<parameter=limit>\n25\n</parameter>\n</function>\n</tool_call>";
        let (vis, calls) = parse_tool_calls(raw, &types);
        assert_eq!(vis, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        let parsed = crate::parse_json(&calls[0].arguments_json);
        assert_eq!(parsed.get("path").and_then(|v| v.str()), Some("  indented/file.go"));
        assert_eq!(parsed.get("offset").and_then(|v| v.num()), Some(0.0));
        assert_eq!(parsed.get("limit").and_then(|v| v.num()), Some(25.0));
    }

    #[test]
    fn parse_zero_arg_and_multi_and_fallback() {
        let types = HashMap::new();
        let raw = "<tool_call>\n<function=run_tests>\n</function>\n</tool_call><tool_call>{\"name\":\"ping\",\"arguments\":{\"x\":1}}</tool_call>";
        let (vis, calls) = parse_tool_calls(raw, &types);
        assert_eq!(vis, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "run_tests");
        assert_eq!(calls[0].arguments_json, "{}");
        assert_eq!(calls[1].name, "ping");
        assert_eq!(calls[1].arguments_json, "{\"x\":1}");
    }

    #[test]
    fn usage_clamps_cached_tokens_and_chat_body_tool_calls() {
        let u = crate::parse_json(&usage(100, 12, 3, 250));
        assert_eq!(
            u.get("prompt_tokens_details").and_then(|d| d.get("cached_tokens")).and_then(|v| v.num()),
            Some(100.0)
        );
        let types = HashMap::new();
        let body = chat_body(
            "Qwen4-35B-A3B",
            "<tool_call>\n<function=run_tests>\n</function>\n</tool_call>",
            "think",
            &[1, 2],
            10,
            2,
            1,
            "stop",
            5,
            &types,
        );
        let j = crate::parse_json(&body);
        let c0 = &j.get("choices").unwrap().arr().unwrap()[0];
        assert_eq!(c0.get("finish_reason").and_then(|v| v.str()), Some("tool_calls"));
        assert_eq!(c0.get("message").and_then(|m| m.get("tool_calls")).and_then(|a| a.arr()).map(|a| a.len()), Some(1));
    }

    #[test]
    fn think_splitter_preserves_tool_call_special_tokens() {
        let mut sp = ThinkSplitter::new();
        sp.push_token(THINK_CLOSE, "</think>");
        sp.push_token(TOOL_CALL_OPEN, "<tool_call>");
        sp.push_token(1, "\n<function=multiply_numbers>\n<parameter=a>\n17\n</parameter>\n</function>\n");
        sp.push_token(TOOL_CALL_CLOSE, "</tool_call>");
        sp.finish();
        let mut types = HashMap::new();
        types.insert(("multiply_numbers".into(), "a".into()), "integer".into());
        let (_vis, calls) = parse_tool_calls(sp.content(), &types);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "multiply_numbers");
        assert_eq!(calls[0].arguments_json, "{\"a\":17}");
    }

    #[test]
    fn think_splitter_unclosed_think_stays_in_reasoning() {
        let mut sp = ThinkSplitter::new();
        sp.push_token(1, "Let me think step by step...");
        sp.push_token(2, " still working");
        let end = sp.finish();
        assert_eq!(sp.content(), "");
        assert_eq!(sp.reasoning(), "Let me think step by step... still working");
        assert_eq!(sp.reasoning_tokens(), 2);
        assert_eq!(end.content, "");
        assert_eq!(end.reasoning, "Let me think step by step... still working");

        let mut sp2 = ThinkSplitter::new_content();
        sp2.push_token(1, "Direct answer");
        sp2.finish();
        assert_eq!(sp2.content(), "Direct answer");
        assert_eq!(sp2.reasoning(), "");
    }

    #[test]
    fn stream_tool_parser_splits_content_and_tool_calls() {
        let mut types = HashMap::new();
        types.insert(("read_file".into(), "limit".into()), "integer".into());
        let mut tp = StreamToolParser::new();
        let chunks = [
            "Hello ",
            "<to",
            "ol_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>{\"name\":\"ping\",\"arguments\":{\"ok\":true}}</tool_call>",
        ];
        let mut vis = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let (v, cs) = tp.push(c, &types);
            vis.push_str(&v);
            calls.extend(cs);
        }
        let (v, cs) = tp.finish(&types);
        vis.push_str(&v);
        calls.extend(cs);
        assert_eq!(vis, "Hello ");
        assert_eq!(tp.emitted_count(), 2);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1.name, "read_file");
        assert_eq!(calls[1].0, 1);
        assert_eq!(calls[1].1.name, "ping");
        let sse = chat_tool_call_delta_json("qwen4", calls[0].0, &calls[0].1);
        let j = crate::parse_json(&sse);
        let tc0 = &j.get("choices").unwrap().arr().unwrap()[0]
            .get("delta").unwrap().get("tool_calls").unwrap().arr().unwrap()[0];
        assert_eq!(tc0.get("id").and_then(|v| v.str()), Some("call_0"));
    }

    #[test]
    fn repetition_loop_detector_catches_cycles_without_false_positives() {
        let normal: Vec<i64> = (0..300).collect();
        assert!(!detect_repetition_loop(&normal));
        let single = vec![42i64; 96];
        assert!(detect_repetition_loop(&single));
        let mut cycle = vec![1, 2, 3];
        for _ in 0..8 {
            cycle.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
        }
        assert!(detect_repetition_loop(&cycle));
    }
}
