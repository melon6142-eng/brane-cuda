// Pure Rust std-only OpenAI Chat Completions + MCP Tools / Tool-Calls + SSE Streaming handler.
// Zero external crates!

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        if let JVal::Obj(pairs) = self {
            for (k, v) in pairs {
                if k == key { return Some(v); }
            }
        }
        None
    }
    pub fn as_str(&self) -> Option<&str> {
        if let JVal::Str(s) = self { Some(s.as_str()) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let JVal::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let JVal::Num(n) = self { Some(*n) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[JVal]> {
        if let JVal::Arr(a) = self { Some(a.as_slice()) } else { None }
    }
    pub fn to_json(&self) -> String {
        match self {
            JVal::Null => "null".to_string(),
            JVal::Bool(b) => if *b { "true".into() } else { "false".into() },
            JVal::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", *n as i64) } else { format!("{n}") }
            }
            JVal::Str(s) => format!("\"{}\"", json_esc(s)),
            JVal::Arr(a) => {
                let parts: Vec<String> = a.iter().map(|v| v.to_json()).collect();
                format!("[{}]", parts.join(","))
            }
            JVal::Obj(pairs) => {
                let parts: Vec<String> = pairs.iter().map(|(k, v)| format!("\"{}\":{}", json_esc(k), v.to_json())).collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

pub fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

struct Parser<'a> { b: &'a [u8], i: usize }

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') { self.i += 1; }
    }
    fn parse(&mut self) -> Option<JVal> {
        self.skip_ws();
        if self.i >= self.b.len() { return None; }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => { self.i += 4; Some(JVal::Bool(true)) }
            b'f' => { self.i += 5; Some(JVal::Bool(false)) }
            b'n' => { self.i += 4; Some(JVal::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }
    fn parse_str(&mut self) -> Option<String> {
        if self.b.get(self.i) != Some(&b'"') { return None; }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return Some(out); }
            if c == b'\\' && self.i < self.b.len() {
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' if self.i + 4 <= self.b.len() => {
                        if let Ok(hex) = std::str::from_utf8(&self.b[self.i..self.i+4]) {
                            if let Ok(code) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(code) { out.push(ch); }
                            }
                        }
                        self.i += 4;
                    }
                    other => out.push(other as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.i - 1;
                let len = if c & 0xE0 == 0xC0 { 2 } else if c & 0xF0 == 0xE0 { 3 } else { 4 };
                let end = (start + len).min(self.b.len());
                if let Ok(s) = std::str::from_utf8(&self.b[start..end]) { out.push_str(s); }
                self.i = end;
            }
        }
        None
    }
    fn parse_num(&mut self) -> Option<JVal> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') { self.i += 1; }
        std::str::from_utf8(&self.b[start..self.i]).ok()?.parse::<f64>().ok().map(JVal::Num)
    }
    fn parse_arr(&mut self) -> Option<JVal> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') { self.i += 1; return Some(JVal::Arr(out)); }
            out.push(self.parse()?);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') { self.i += 1; }
            else if self.b.get(self.i) == Some(&b']') { self.i += 1; return Some(JVal::Arr(out)); }
            else { return None; }
        }
    }
    fn parse_obj(&mut self) -> Option<JVal> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') { self.i += 1; return Some(JVal::Obj(out)); }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') { return None; }
            self.i += 1;
            let v = self.parse()?;
            out.push((k, v));
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') { self.i += 1; }
            else if self.b.get(self.i) == Some(&b'}') { self.i += 1; return Some(JVal::Obj(out)); }
            else { return None; }
        }
    }
}

pub fn parse_json(s: &str) -> Option<JVal> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    p.parse()
}

pub struct ChatRequest {
    pub formatted_prompt: String,
    pub max_tokens: usize,
    pub stream: bool,
    pub model: String,
    pub has_tools: bool,
}

fn content_to_string(v: Option<&JVal>) -> String {
    match v {
        Some(JVal::Str(s)) => s.clone(),
        Some(JVal::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    if !out.is_empty() { out.push('\n'); }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub fn parse_chat_request(body: &str) -> ChatRequest {
    let root = match parse_json(body) {
        Some(v) => v,
        None => return ChatRequest {
            formatted_prompt: "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".into(),
            max_tokens: 512,
            stream: false,
            model: "qwen4-35b-a3b".into(),
            has_tools: false,
        },
    };
    let model = root.get("model").and_then(|v| v.as_str()).unwrap_or("qwen4-35b-a3b").to_string();
    let stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_tokens = root.get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(|v| v.as_f64())
        .map(|n| (n as usize).clamp(1, 4096))
        .unwrap_or(1024);

    let tools_arr = root.get("tools").and_then(|v| v.as_arr());
    let has_tools = tools_arr.map(|a| !a.is_empty()).unwrap_or(false);

    let mut sys_text = String::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    if let Some(msgs) = root.get("messages").and_then(|v| v.as_arr()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let mut txt = content_to_string(m.get("content"));
            if role == "assistant" {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                    for tc in tcs {
                        if let Some(f) = tc.get("function") {
                            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let args = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                            if !txt.is_empty() { txt.push('\n'); }
                            txt.push_str(&format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>", json_esc(name), args));
                        }
                    }
                }
            }
            if role == "system" || role == "developer" {
                if !sys_text.is_empty() { sys_text.push('\n'); }
                sys_text.push_str(&txt);
            } else if role == "tool" {
                turns.push(("user".into(), format!("<tool_response>\n{txt}\n</tool_response>")));
            } else {
                turns.push((role.into(), txt));
            }
        }
    }

    let mut prompt = String::new();
    if !sys_text.is_empty() || has_tools {
        prompt.push_str("<|im_start|>system\n");
        if !sys_text.is_empty() {
            prompt.push_str(&sys_text);
        } else {
            prompt.push_str("You are a helpful assistant.");
        }
        if let Some(tools) = tools_arr {
            if !tools.is_empty() {
                prompt.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                for t in tools {
                    prompt.push('\n');
                    prompt.push_str(&t.to_json());
                }
                prompt.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
            }
        }
        prompt.push_str("<|im_end|>\n");
    }
    for (role, txt) in turns {
        prompt.push_str(&format!("<|im_start|>{role}\n{txt}<|im_end|>\n"));
    }
    prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");

    ChatRequest { formatted_prompt: prompt, max_tokens, stream, model, has_tools }
}

pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Extract `<tool_call>{...}</tool_call>` blocks from assistant text.
pub fn extract_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(s) = rest.find("<tool_call>") {
        clean.push_str(&rest[..s]);
        let after = &rest[s + 11..];
        if let Some(e) = after.find("</tool_call>") {
            let inner = after[..e].trim();
            if let Some(jv) = parse_json(inner) {
                let name = jv.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args = match jv.get("arguments") {
                    Some(JVal::Str(s)) => s.clone(),
                    Some(other) => other.to_json(),
                    None => "{}".to_string(),
                };
                if !name.is_empty() {
                    idx += 1;
                    calls.push(ParsedToolCall { id: format!("call_brane_{idx}"), name, arguments: args });
                }
            }
            rest = &after[e + 12..];
        } else {
            clean.push_str(&rest[s..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}
