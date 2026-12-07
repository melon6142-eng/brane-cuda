// qwen4-hip: Pure Rust std-only standalone inference + OpenAI HTTP server for AMD ROCm (gfx1151 / gfx1201).
// Embeds the compiled .hsaco GPU binary directly via include_bytes! (zero C++ host runtime, zero external crates).

#[path = "../hip/mod.rs"]
pub mod hip;
#[path = "../tokenizer.rs"]
pub mod tokenizer;

use hip::engine::Qwen4HipEngine;
use hip::weights::Q4hPack;
use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

const HSACO: &[u8] = include_bytes!("../../hip/qwen4_core_gfx1151.hsaco");
const EOS_IM_END: u32 = 248046;
const EOS_EOT: u32 = 248044;

fn run_prompt(engine: &mut Qwen4HipEngine, tok: &Tokenizer, prompt: &str, max_tokens: usize) -> (String, usize, f64) {
    engine.slot.reset();
    let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&formatted).unwrap_or_else(|_| vec![248045]);
    let mut next_tok = ids[0];
    for &id in &ids {
        next_tok = unsafe { engine.step_token(id) };
    }
    let t0 = Instant::now();
    let mut out_ids = Vec::with_capacity(max_tokens);
    let mut cur = next_tok;
    for _ in 0..max_tokens {
        if cur == EOS_IM_END || cur == EOS_EOT { break; }
        out_ids.push(cur);
        cur = unsafe { engine.step_token(cur) };
    }
    let dt = t0.elapsed().as_secs_f64();
    (tok.decode(&out_ids), out_ids.len(), dt)
}

fn json_escape(s: &str) -> String {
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

fn extract_last_content(body: &str) -> String {
    if let Some(pos) = body.rfind("\"content\"") {
        let rest = &body[pos + 9..];
        if let Some(q1) = rest.find('"') {
            let s = &rest[q1 + 1..];
            let mut out = String::new();
            let mut esc = false;
            for ch in s.chars() {
                if esc {
                    match ch { 'n' => out.push('\n'), 't' => out.push('\t'), _ => out.push(ch) }
                    esc = false;
                } else if ch == '\\' { esc = true; }
                else if ch == '"' { break; }
                else { out.push(ch); }
            }
            return out;
        }
    }
    "Hello".to_string()
}

fn serve_http(engine: &mut Qwen4HipEngine, tok: &Tokenizer, port: u16) {
    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind failed");
    println!("[qwen4-hip] OpenAI-compatible HTTP server listening on 0.0.0.0:{port}");
    for stream in listener.incoming().flatten() {
        let mut s = stream;
        let mut buf = [0u8; 65536];
        let n = match s.read(&mut buf) { Ok(n) if n > 0 => n, _ => continue };
        let req = String::from_utf8_lossy(&buf[..n]);
        let first_line = req.lines().next().unwrap_or("");
        let (status, resp_body) = if first_line.starts_with("GET /health") {
            ("200 OK", "{\"status\":\"ok\",\"engine\":\"qwen4-hip-gfx1151\"}".to_string())
        } else if first_line.starts_with("GET /v1/models") {
            ("200 OK", "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b-hip\",\"object\":\"model\"}]}".to_string())
        } else if first_line.starts_with("POST /v1/chat/completions") {
            let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
            let prompt = extract_last_content(body);
            let (text, ntok, dt) = run_prompt(engine, tok, &prompt, 256);
            let tps = if dt > 0.0 { ntok as f64 / dt } else { 0.0 };
            println!("[serve] generated {ntok} tok in {dt:.2}s ({tps:.1} tok/s)");
            let resp = format!(
                "{{\"id\":\"qwen4-hip\",\"object\":\"chat.completion\",\"model\":\"qwen4-35b-a3b-hip\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"completion_tokens\":{}}}}}",
                json_escape(&text), ntok
            );
            ("200 OK", resp)
        } else {
            ("404 Not Found", "{\"error\":\"not found\"}".to_string())
        };
        let http = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
            resp_body.len()
        );
        let _ = s.write_all(http.as_bytes());
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut q4h_path = String::new();
    let mut tok_path = "/models/Qwen4-35B-A3B-NVFP4/tiktoken.model".to_string();
    let mut max_tokens = 64usize;
    let mut max_seq = 4096usize;
    let mut prompt: Option<String> = None;
    let mut serve_port: Option<u16> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--q4h" => { i += 1; q4h_path = args[i].clone(); }
            "--tokenizer" => { i += 1; tok_path = args[i].clone(); }
            "--tokens" => { i += 1; max_tokens = args[i].parse().unwrap_or(64); }
            "--max-seq" => { i += 1; max_seq = args[i].parse().unwrap_or(4096); }
            "--prompt" => { i += 1; prompt = Some(args[i].clone()); }
            "--serve" => { i += 1; serve_port = Some(args[i].parse().unwrap_or(8732)); }
            _ => {}
        }
        i += 1;
    }
    if q4h_path.is_empty() {
        eprintln!("Usage: qwen4-hip --q4h <model.q4h> [--prompt \"...\"] [--tokens 64] [--serve 8732]");
        std::process::exit(1);
    }

    let t_load = Instant::now();
    let pack = Q4hPack::load(Path::new(&q4h_path)).expect("failed to load .q4h");
    println!(
        "[qwen4-hip] Loaded {} tensors ({:.2} GiB) in {:.2}s",
        pack.index.len(),
        pack.data.as_slice().len() as f64 / (1u64 << 30) as f64,
        t_load.elapsed().as_secs_f64()
    );
    let mut engine = Qwen4HipEngine::from_q4h(HSACO, &pack, max_seq).expect("engine init failed");
    let tok = Tokenizer::load(&tok_path).expect("tokenizer load failed");

    if let Some(port) = serve_port {
        serve_http(&mut engine, &tok, port);
        return;
    }

    let p = prompt.unwrap_or_else(|| "What is 2 + 2? Answer in one short sentence.".to_string());
    let (text, ntok, dt) = run_prompt(&mut engine, &tok, &p, max_tokens);
    println!("[qwen4-hip] Prompt: {p}");
    println!("[qwen4-hip] Output ({ntok} tok in {dt:.2}s = {:.1} tok/s):\n---\n{text}\n---",
             if dt > 0.0 { ntok as f64 / dt } else { 0.0 });
}
