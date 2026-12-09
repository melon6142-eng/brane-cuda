// qwen4-hip: Pure Rust std-only standalone inference + OpenAI HTTP server for AMD ROCm (gfx1151 / gfx1201).
// Features:
//   - hipBLASLt BF16 WMMA Prefill (26-38.6 TFLOPS)
//   - DFlash2 5-layer GPU Speculative Decoding (M=4 verify) ON BY DEFAULT!
//   - Zero-cost N-gram Draft Accelerator + Lossless Greedy Verification
//   - Embedded .hsaco GPU binary via include_bytes! (zero C++ host runtime, zero external crates)

#[path = "../hip/mod.rs"]
pub mod hip;
#[path = "../tokenizer.rs"]
pub mod tokenizer;
#[path = "../ngram_draft.rs"]
pub mod ngram_draft;

use hip::dflash::DFlash2Hip;
use hip::mtp::MtpHip;
use hip::ple::PleLayer1;
use hip::engine::Qwen4HipEngine;
use hip::fast_ops::{commit_m4, commit_m5, commit_m8, prefill_tokens_fast, prefill_tokens_fast_all, prefill_tokens_fast_df, step_tokens_m4, step_tokens_m5, step_tokens_m8, FastWorkspace};
use std::sync::atomic::{AtomicBool, Ordering};
static USE_M5: AtomicBool = AtomicBool::new(false);
static USE_M8: AtomicBool = AtomicBool::new(false);
use hip::weights::Q4hPack;
use ngram_draft::NgramDrafter;
use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

const HSACO: &[u8] = include_bytes!("../../hip/qwen4_core_gfx1151.hsaco");
const EOS_IM_END: u32 = 248046;
const EOS_EOT: u32 = 248044;

struct RunStats {
    text: String,
    prefill_toks: usize,
    prefill_s: f64,
    gen_toks: usize,
    gen_s: f64,
    spec_rounds: usize,
    spec_accepted: usize,
    dflash_ms: f64,
}

fn run_prompt(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    dflash: &mut Option<DFlash2Hip>,
    mtp: &mut Option<MtpHip>,
    tok: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
    use_spec: bool,
) -> RunStats {
    engine.slot.reset();
    if let Some(ple) = engine.ple.as_mut() { ple.reset(); }
    if let Some(df) = dflash.as_mut() { df.reset(); }
    if let Some(m) = mtp.as_mut() { m.reset(); }

    let formatted = if prompt.starts_with("<|im_start|>") {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    };
    let ids = tok.encode(&formatted).unwrap_or_else(|_| vec![248045]);

    let t_pf = Instant::now();
    let mut cur = unsafe { prefill_tokens_fast_all(engine, ws, &ids, if use_spec && mtp.is_none() { dflash.as_mut() } else { None }, if use_spec { mtp.as_mut() } else { None }) };
    let prefill_s = t_pf.elapsed().as_secs_f64();

    let mut ngram = NgramDrafter::new();
    let prompt_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
    ngram.ingest(&prompt_i64);
    let mut oob_hits = 0usize;
    if let Some(m) = mtp.as_mut() {
        let prompt_oob = ids.iter().filter(|&&t| t >= 81920 && t < 248000).count();
        m.use_shortlist = prompt_oob < 2;
    }

    let t0 = Instant::now();
    let mut out_ids = Vec::with_capacity(max_tokens);
    let mut spec_rounds = 0usize;
    let mut spec_accepted = 0usize;
    let mut dflash_ms = 0.0f64;
    let mut t_verify_ms = 0.0f64;
    let mut t_commit_ms = 0.0f64;
    let mut t_plerb_ms = 0.0f64;
    let mut t_inject_ms = 0.0f64;

    while out_ids.len() < max_tokens {
        if cur == EOS_IM_END || cur == EOS_EOT { break; }
        out_ids.push(cur);
        ngram.append(&[cur as i64]);
        if out_ids.len() >= max_tokens { break; }

        if use_spec && USE_M5.load(Ordering::Relaxed) && mtp.is_some() && engine.slot.pos + 5 <= engine.slot.max_seq {
            let m = mtp.as_mut().unwrap();
            let td = Instant::now();
            let d4 = unsafe { m.draft_4(engine, &ws.fk, cur, engine.slot.pos) };
            dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
            let start_pos = engine.slot.pos;
            let cand = [cur, d4[0], d4[1], d4[2], d4[3]];
            let tv = Instant::now();
            let verify = unsafe { step_tokens_m5(engine, ws, &cand) };
            t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                eprintln!("[M5_DBG rd={}] pos={} cur={} ({:?}) d4={:?} verify={:?}",
                    spec_rounds, start_pos, cur, tok.decode(&[cur]), d4, verify);
            }

            let mut n_acc = 1usize;
            let mut next_tok = verify[0];
            for k in 0..4 {
                if verify[k] == cand[k + 1] {
                    n_acc += 1;
                    next_tok = verify[k + 1];
                } else {
                    break;
                }
            }
            let tc = Instant::now();
            unsafe { commit_m5(engine, ws, n_acc); }
            t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
            let tp = Instant::now();
            if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
            t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
            let ti = Instant::now();
            unsafe {
                if n_acc == 5 {
                    let m3 = (ws.h_stream.as_ptr() as *const f32).add(3 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                    m.kv_step(engine, m3, cand[4], start_pos + 3);
                }
                let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                m.set_multi_from_dev(engine, m_last);
            }
            t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

            spec_rounds += 1;
            spec_accepted += n_acc;
            for k in 1..n_acc {
                let t = cand[k];
                if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                    cur = EOS_IM_END;
                    break;
                }
                out_ids.push(t);
                ngram.append(&[t as i64]);
            }
            if cur != EOS_IM_END { cur = next_tok; }
            continue;
        }

        if use_spec && USE_M8.load(Ordering::Relaxed) && mtp.is_some() && engine.slot.pos + 8 <= engine.slot.max_seq {
            let m = mtp.as_mut().unwrap();
            let td = Instant::now();
            let d7 = unsafe { m.draft_7(engine, &ws.fk, cur, engine.slot.pos) };
            dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
            let start_pos = engine.slot.pos;
            let cand = [cur, d7[0], d7[1], d7[2], d7[3], d7[4], d7[5], d7[6]];
            let tv = Instant::now();
            let verify = unsafe { step_tokens_m8(engine, ws, &cand) };
            t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                eprintln!("[M8_DBG rd={}] pos={} cur={} ({:?}) d7={:?} verify={:?}",
                    spec_rounds, start_pos, cur, tok.decode(&[cur]), d7, verify);
            }

            let mut n_acc = 1usize;
            let mut next_tok = verify[0];
            for k in 0..7 {
                if verify[k] == cand[k + 1] {
                    n_acc += 1;
                    next_tok = verify[k + 1];
                } else {
                    break;
                }
            }
            let tc = Instant::now();
            unsafe { commit_m8(engine, ws, n_acc); }
            t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
            let tp = Instant::now();
            if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
            t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
            let ti = Instant::now();
            unsafe {
                if n_acc == 8 {
                    let m6 = (ws.h_stream.as_ptr() as *const f32).add(6 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                    m.kv_step(engine, m6, cand[7], start_pos + 6);
                }
                let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                m.set_multi_from_dev(engine, m_last);
            }
            t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

            spec_rounds += 1;
            spec_accepted += n_acc;
            for k in 1..n_acc {
                let t = cand[k];
                if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                    cur = EOS_IM_END;
                    break;
                }
                out_ids.push(t);
                ngram.append(&[t as i64]);
            }
            if cur != EOS_IM_END { cur = next_tok; }
            continue;
        }

        if use_spec && engine.slot.pos + 4 <= engine.slot.max_seq {
            let mut draft3: Option<[u32; 3]> = None;
            if let Some(m) = mtp.as_mut() {
                let td = Instant::now();
                let d3 = unsafe { m.draft_3(engine, &ws.fk, cur, engine.slot.pos) };
                dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
                draft3 = Some(d3);
            } else {
                if let Some(prop) = ngram.propose(3) {
                    if prop.tokens.len() >= 3 {
                        draft3 = Some([prop.tokens[0] as u32, prop.tokens[1] as u32, prop.tokens[2] as u32]);
                    }
                }
                if draft3.is_none() {
                    if let Some(df) = dflash.as_mut() {
                        let td = Instant::now();
                        let d3 = unsafe { df.draft_3(engine, &ws.fk, cur, engine.slot.pos) };
                        dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
                        draft3 = Some(d3);
                    }
                }
            }

            if let Some(d3) = draft3 {
                let start_pos = engine.slot.pos;
                let cand = [cur, d3[0], d3[1], d3[2]];
                let ctx_ptr = if mtp.is_some() { None } else { dflash.as_ref().map(|df| df.ctx_in.as_ptr() as *mut f32) };
                let tv = Instant::now();
                let verify = unsafe { step_tokens_m4(engine, ws, &cand, ctx_ptr) };
                t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                    eprintln!("[DF_DBG rd={}] pos={} cur={} ({:?}) d3={:?} ({:?}) verify={:?} ({:?})",
                        spec_rounds, start_pos, cur, tok.decode(&[cur]),
                        d3, tok.decode(&d3), verify, tok.decode(&verify));
                }

                let mut n_acc = 1usize;
                let mut next_tok = verify[0];
                for k in 0..3 {
                    if verify[k] == cand[k + 1] {
                        n_acc += 1;
                        next_tok = verify[k + 1];
                    } else {
                        break;
                    }
                }
                let tc = Instant::now();
                unsafe { commit_m4(engine, ws, n_acc); }
                t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
                let tp = Instant::now();
                if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
                t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
                let ti = Instant::now();
                if let Some(m) = mtp.as_mut() {
                    if next_tok >= 81920 && next_tok < 248000 {
                        oob_hits += 1;
                        if oob_hits >= 2 { m.use_shortlist = false; }
                    } else if n_acc >= 2 {
                        oob_hits = 0;
                    }
                    unsafe {
                        if n_acc == 4 {
                            let m2 = (ws.h_stream.as_ptr() as *const f32).add(2 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                            m.kv_step(engine, m2, cand[3], start_pos + 2);
                        }
                        let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                        m.set_multi_from_dev(engine, m_last);
                    }
                } else if let Some(df) = dflash.as_mut() {
                    unsafe { df.inject_ctx(engine, &ws.fk, n_acc, start_pos); }
                }
                t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

                spec_rounds += 1;
                spec_accepted += n_acc;
                for k in 1..n_acc {
                    let t = cand[k];
                    if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                        cur = EOS_IM_END;
                        break;
                    }
                    out_ids.push(t);
                    ngram.append(&[t as i64]);
                }
                if cur != EOS_IM_END { cur = next_tok; }
                continue;
            }
        }
        cur = unsafe { engine.step_token(cur) };
    }
    let gen_s = t0.elapsed().as_secs_f64();
    if spec_rounds > 0 { eprintln!("[PROF] rds={} draft={:.1}ms ({:.2}/rd) verify={:.1}ms ({:.2}/rd) commit={:.1}ms ({:.2}/rd) ple_rb={:.1}ms ({:.2}/rd) inject={:.1}ms ({:.2}/rd)", spec_rounds, dflash_ms, dflash_ms/spec_rounds as f64, t_verify_ms, t_verify_ms/spec_rounds as f64, t_commit_ms, t_commit_ms/spec_rounds as f64, t_plerb_ms, t_plerb_ms/spec_rounds as f64, t_inject_ms, t_inject_ms/spec_rounds as f64); }
    RunStats {
        text: tok.decode(&out_ids),
        prefill_toks: ids.len(),
        prefill_s,
        gen_toks: out_ids.len(),
        gen_s,
        spec_rounds,
        spec_accepted,
        dflash_ms,
    }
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

fn read_http_request(s: &mut std::net::TcpStream) -> Option<(String, String)> {
    let mut data = Vec::with_capacity(65536);
    let mut chunk = [0u8; 8192];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;
    loop {
        let n = match s.read(&mut chunk) { Ok(0) => break, Ok(n) => n, Err(_) => break };
        data.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr = String::from_utf8_lossy(&data[..pos]);
                for line in hdr.lines() {
                    if let Some(v) = line.strip_prefix("Content-Length:").or_else(|| line.strip_prefix("content-length:")) {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if data.len() >= he + content_len { break; }
        }
        if data.len() > 8 * 1024 * 1024 { break; }
    }
    let he = header_end?;
    let hdr = String::from_utf8_lossy(&data[..he]).to_string();
    let body_end = (he + content_len).min(data.len());
    let body = String::from_utf8_lossy(&data[he..body_end]).to_string();
    Some((hdr, body))
}

struct SlotGpuState {
    slot: hip::engine::SlotState,
    decode_graph: Option<hip::HipGraphExec>,
    m4_graph: Option<hip::HipGraphExec>,
    m4_graph_ctx: usize,
    commit_graphs: [Option<hip::HipGraphExec>; 7],
    mtp_k_cache: Option<hip::GpuBuf<u16>>,
    mtp_v_cache: Option<hip::GpuBuf<u16>>,
    mtp_d_multi: Option<hip::GpuBuf<f32>>,
    mtp_draft3_graph: Option<hip::HipGraphExec>,
    mtp_draft3_graph_full: Option<hip::HipGraphExec>,
    mtp_use_shortlist: bool,
    ple_conv_state: Option<hip::UnifiedBuf<f32>>,
    ple_prev2: [i64; 2],
}

impl SlotGpuState {
    fn alloc(max_seq: usize, has_mtp: bool, has_ple: bool) -> Self {
        let kv_elems = max_seq * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM;
        Self {
            slot: hip::engine::SlotState::alloc(max_seq),
            decode_graph: None,
            m4_graph: None,
            m4_graph_ctx: 0,
            commit_graphs: [None, None, None, None, None, None, None],
            mtp_k_cache: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            mtp_v_cache: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            mtp_d_multi: if has_mtp { Some(hip::GpuBuf::<f32>::alloc(hip::engine::HC_DIM)) } else { None },
            mtp_draft3_graph: None,
            mtp_draft3_graph_full: None,
            mtp_use_shortlist: true,
            ple_conv_state: if has_ple { Some(hip::UnifiedBuf::<f32>::alloc(8192 * 9)) } else { None },
            ple_prev2: [248044, 248044],
        }
    }
}

fn swap_mounted_slot(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    mtp: &mut Option<MtpHip>,
    mut incoming: SlotGpuState,
) -> SlotGpuState {
    std::mem::swap(&mut engine.slot, &mut incoming.slot);
    std::mem::swap(&mut engine.decode_graph, &mut incoming.decode_graph);
    std::mem::swap(&mut ws.m4_graph, &mut incoming.m4_graph);
    std::mem::swap(&mut ws.m4_graph_ctx, &mut incoming.m4_graph_ctx);
    std::mem::swap(&mut ws.commit_graphs, &mut incoming.commit_graphs);
    if let Some(m) = mtp.as_mut() {
        if let Some(kc) = incoming.mtp_k_cache.as_mut() { std::mem::swap(&mut m.k_cache, kc); }
        if let Some(vc) = incoming.mtp_v_cache.as_mut() { std::mem::swap(&mut m.v_cache, vc); }
        if let Some(dm) = incoming.mtp_d_multi.as_mut() { std::mem::swap(&mut m.d_multi, dm); }
        std::mem::swap(&mut m.draft3_graph, &mut incoming.mtp_draft3_graph);
        std::mem::swap(&mut m.draft3_graph_full, &mut incoming.mtp_draft3_graph_full);
        std::mem::swap(&mut m.use_shortlist, &mut incoming.mtp_use_shortlist);
    }
    if let Some(ple) = engine.ple.as_mut() {
        if let Some(cs) = incoming.ple_conv_state.as_mut() { std::mem::swap(&mut ple.conv_state, cs); }
        std::mem::swap(&mut ple.prev2, &mut incoming.ple_prev2);
    }
    incoming
}

enum StreamEv {
    Delta(String),
    Done { full_text: String, prefill_toks: usize, gen_toks: usize },
}

struct IncomingReq {
    creq: hip::openai::ChatRequest,
    tx: std::sync::mpsc::Sender<StreamEv>,
}

struct ActiveSlot {
    creq: hip::openai::ChatRequest,
    tx: std::sync::mpsc::Sender<StreamEv>,
    cur: u32,
    out_ids: Vec<u32>,
    emitted_bytes: usize,
    prefill_toks: usize,
    prefill_s: f64,
    t0: Instant,
    oob_hits: usize,
    spec_rounds: usize,
    spec_accepted: usize,
}

fn serve_http(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    dflash: &mut Option<DFlash2Hip>,
    mtp: &mut Option<MtpHip>,
    tok: &Tokenizer,
    port: u16,
    num_slots: usize,
    use_spec: bool,
) {
    use hip::openai::{extract_tool_calls, json_esc, parse_chat_request};
    use std::sync::mpsc;

    let n_slots = num_slots.max(1);
    let max_seq = engine.slot.max_seq;
    let t_alloc = Instant::now();
    let mut gpu_slots: Vec<Option<SlotGpuState>> = Vec::with_capacity(n_slots);
    gpu_slots.push(None); // slot 0 is already mounted in engine/ws/mtp
    for _ in 1..n_slots {
        gpu_slots.push(Some(SlotGpuState::alloc(max_seq, mtp.is_some(), engine.ple.is_some())));
    }
    let mut current_slot = 0usize;
    let mut active: Vec<Option<ActiveSlot>> = (0..n_slots).map(|_| None).collect();
    if n_slots > 1 {
        eprintln!("[qwen4-hip] Allocated {n_slots} concurrent slots x {max_seq} max_seq in {:.2}s", t_alloc.elapsed().as_secs_f64());
    }

    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind failed");
    println!(
        "[qwen4-hip] BRANE OpenAI+MCP Tools HTTP server listening on 0.0.0.0:{port} (slots={n_slots}, max_seq={max_seq}, mtp={}, dflash2={})",
        use_spec && mtp.is_some(),
        use_spec && dflash.is_some()
    );

    let (req_tx, req_rx) = mpsc::channel::<IncomingReq>();
    let health_json = format!(
        "{{\"status\":\"ok\",\"engine\":\"brane-qwen4-hip\",\"tools\":true,\"slots\":{n_slots},\"max_seq\":{max_seq}}}"
    );
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let tx_req = req_tx.clone();
            let h_json = health_json.clone();
            std::thread::spawn(move || {
                let mut s = stream;
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let (hdr, body) = match read_http_request(&mut s) { Some(x) => x, None => return };
                let first_line = hdr.lines().next().unwrap_or("");
                if first_line.starts_with("OPTIONS ") {
                    let _ = s.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
                    return;
                }
                if first_line.starts_with("GET /health") {
                    let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{h_json}", h_json.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                if first_line.starts_with("GET /v1/models") {
                    let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"owned_by\":\"brane\"}]}";
                    let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                if !first_line.starts_with("POST /v1/chat/completions") {
                    let resp = "{\"error\":\"not found\"}";
                    let http = format!("HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                let creq = parse_chat_request(&body);
                let is_stream = creq.stream;
                let has_tools = creq.has_tools;
                let model = creq.model.clone();
                let (ev_tx, ev_rx) = mpsc::channel::<StreamEv>();
                if tx_req.send(IncomingReq { creq, tx: ev_tx }).is_err() { return; }

                let live_sse = is_stream && !has_tools;
                if live_sse {
                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                    let _ = s.flush();
                }
                let mut sent_role = false;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEv::Delta(delta) => {
                            if live_sse && !delta.is_empty() {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let ev_s = format!(
                                    "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                    json_esc(&model), json_esc(&delta)
                                );
                                if s.write_all(ev_s.as_bytes()).is_err() { return; }
                                let _ = s.flush();
                            }
                        }
                        StreamEv::Done { full_text, prefill_toks, gen_toks } => {
                            let (clean_text, tcalls) = if has_tools { extract_tool_calls(&full_text) } else { (full_text, Vec::new()) };
                            let finish_reason = if !tcalls.is_empty() { "tool_calls" } else { "stop" };
                            let tc_json = if tcalls.is_empty() {
                                String::new()
                            } else {
                                let items: Vec<String> = tcalls.iter().enumerate().map(|(idx, tc)| {
                                    format!(
                                        "{{\"index\":{idx},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                                        json_esc(&tc.id), json_esc(&tc.name), json_esc(&tc.arguments)
                                    )
                                }).collect();
                                format!("[{}]", items.join(","))
                            };
                            if is_stream {
                                if !live_sse {
                                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                                    if !clean_text.is_empty() {
                                        let ev_s = format!(
                                            "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            json_esc(&model), json_esc(&clean_text)
                                        );
                                        let _ = s.write_all(ev_s.as_bytes());
                                    }
                                    if !tcalls.is_empty() {
                                        let ev_s = format!(
                                            "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":{tc_json}}},\"finish_reason\":null}}]}}\n\n",
                                            json_esc(&model)
                                        );
                                        let _ = s.write_all(ev_s.as_bytes());
                                    }
                                }
                                let ev_done = format!(
                                    "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prefill_toks},\"completion_tokens\":{gen_toks},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                                    json_esc(&model), prefill_toks + gen_toks
                                );
                                let _ = s.write_all(ev_done.as_bytes());
                                let _ = s.flush();
                            } else {
                                let msg_json = if tcalls.is_empty() {
                                    format!("{{\"role\":\"assistant\",\"content\":\"{}\"}}", json_esc(&clean_text))
                                } else {
                                    let c_field = if clean_text.is_empty() { "null".to_string() } else { format!("\"{}\"", json_esc(&clean_text)) };
                                    format!("{{\"role\":\"assistant\",\"content\":{c_field},\"tool_calls\":{tc_json}}}")
                                };
                                let resp = format!(
                                    "{{\"id\":\"brane-1\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{msg_json},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prefill_toks},\"completion_tokens\":{gen_toks},\"total_tokens\":{}}}}}",
                                    json_esc(&model), prefill_toks + gen_toks
                                );
                                let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                                let _ = s.write_all(http.as_bytes());
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    let mount = |target: usize, current: &mut usize, gpu_slots: &mut [Option<SlotGpuState>], engine: &mut Qwen4HipEngine, ws: &mut FastWorkspace, mtp: &mut Option<MtpHip>| {
        if target != *current {
            let incoming = gpu_slots[target].take().unwrap();
            let outgoing = swap_mounted_slot(engine, ws, mtp, incoming);
            gpu_slots[*current] = Some(outgoing);
            *current = target;
        }
    };

    // Main GPU concurrent round-robin scheduler across all `n_slots`
    loop {
        // 1. Admit waiting requests into any idle slots
        loop {
            let Some(idle_idx) = active.iter().position(|a| a.is_none()) else { break };
            let any_active = active.iter().any(|a| a.is_some());
            let incoming = if any_active {
                match req_rx.try_recv() { Ok(r) => r, Err(_) => break }
            } else {
                match req_rx.recv() { Ok(r) => r, Err(_) => return }
            };
            mount(idle_idx, &mut current_slot, &mut gpu_slots, engine, ws, mtp);
            engine.slot.reset();
            if let Some(ple) = engine.ple.as_mut() { ple.reset(); }
            if let Some(m) = mtp.as_mut() { m.reset(); }

            let prompt = &incoming.creq.formatted_prompt;
            let formatted = if prompt.starts_with("<|im_start|>") {
                prompt.to_string()
            } else {
                format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            };
            let ids = tok.encode(&formatted).unwrap_or_else(|_| vec![248045]);
            let t_pf = Instant::now();
            let cur = unsafe { prefill_tokens_fast_all(engine, ws, &ids, None, if use_spec { mtp.as_mut() } else { None }) };
            let prefill_s = t_pf.elapsed().as_secs_f64();
            if let Some(m) = mtp.as_mut() {
                let prompt_oob = ids.iter().filter(|&&t| t >= 81920 && t < 248000).count();
                m.use_shortlist = prompt_oob < 2;
            }
            let mut slot_req = ActiveSlot {
                creq: incoming.creq,
                tx: incoming.tx,
                cur,
                out_ids: Vec::with_capacity(256),
                emitted_bytes: 0,
                prefill_toks: ids.len(),
                prefill_s,
                t0: Instant::now(),
                oob_hits: 0,
                spec_rounds: 0,
                spec_accepted: 0,
            };
            if slot_req.cur == EOS_IM_END || slot_req.cur == EOS_EOT || slot_req.creq.max_tokens == 0 {
                let _ = slot_req.tx.send(StreamEv::Done { full_text: String::new(), prefill_toks: slot_req.prefill_toks, gen_toks: 0 });
            } else {
                slot_req.out_ids.push(slot_req.cur);
                let full = tok.decode(&slot_req.out_ids);
                if !full.is_empty() && !full.contains('\u{FFFD}') {
                    slot_req.emitted_bytes = full.len();
                    let _ = slot_req.tx.send(StreamEv::Delta(full));
                }
                if slot_req.out_ids.len() >= slot_req.creq.max_tokens {
                    let full_text = tok.decode(&slot_req.out_ids);
                    let _ = slot_req.tx.send(StreamEv::Done { full_text, prefill_toks: slot_req.prefill_toks, gen_toks: slot_req.out_ids.len() });
                } else {
                    active[idle_idx] = Some(slot_req);
                }
            }
        }

        // 2. Advance every active slot by 1 MTP speculative round (~22 ms, 1-4 tokens)
        for sidx in 0..n_slots {
            let mut req = match active[sidx].take() { Some(r) => r, None => continue };
            mount(sidx, &mut current_slot, &mut gpu_slots, engine, ws, mtp);

            let mut finished = false;
            if use_spec && mtp.is_some() && engine.slot.pos + 4 <= engine.slot.max_seq {
                let start_pos = engine.slot.pos;
                let d3 = {
                    let m = mtp.as_mut().unwrap();
                    unsafe { m.draft_3(engine, &ws.fk, req.cur, start_pos) }
                };
                let cand = [req.cur, d3[0], d3[1], d3[2]];
                let verify = unsafe { step_tokens_m4(engine, ws, &cand, None) };
                let mut n_acc = 1usize;
                let mut next_tok = verify[0];
                for k in 0..3 {
                    if verify[k] == cand[k + 1] {
                        n_acc += 1;
                        next_tok = verify[k + 1];
                    } else {
                        break;
                    }
                }
                unsafe { commit_m4(engine, ws, n_acc); }
                if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
                if let Some(m) = mtp.as_mut() {
                    if next_tok >= 81920 && next_tok < 248000 {
                        req.oob_hits += 1;
                        if req.oob_hits >= 2 { m.use_shortlist = false; }
                    } else if n_acc >= 2 {
                        req.oob_hits = 0;
                    }
                    unsafe {
                        if n_acc == 4 {
                            let m2 = (ws.h_stream.as_ptr() as *const f32).add(2 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                            m.kv_step(engine, m2, cand[3], start_pos + 2);
                        }
                        let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                        m.set_multi_from_dev(engine, m_last);
                    }
                }
                req.spec_rounds += 1;
                req.spec_accepted += n_acc;
                for k in 1..n_acc {
                    let t = cand[k];
                    if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                        finished = true;
                        break;
                    }
                    req.out_ids.push(t);
                }
                if !finished {
                    if next_tok == EOS_IM_END || next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                        finished = true;
                    } else {
                        req.cur = next_tok;
                        req.out_ids.push(next_tok);
                        if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                    }
                }
            } else if engine.slot.pos + 1 <= engine.slot.max_seq {
                let next_tok = unsafe { engine.step_token(req.cur) };
                if next_tok == EOS_IM_END || next_tok == EOS_EOT {
                    finished = true;
                } else {
                    req.cur = next_tok;
                    req.out_ids.push(next_tok);
                    if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                }
            } else {
                finished = true;
            }

            let full = tok.decode(&req.out_ids);
            if full.len() > req.emitted_bytes && !full[req.emitted_bytes..].contains('\u{FFFD}') {
                let delta = full[req.emitted_bytes..].to_string();
                req.emitted_bytes = full.len();
                if req.tx.send(StreamEv::Delta(delta)).is_err() {
                    finished = true; // client disconnected
                }
            }

            if finished {
                let gen_s = req.t0.elapsed().as_secs_f64();
                let tps = if gen_s > 0.0 { req.out_ids.len() as f64 / gen_s } else { 0.0 };
                let avg_acc = if req.spec_rounds > 0 { req.spec_accepted as f64 / req.spec_rounds as f64 } else { 1.0 };
                println!(
                    "[serve slot={sidx}] pf={} tok ({:.0} tok/s) | gen={} tok in {:.2}s ({:.1} tok/s, avg_acc={:.2}, tools={}, stream={})",
                    req.prefill_toks, req.prefill_toks as f64 / req.prefill_s.max(1e-6),
                    req.out_ids.len(), gen_s, tps, avg_acc, req.creq.has_tools, req.creq.stream
                );
                let _ = req.tx.send(StreamEv::Done { full_text: full, prefill_toks: req.prefill_toks, gen_toks: req.out_ids.len() });
            } else {
                active[sidx] = Some(req);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut q4h_path = String::new();
    let mut dflash_path = "/models/qwen4-dflash2-gfx1151.q4h".to_string();
    let mut mtp_path = String::new();
    let mut tok_path = "/models/Qwen4-35B-A3B-NVFP4/tiktoken.model".to_string();
    let mut ple_dir_arg = env::var("QWEN4_PLE_DIR").unwrap_or_default();
    let mut max_tokens = 64usize;
    let mut max_seq = 4096usize;
    let mut num_slots = 4usize;
    let mut prompt: Option<String> = None;
    let mut serve_port: Option<u16> = None;
    let mut use_spec = true;
    let mut bench_prefill: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--q4h" => { i += 1; q4h_path = args[i].clone(); }
            "--dflash" => { i += 1; dflash_path = args[i].clone(); }
            "--mtp" => { i += 1; mtp_path = args[i].clone(); }
            "--m5" => { USE_M5.store(true, Ordering::Relaxed); }
            "--m8" => { USE_M8.store(true, Ordering::Relaxed); }
            "--tokenizer" => { i += 1; tok_path = args[i].clone(); }
            "--ple-dir" => { i += 1; ple_dir_arg = args[i].clone(); }
            "--tokens" | "--max-tokens" => { i += 1; max_tokens = args[i].parse().unwrap_or(64); }
            "--max-seq" => { i += 1; max_seq = args[i].parse().unwrap_or(4096); }
            "--slots" => { i += 1; num_slots = args[i].parse().unwrap_or(4).max(1); }
            "--prompt" => { i += 1; prompt = Some(args[i].clone()); }
            "--serve" => { i += 1; serve_port = Some(args[i].parse().unwrap_or(8732)); }
            "--no-spec" | "--no-dflash" => { use_spec = false; }
            "--bench-prefill" => { i += 1; bench_prefill = Some(args[i].parse().unwrap_or(1024)); }
            "-h" | "--help" => { q4h_path.clear(); break; }
            _ => {}
        }
        i += 1;
    }
    if q4h_path.is_empty() {
        eprintln!("Usage: qwen4_hip --q4h <model.q4h> [--mtp <mtp.q4h>] [--tokenizer <tiktoken.model>] [--ple-dir <model_dir>] [--max-seq 131072] [--slots 4] [--serve 8732] [--prompt \"...\"] [--tokens 64] [--no-spec]");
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
    let ple_path_buf = if !ple_dir_arg.is_empty() {
        std::path::PathBuf::from(&ple_dir_arg)
    } else if let Some(parent) = Path::new(&tok_path).parent() {
        if parent.exists() { parent.to_path_buf() } else { std::path::PathBuf::from("/models/Qwen4-35B-A3B-NVFP4") }
    } else {
        std::path::PathBuf::from("/models/Qwen4-35B-A3B-NVFP4")
    };
    if ple_path_buf.exists() {
        let tp = Instant::now();
        match PleLayer1::load(&engine.module, &ple_path_buf) {
            Ok(ple) => { println!("[qwen4-hip] Layer 1 PLE n-gram table ENABLED (loaded in {:.2}s)", tp.elapsed().as_secs_f64()); engine.ple = Some(ple); }
            Err(e) => eprintln!("[qwen4-hip] PLE load warning: {e}"),
        }
    }
    let mut ws = FastWorkspace::alloc(&engine.module);

    let mut mtp: Option<MtpHip> = if use_spec && !mtp_path.is_empty() && Path::new(&mtp_path).exists() {
        let tm = Instant::now();
        match MtpHip::load(&engine.module, Path::new(&mtp_path), max_seq) {
            Ok(m) => {
                println!("[qwen4-hip] Official 1207 MTP 1-layer GPU draft engine ENABLED ({mtp_path}, loaded in {:.2}s)", tm.elapsed().as_secs_f64());
                Some(m)
            }
            Err(e) => {
                eprintln!("[qwen4-hip] MTP load error: {e}");
                None
            }
        }
    } else {
        None
    };

    // DFlash2 ON by default whenever dflash.q4h exists (unless --no-dflash or --mtp)!
    let mut dflash: Option<DFlash2Hip> = if use_spec && mtp.is_none() && Path::new(&dflash_path).exists() {
        let td = Instant::now();
        match Q4hPack::load(Path::new(&dflash_path)).and_then(|p| DFlash2Hip::load(&engine.module, p, max_seq)) {
            Ok(df) => {
                println!("[qwen4-hip] DFlash2 5-layer GPU draft engine ENABLED ({dflash_path}, loaded in {:.2}s)", td.elapsed().as_secs_f64());
                Some(df)
            }
            Err(e) => {
                eprintln!("[qwen4-hip] DFlash2 load warning: {e} (continuing with N-gram draft)");
                None
            }
        }
    } else {
        None
    };

    if let Some(n_pf) = bench_prefill {
        let dummy: Vec<u32> = (0..n_pf).map(|x| ((x * 131 + 42) % 100000) as u32).collect();
        engine.slot.reset();
        let _ = unsafe { prefill_tokens_fast(&mut engine, &mut ws, &dummy[..n_pf.min(256)]) };
        engine.slot.reset();
        let t0 = Instant::now();
        let next = unsafe { prefill_tokens_fast(&mut engine, &mut ws, &dummy) };
        let dt = t0.elapsed().as_secs_f64();
        println!("[qwen4-hip] PREFILL BENCH: {} tokens in {:.3}s = {:.1} tok/s (next_tok={})", n_pf, dt, n_pf as f64 / dt, next);

        let t_m4 = Instant::now();
        let iters = 10;
        for _ in 0..iters {
            let _ = unsafe { step_tokens_m4(&mut engine, &mut ws, &[next, next, next, next], None) };
            unsafe { commit_m4(&mut engine, &mut ws, 4); }
        }
        let m4_ms = t_m4.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!("[qwen4-hip] M=4 VERIFY BENCH: {:.2} ms/round (4 tok => {:.1} tok/s @ 4.0 accept, {:.1} tok/s @ 3.0 accept)", m4_ms, 4000.0 / m4_ms, 3000.0 / m4_ms);
        if let Some(df) = dflash.as_mut() {
            let t_df = Instant::now();
            for _ in 0..10 {
                let _ = unsafe { df.draft_3(&engine, &ws.fk, next, engine.slot.pos) };
            }
            let df_ms = t_df.elapsed().as_secs_f64() * 1000.0 / 10.0;
            println!("[qwen4-hip] DFLASH2 DRAFT BENCH: {:.2} ms/draft (3 candidate tokens)", df_ms);
        }
        return;
    }

    let tok = Tokenizer::load(&tok_path).expect("tokenizer load failed");
    if let Some(port) = serve_port {
        serve_http(&mut engine, &mut ws, &mut dflash, &mut mtp, &tok, port, num_slots, use_spec);
        return;
    }

    let p = prompt.unwrap_or_else(|| "What is 2 + 2? Answer in one short sentence.".to_string());
    let st = run_prompt(&mut engine, &mut ws, &mut dflash, &mut mtp, &tok, &p, max_tokens, use_spec);
    let avg_acc = if st.spec_rounds > 0 { st.spec_accepted as f64 / st.spec_rounds as f64 } else { 1.0 };
    println!("[qwen4-hip] Prompt: {p}");
    println!(
        "[qwen4-hip] Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.1} tok/s) | DFlash2 rounds={} avg_accept={:.2} tok/rd (draft={:.1}ms)",
        st.prefill_toks, st.prefill_s, st.prefill_toks as f64 / st.prefill_s.max(1e-6),
        st.gen_toks, st.gen_s, if st.gen_s > 0.0 { st.gen_toks as f64 / st.gen_s } else { 0.0 },
        st.spec_rounds, avg_acc, st.dflash_ms
    );
    println!("---\n{}\n---", st.text);
}
