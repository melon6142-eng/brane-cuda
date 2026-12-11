use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
}

struct Mapped {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}
static RAM: Mutex<Option<HashMap<String, Mapped>>> = Mutex::new(None);

use crate::tokenizer::Tokenizer;

struct Loc {
    path: String,
    off: u64,
    len: u64,
    dtype: String,
}

enum Persist {}

extern "C" {
    fn qwen4_persist_new() -> *mut Persist;
    fn qwen4_persist_set_kind(p: *mut Persist, layer: i32, is_qsa: i32, has_ple: i32);
    fn qwen4_persist_upload_f32(p: *mut Persist, layer: i32, which: i32, h: *const f32, n: i32);
    fn qwen4_persist_upload_mat(
        p: *mut Persist, layer: i32, which: i32, bytes: *const u8, scales: *const f32, n: i32, k: i32, kind: i32,
    );
    fn qwen4_persist_upload_expert(
        p: *mut Persist, layer: i32, expert: i32,
        gp: *const u8, gs: *const u8, gts: f32,
        up: *const u8, us: *const u8, uts: f32,
        dp: *const u8, ds: *const u8, dts: f32,
    );
    fn qwen4_persist_upload_final_f32(p: *mut Persist, h: *const f32, n: i32);
    fn qwen4_persist_upload_final_mat(p: *mut Persist, which: i32, bytes: *const u8, scales: *const f32, n: i32, k: i32, kind: i32);
    fn qwen4_persist_upload_lm(p: *mut Persist, bytes: *const u8, scales: *const f32, n: i32, k: i32, kind: i32);
    fn qwen4_persist_upload_ple_f32(p: *mut Persist, which: i32, h: *const f32, n: i32);
    fn qwen4_persist_upload_ple_mat(p: *mut Persist, which: i32, bytes: *const u8, scales: *const f32, n: i32, k: i32, kind: i32);
    fn qwen4_persist_finish(p: *mut Persist);
    fn qwen4_persist_reset(p: *mut Persist);
    fn qwen4_persist_token(p: *mut Persist, embed: *const f32, ple: *const f32, position: i32, token_out: *mut i32, stage_ms: *mut f32);
    fn qwen4_persist_step_batch(p: *mut Persist, embeds: *const f32, ples: *const f32, pos_start: i32, m: i32, token_out: *mut i32, stage_ms: *mut f32, do_lm: i32);
    fn qwen4_persist_step_batch_gpu(p: *mut Persist, tok_ids: *const i32, prev0: i32, prev1: i32, pos_start: i32, m: i32, token_out: *mut i32, stage_ms: *mut f32, do_lm: i32);
    fn qwen4_persist_step_batch_echo(p: *mut Persist, embeds: *const f32, ples: *const f32, pos_start: i32, m: i32, targets: *const i32, logprobs_out: *mut f32, n_targets: i32, token_out: *mut i32, stage_ms: *mut f32);
    fn qwen4_persist_step_batch_echo_gpu(p: *mut Persist, tok_ids: *const i32, prev0: i32, prev1: i32, pos_start: i32, m: i32, targets: *const i32, logprobs_out: *mut f32, n_targets: i32, token_out: *mut i32, stage_ms: *mut f32);
    fn qwen4_persist_init_slots(p: *mut Persist, max_batch: i32, slot_max_seq: i32);
    fn qwen4_persist_bind_slot(p: *mut Persist, slot: i32);
    fn qwen4_persist_init_loop(p: *mut Persist, depth: i32, cd_omega: f32, cd_ref: i32, loop_zero: i32);
    fn qwen4_persist_upload_loop_entry(p: *mut Persist, pass_idx: i32, gs: *const f32, gm: *const f32, a: *const f32, b: *const f32, entry_rank: i32, delta_rms_match: i32);
    fn qwen4_persist_step_stem(p: *mut Persist, embeds: *const f32, ples: *const f32, pos_start: i32, m: i32, out_bf16: *mut u16);
    fn qwen4_persist_step_multi_slot(
        p: *mut Persist, slot_ids: *const i32, embeds: *const f32, ples: *const f32, pos_arr: *const i32,
        b: i32, tokens_out: *mut i32, logits_out: *mut f32, want_logits: i32,
    );
    fn qwen4_persist_step_multi_spec(
        p: *mut Persist, slot_ids: *const i32, embeds: *const f32, ples: *const f32, pos_arr: *const i32,
        b: i32, k: i32, tokens_out: *mut i32, logits_out: *mut f32, want_logits: i32,
    );
    fn qwen4_commit_multi_spec(
        p: *mut Persist, slot_ids: *const i32, acc_arr: *const i32, cache_len_arr: *const i32, b: i32, k: i32,
    );
    fn qwen4_commit_and_extend_multi_spec(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32, acc_arr: *const i32,
        cache_len_arr: *const i32, b: i32, k: i32,
    ) -> i32;
    fn qwen4_gather_spec_taps_dev(p: *mut Persist, slot: i32, n: i32, dst: *mut f32);
    fn qwen4_persist_logits(p: *mut Persist, host: *mut f32, n: i32);
    fn qwen4_persist_bytes(p: *mut Persist) -> u64;
    fn qwen4_device_info(name: *mut u8, len: i32, free_b: *mut u64, total_b: *mut u64, major: *mut i32, minor: *mut i32);
    fn qwen4_state_save(p: *mut Persist);
    fn qwen4_state_load(p: *mut Persist);
    fn qwen4_set_save_snaps(p: *mut Persist, on: i32);
    fn qwen4_restore_slot(p: *mut Persist, slot: i32, cache_len: i32);
    fn qwen4_set_ssm_bf16(on: i32);
    fn qwen4_set_hc_fp8(on: i32);
    fn qwen4_lm_a4_set(mode: i32);
    fn qwen4_lm_a4_prepare() -> i32;
    fn qwen4_commit_spec(p: *mut Persist, acc: i32, cache_len: i32, m: i32);
    fn qwen4_set_tap(p: *mut Persist, mode: i32);
    fn qwen4_bench_fp8_m1(p: *mut Persist);
    fn qwen4_set_cuda_graph(on: i32);
    fn qwen4_graph_reset();
    fn qwen4_set_profile(on: i32);
    fn qwen4_set_layer_experts(li: i32, n: i32);
    fn qwen4_keep_multi(p: *mut Persist, index: i32);
    fn qwen4_copy_multi(p: *mut Persist, host: *mut f32);
    fn qwen4_copy_multi_n(p: *mut Persist, host: *mut f32, n: i32);
    fn qwen4_copy_taps(p: *mut Persist, pos0: i32, n: i32, host: *mut f32);
    fn qwen4_gather_taps_dev(p: *mut Persist, pos0: i32, n: i32, dst: *mut f32);
    fn qwen4_lm_argmax(p: *mut Persist, host: *const f32, tok: *mut i32);
    fn mtp_init() -> i32;
    fn mtp_upload_bf16(id: i32, host: *const u8, n: usize) -> i32;
    fn mtp_reset_cache() -> i32;
    fn mtp_set_streaming(on: i32);
    fn mtp_set_acc64(on: i32);
    fn mtp_draft(h_multi: *const f32, h_embed: *const f32, pos: i32, dbg: *mut u8) -> i32;
    fn mtp_set_embed_bf16(host: *const u8, rows: i32, dim: i32) -> i32;
    fn mtp_draft_chain(p: *mut Persist, d_multi: *const f32, token: i32, pos: i32, n: i32, toks: *mut i32) -> i32;
    fn qwen4_multi_dev(p: *mut Persist) -> *mut f32;
    fn qwen4_mtp_a4_set(on: i32, span: i32);
    fn mtp_prefill_kv_batch(h_multi: *const f32, h_embed: *const f32, pos0: i32, m: i32) -> i32;
    fn mtp_enable_fp8() -> i32;
    fn mtp_copy_sample_multi(sample: *mut f32, multi: *mut f32) -> i32;
    fn mtp_cache_len() -> i32;
    fn mtp_cache_set(n: i32);
    fn df_upload(id: i32, host: *const u8, rows: i32, cols: i32) -> i32;
    fn df_infer(ctx: *const f32, nctx: i32, anchor: i32, emb_a: *const f32, emb_m: *const f32, tok_out: *mut i32) -> i32;
    fn df_extend(ctx: *const f32, n: i32, pos0: i32) -> i32;
    fn df_draft(pos0: i32, anchor: i32, emb_a: *const f32, emb_m: *const f32, tok_out: *mut i32) -> i32;
    fn dfa4_upload(id: i32, host: *const u8, rows: i32, cols: i32) -> i32;
    fn dfa4_extend(ctx: *const f32, n: i32, pos0: i32) -> i32;
    fn dfa4_ctx_dev() -> *mut f32;
    fn dfa4_extend_dev(n: i32, pos0: i32) -> i32;
    fn dfa4_draft(pos0: i32, anchor: i32, emb_a: *const f32, emb_m: *const f32, tok_out: *mut i32) -> i32;
    fn dfa4_init_slots(max_batch: i32, slot_max_seq: i32) -> i32;
    fn dfa4_set_slot(slot: i32) -> i32;
    fn dfa4_reset() -> i32;
    fn dfa4_finalize_fusion() -> i32;
    fn dfa4_draft_batch(
        b: i32, slot_ids: *const i32, pos_arr: *const i32, anchor_ids: *const i32,
        emb_a_batch: *const f32, emb_m: *const f32, tok_out_batch: *mut i32,
    ) -> i32;
    fn qwen4_install_gpu_tables(
        p: *mut Persist, embed_ptr: *const std::ffi::c_void,
        shard_ptrs: *const *const std::ffi::c_void, n_shards: i32, shard_size: i32,
        mult3: *const i64, sizes16: *const i64, offs16: *const i64,
        weight_scale: f32, eos_id: i32,
    ) -> i32;
    fn qwen4_verify_gpu_tables(
        p: *mut Persist, toks: *const i32, prev2_pairs: *const i32, n: i32,
        expected_emb: *const f32, expected_ple: *const f32,
    ) -> i32;
    fn qwen4_dflash_batch_round(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32,
        anchor_ids: *const i32, prev2_pairs: *const i32, emb_m: *const f32,
        b: i32, k_step: i32, draft_toks_out: *mut i32, verify_toks_out: *mut i32,
        logits_out: *mut f32, want_logits: i32,
    ) -> i32;
    fn qwen4_persist_step_multi_spec_gpu(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32,
        tok_ids: *const i32, prev2_pairs: *const i32, b: i32,
        tokens_out: *mut i32, logits_out: *mut f32, want_logits: i32,
    ) -> i32;
    fn qwen4_dflash_batch_round_topk(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32,
        anchor_ids: *const i32, prev2_pairs: *const i32, emb_m: *const f32,
        b: i32, k_step: i32, draft_toks_out: *mut i32, verify_toks_out: *mut i32,
        top_ids_out: *mut i32, top_vals_out: *mut f32,
    ) -> i32;
    fn qwen4_persist_step_multi_spec_gpu_topk(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32,
        tok_ids: *const i32, prev2_pairs: *const i32, b: i32,
        tokens_out: *mut i32, top_ids_out: *mut i32, top_vals_out: *mut f32,
    ) -> i32;
    fn dfa4_set_span(v: i32) -> i32;
    fn brane_dump_expert_profile(path: *const std::os::raw::c_char) -> i32;
    fn dfa4_set_layer_a4(v: i32) -> i32;
    fn dfa4_set_layer_fp8(v: i32) -> i32;
    fn qwen4_ngram_batch_verify(
        p: *mut Persist, slot_ids: *const i32, pos_arr: *const i32,
        anchor_ids: *const i32, draft_ids: *const i32, prev2_pairs: *const i32,
        b: i32, k_step: i32, verify_toks_out: *mut i32,
        logits_out: *mut f32, top_ids_out: *mut i32, top_vals_out: *mut f32, want_logits: i32,
    ) -> i32;
    fn qwen4_prefix_bytes(p: *mut Persist, pos: i32) -> usize;
    fn qwen4_prefix_save(p: *mut Persist, pos: i32, host: *mut u8, cap: usize) -> i32;
    fn qwen4_prefix_load(p: *mut Persist, pos: i32, host: *const u8, n: usize) -> i32;
    fn df_prefix_bytes(pos: i32) -> i32;
    fn df_prefix_save(host: *mut u8, pos: i32) -> i32;
    fn df_prefix_load(host: *const u8, pos: i32) -> i32;
    fn dfa4_prefix_bytes(pos: i32) -> i32;
    fn dfa4_prefix_save(host: *mut u8, pos: i32) -> i32;
    fn dfa4_prefix_load(host: *const u8, pos: i32) -> i32;
    fn qwen4_pfx_dev_alloc(n: usize) -> *mut u8;
    fn qwen4_pfx_dev_free(ptr: *mut u8);
    fn qwen4_pfx_dev_trim();
    fn qwen4_prefix_save_dev(p: *mut Persist, pos: i32, dev: *mut u8, cap: usize) -> i32;
    fn qwen4_pfx_stage_recurrent(p: *mut Persist, pos: i32);
    fn qwen4_prefix_bytes_staged(p: *mut Persist, pos: i32) -> usize;
    fn qwen4_prefix_save_staged_dev(p: *mut Persist, pos: i32, dev: *mut u8, cap: usize) -> i32;
    fn qwen4_prefix_load_dev(p: *mut Persist, pos: i32, dev: *const u8, n: usize) -> i32;
    fn dfa4_prefix_save_dev(dev: *mut u8, pos: i32) -> i32;
    fn dfa4_prefix_load_dev(dev: *const u8, pos: i32) -> i32;
    fn qwen4_set_w8a8(on: i32);
    fn qwen4_hc_set_w8a8(on: i32);
    fn qwen4_set_moe_w4a4(on: i32);
    fn mtp_prefix_bytes() -> i32;
    fn mtp_prefix_save(host: *mut u8) -> i32;
    fn mtp_prefix_load(host: *const u8) -> i32;
}

fn obj_items(j: &super::Json) -> &Vec<(String, super::Json)> {
    match j {
        super::Json::Obj(items) => items,
        _ => panic!("json object expected"),
    }
}

fn index_model(dir: &Path) -> HashMap<String, Loc> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            n.starts_with("model-") && n.ends_with(".safetensors")
        })
        .collect();
    names.sort();
    let mut map = HashMap::new();
    for path in names {
        eprintln!("index {}", path.display());
        let (hlen, hstr) = super::read_header(&path);
        let hj = super::parse_json(&hstr);
        let path_s = path.to_string_lossy().to_string();
        for (k, v) in obj_items(&hj) {
            let Some(offs) = v.get("data_offsets").and_then(|o| o.arr()) else { continue };
            let start = offs[0].num().unwrap() as u64;
            let end = offs[1].num().unwrap() as u64;
            let dtype = v.get("dtype").and_then(|d| d.str()).unwrap_or("").to_string();
            map.insert(k.clone(), Loc { path: path_s.clone(), off: 8 + hlen + start, len: end - start, dtype });
        }
    }
    eprintln!("indexed {} tensors", map.len());
    map
}

fn read_mapped(path: &str, off: u64, n: usize) -> Option<Vec<u8>> {
    let guard = RAM.lock().unwrap();
    let maps = guard.as_ref()?;
    let mapped = maps.get(path)?;
    let start = off as usize;
    let end = start + n;
    if end > mapped.len {
        panic!("map oob {path} {off}+{n}");
    }
    let mut buf = vec![0u8; n];
    unsafe { std::ptr::copy_nonoverlapping(mapped.ptr.add(start), buf.as_mut_ptr(), n) };
    Some(buf)
}

fn mapped_ptr(loc: &Loc) -> Option<*const u8> {
    let guard = RAM.lock().unwrap();
    let maps = guard.as_ref()?;
    let mapped = maps.get(&loc.path)?;
    let start = loc.off as usize;
    let end = start.checked_add(loc.len as usize)?;
    if end > mapped.len {
        panic!("map oob {} {}+{}", loc.path, loc.off, loc.len);
    }
    Some(unsafe { mapped.ptr.add(start) })
}

fn read_span(path: &str, off: u64, n: usize, open: &mut HashMap<String, File>) -> Vec<u8> {
    if let Some(buf) = read_mapped(path, off, n) {
        return buf;
    }
    let f = open.entry(path.to_string()).or_insert_with(|| File::open(path).unwrap());
    let mut buf = vec![0u8; n];
    f.read_exact_at(&mut buf, off).unwrap();
    buf
}

fn warm_ple(map: &HashMap<String, Loc>) {
    let mut want: Vec<&Loc> = Vec::new();
    want.push(must(map, "model.language_model.embed_tokens.weight"));
    let mut keys: Vec<&String> = map
        .keys()
        .filter(|k| k.contains("ple.ple_embedding.ngram_embedding.shard_") && k.ends_with(".weight"))
        .collect();
    keys.sort();
    for key in keys {
        want.push(must(map, key));
    }
    let mut by_path: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
    for loc in want {
        by_path.entry(loc.path.clone()).or_default().push((loc.off, loc.len));
    }
    let mut maps = HashMap::new();
    let mut pages = 0usize;
    for (path, ranges) in &by_path {
        let file = File::open(path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            panic!("mmap {path}");
        }
        for &(off, n) in ranges {
            let page = 4096usize;
            let start = (off as usize) & !(page - 1);
            let mut end = (off as usize) + (n as usize);
            end = (end + page - 1) & !(page - 1);
            if end > len {
                end = len;
            }
            if end <= start {
                continue;
            }
            unsafe { madvise(ptr.add(start), end - start, 3); }
            let mut sink = 0u8;
            let mut i = start;
            while i < end {
                sink ^= unsafe { *ptr.add(i) };
                i += page;
                pages += 1;
            }
            std::hint::black_box(sink);
        }
        maps.insert(path.clone(), Mapped { ptr, len });
    }
    println!("PLE_RAM_FILES {} PAGES {pages}", maps.len());
    *RAM.lock().unwrap() = Some(maps);
}

fn install_ple(map: &HashMap<String, Loc>, mode: i32) {
    let avail = mem_available_gib();
    let on = if mode == 0 { false } else if mode == 1 { true } else { avail > 32.0 };
    println!("PLE_RAM {} mode {mode} memavail_gib {avail:.2}", on as i32);
    if !on {
        return;
    }
    let t = Instant::now();
    warm_ple(map);
    println!("PLE_RAM_LOAD_S {:.3}", t.elapsed().as_secs_f64());
}

fn read_bytes(open: &mut HashMap<String, File>, loc: &Loc) -> Vec<u8> {
    let f = open.entry(loc.path.clone()).or_insert_with(|| File::open(&loc.path).unwrap());
    let mut buf = vec![0u8; loc.len as usize];
    f.read_exact_at(&mut buf, loc.off).unwrap();
    buf
}

fn must<'a>(map: &'a HashMap<String, Loc>, key: &str) -> &'a Loc {
    map.get(key).unwrap_or_else(|| panic!("missing tensor {key}"))
}

fn to_f32(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        "BF16" => bytes.chunks_exact(2).map(|c| f32::from_bits(((c[1] as u32) << 8 | c[0] as u32) << 16)).collect(),
        "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "I64" => bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        other => panic!("unsupported dtype {other} len {}", bytes.len()),
    }
}

fn selective(which: i32) -> bool {
    matches!(which, 7 | 8 | 9 | 10 | 11 | 14 | 15 | 16 | 17 | 18)
}

// ---- qwen4-loop-v1 adapter loader ---------------------------------------
// Reads loop_config.json + loop.safetensors from --loop-dir. The LoRA table
// merges LoRA deltas into BF16 weights at upload time; the entry table is
// uploaded to device after load_engine.

fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() { return 0x7fc0; }
    if x.is_infinite() { return if x > 0.0 { 0x7f80 } else { 0xff80 }; }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

struct LoopLoRAEntry {
    a: Vec<f32>, // [r, k]
    b: Vec<f32>, // [n, r]
    n: usize,
    k: usize,
    r: usize,
}

struct LoopLoRA {
    lora_scale: f32,
    entries: HashMap<String, LoopLoRAEntry>,
}

impl LoopLoRA {
    // Merge LoRA (scale * (B @ A)) into raw BF16 weight bytes.
    fn merge(&self, key: &str, raw: &[u8], n: usize, k: usize) -> Vec<u8> {
        let e = self.entries.get(key).unwrap();
        if e.n != n || e.k != k {
            panic!("loop lora {key}: shape ({}x{}) vs upload ({}x{})", e.n, e.k, n, k);
        }
        let mut w: Vec<f32> = raw.chunks_exact(2)
            .map(|c| f32::from_bits(((c[1] as u32) << 8 | c[0] as u32) << 16))
            .collect();
        for i in 0..e.n {
            let row = i * k;
            for c in 0..k {
                let mut acc = 0.0f32;
                for j in 0..e.r {
                    acc += e.b[i * e.r + j] * e.a[j * k + c];
                }
                w[row + c] += self.lora_scale * acc;
            }
        }
        let mut out = Vec::with_capacity(n * k * 2);
        for v in &w {
            out.extend_from_slice(&bf16_bits(*v).to_le_bytes());
        }
        out
    }
}

struct LoopConfig {
    passes: usize,
    core_start: usize,
    core_end: usize,
    coda_lora_end: usize,
    entry_rank: usize,
    delta_rms_match: bool,
    lora_rank: usize,
    lora_scale: f32,
    lora_targets: Vec<String>,
}

fn read_file_span(path: &Path, off: u64, len: u64) -> Vec<u8> {
    let f = File::open(path).unwrap();
    let mut buf = vec![0u8; len as usize];
    f.read_exact_at(&mut buf, off).unwrap();
    buf
}

// One safetensors entry: byte span + dtype + shape.
struct ShapedLoc {
    off: u64,
    len: u64,
    dtype: String,
    shape: Vec<usize>,
}

fn load_safetensors(path: &Path) -> HashMap<String, ShapedLoc> {
    let (hlen, hstr) = super::read_header(path);
    let hj = super::parse_json(&hstr);
    let mut map = HashMap::new();
    for (k, v) in obj_items(&hj) {
        let Some(offs) = v.get("data_offsets").and_then(|o| o.arr()) else { continue };
        if offs.len() != 2 { continue; }
        let start = offs[0].num().unwrap() as u64;
        let end = offs[1].num().unwrap() as u64;
        let dtype = v.get("dtype").and_then(|d| d.str()).unwrap_or("").to_string();
        let shape = v.get("shape").and_then(|s| s.arr())
            .map(|a| a.iter().filter_map(|x| x.num()).map(|n| n as usize).collect::<Vec<usize>>())
            .unwrap_or_default();
        map.insert(k.clone(), ShapedLoc { off: 8 + hlen + start, len: end - start, dtype, shape });
    }
    map
}

fn load_loop_config(path: &Path) -> LoopConfig {
    let text = std::fs::read_to_string(path).unwrap();
    let j = super::parse_json(&text);
    let format = j.get("format").and_then(|f| f.str()).unwrap_or("").to_string();
    if format != "qwen4-loop-v1" {
        panic!("unsupported loop format '{format}' (expected qwen4-loop-v1)");
    }
    let num = |k: &str, d: usize| j.get(k).and_then(|v| v.num()).map(|n| n as usize).unwrap_or(d);
    let lora_targets: Vec<String> = j.get("lora_targets").and_then(|v| v.arr())
        .map(|a| a.iter().filter_map(|x| x.str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    if lora_targets.is_empty() {
        panic!("loop_config.json has empty lora_targets");
    }
    LoopConfig {
        passes: num("passes", 2),
        core_start: num("core_start", 24),
        core_end: num("core_end", 36),
        coda_lora_end: num("coda_lora_end", 38),
        entry_rank: num("entry_rank", 128),
        delta_rms_match: matches!(j.get("delta_rms_match"), Some(super::Json::Bool(true))),
        lora_rank: num("lora_rank", 16),
        lora_scale: j.get("lora_scale").and_then(|v| v.num()).unwrap_or(2.0) as f32,
        lora_targets,
    }
}

// Load the full adapter checkpoint (LoRA table + per-pass entry params).
// LoRA entries are indexed by the raw key of the adapted weight, e.g.
// "model.language_model.layers.24.linear_attn.in_proj_qkv.weight".
struct LoopEntry {
    gs: Vec<f32>,   // [4, 2048] = 8192
    gm: Vec<f32>,   // [4, 2048] = 8192
    a: Vec<f32>,    // [4096, rank]
    b: Vec<f32>,    // [rank, 2048]
    entry_rank: usize,
    delta_rms_match: bool,
}

struct LoopCheckpoint {
    config: LoopConfig,
    lora: LoopLoRA,
    entries: Vec<LoopEntry>, // per pass (q = 1..passes-1)
}

fn load_loop_checkpoint(dir: &Path) -> LoopCheckpoint {
    let config = load_loop_config(&dir.join("loop_config.json"));
    if config.passes < 2 {
        panic!("loop_config.json passes must be >= 2");
    }
    if config.lora_rank < 1 {
        panic!("loop_config.json lora_rank must be >= 1");
    }
    let path = dir.join("loop.safetensors");
    let st = load_safetensors(&path);
    // LoRA table: for each adapted weight, pull `lora.<full_key>.{a,b}`.
    let mut entries: HashMap<String, LoopLoRAEntry> = HashMap::new();
    for li in config.core_start..config.coda_lora_end {
        for suffix in &config.lora_targets {
            let full_key = format!("model.language_model.layers.{li}.{suffix}");
            let a_key = format!("lora.{full_key}.a");
            let b_key = format!("lora.{full_key}.b");
            let (a_info, b_info) = match (st.get(&a_key), st.get(&b_key)) {
                (None, None) => continue,
                (Some(_), None) | (None, Some(_)) => {
                    panic!("half LoRA pair for {full_key} in loop.safetensors");
                }
                (Some(ai), Some(bi)) => (ai, bi),
            };
            let a_raw = read_file_span(&path, a_info.off, a_info.len);
            let b_raw = read_file_span(&path, b_info.off, b_info.len);
            let a = to_f32(&a_info.dtype, &a_raw);
            let b = to_f32(&b_info.dtype, &b_raw);
            let r = a_info.shape[0];
            let k = a_info.shape[1];
            let n = b_info.shape[0];
            if a_info.shape.len() != 2 || b_info.shape.len() != 2 || b_info.shape[1] != r {
                panic!("bad LoRA shape {a_key} {:?} {b_key} {:?}", a_info.shape, b_info.shape);
            }
            if b.len() != n * r {
                panic!("bad LoRA b elems {b_key} {} (expected {})", b.len(), n * r);
            }
            if a.len() != r * k {
                panic!("bad LoRA a elems {a_key} {} (expected {})", a.len(), r * k);
            }
            entries.insert(full_key, LoopLoRAEntry { a, b, n, k, r });
        }
    }
    if entries.is_empty() {
        panic!("no LoRA tensors found in loop.safetensors");
    }
    // Entry params: entry.p{q}.{gs,gm,a,b} for q = 1..passes-1.
    let mut entry_list = Vec::new();
    for q in 1..config.passes {
        let gs = read_entry_tensor(&path, &st, &format!("entry.p{q}.gs"));
        let gm = read_entry_tensor(&path, &st, &format!("entry.p{q}.gm"));
        let a = read_entry_tensor(&path, &st, &format!("entry.p{q}.a"));
        let b = read_entry_tensor(&path, &st, &format!("entry.p{q}.b"));
        entry_list.push(LoopEntry {
            gs, gm, a, b,
            entry_rank: config.entry_rank,
            delta_rms_match: config.delta_rms_match,
        });
    }
    let lora_scale = config.lora_scale;
    LoopCheckpoint {
        config,
        lora: LoopLoRA { lora_scale, entries },
        entries: entry_list,
    }
}

fn read_entry_tensor(path: &Path, st: &HashMap<String, ShapedLoc>, key: &str) -> Vec<f32> {
    let Some(loc) = st.get(key) else {
        panic!("missing entry tensor {key} in loop.safetensors");
    };
    let v = to_f32(&loc.dtype, &read_file_span(path, loc.off, loc.len));
    v
}

fn upload_f32(p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, key: &str, layer: i32, which: i32, n: usize) {
    let loc = must(map, key);
    let raw = read_bytes(open, loc);
    let v = to_f32(&loc.dtype, &raw);
    if v.len() != n {
        panic!("{key}: got {} elems, expected {n}", v.len());
    }
    unsafe { qwen4_persist_upload_f32(p, layer, which, v.as_ptr(), n as i32); }
}

fn upload_mat(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>,
    key: &str, layer: i32, which: i32, n: usize, k: usize, fp8_mode: bool,
    lora: Option<&LoopLoRA>, merged_count: &mut usize,
) {
    let loc = must(map, key);
    let raw = read_bytes(open, loc);
    if loc.dtype != "BF16" {
        panic!("{key} dtype {}", loc.dtype);
    }
    if raw.len() != n * k * 2 {
        panic!("{key}: {} bytes, expected {}", raw.len(), n * k * 2);
    }
    // Optional LoRA merge: W_base + lora_scale * (B @ A) (BF16 in/out).
    let raw = if let Some(l) = lora {
        if l.entries.contains_key(key) {
            *merged_count += 1;
            l.merge(key, &raw, n, k)
        } else {
            raw
        }
    } else {
        raw
    };
    let use_fp8 = fp8_mode && selective(which);
    if use_fp8 {
        // kind 2: device __nv_cvt_float_to_fp8, per-row scale max_abs/448.
        unsafe { qwen4_persist_upload_mat(p, layer, which, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 2); }
    } else {
        unsafe { qwen4_persist_upload_mat(p, layer, which, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 0); }
    }
}

fn upload_ple_f32(p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, key: &str, which: i32, n: usize) {
    let loc = must(map, key);
    let v = to_f32(&loc.dtype, &read_bytes(open, loc));
    if v.len() != n { panic!("{key} len {}", v.len()); }
    unsafe { qwen4_persist_upload_ple_f32(p, which, v.as_ptr(), n as i32); }
}

fn upload_ple_mat(p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, key: &str, which: i32, n: usize, k: usize, fp8_mode: bool) {
    let loc = must(map, key);
    let raw = read_bytes(open, loc);
    if raw.len() != n * k * 2 { panic!("{key} bytes {}", raw.len()); }
    if fp8_mode {
        unsafe { qwen4_persist_upload_ple_mat(p, which, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 2); }
    } else {
        unsafe { qwen4_persist_upload_ple_mat(p, which, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 0); }
    }
}

fn scalar_f32(map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, key: &str) -> f32 {
    let loc = must(map, key);
    let v = to_f32(&loc.dtype, &read_bytes(open, loc));
    v[0]
}

fn load_engine(model: &Path, map: &HashMap<String, Loc>, fp8_mode: bool, lora: Option<&LoopLoRA>) -> (*mut Persist, usize) {
    let p = unsafe { qwen4_persist_new() };
    let mut open = HashMap::new();
    let mut merged_count = 0usize;
    let qsa = [3usize, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    let compact_masks: Option<Vec<Vec<usize>>> = std::env::var("BRANE_COMPACT_MASK").ok().and_then(|mp| {
        if mp.is_empty() { return None; }
        let txt = std::fs::read_to_string(&mp).unwrap_or_else(|e| panic!("BRANE_COMPACT_MASK {mp}: {e}"));
        let mut out = Vec::with_capacity(40);
        for line in txt.lines() {
            let tr = line.trim();
            if tr.is_empty() { continue; }
            let kept: Vec<usize> = if tr.contains(',') {
                tr.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect()
            } else {
                tr.chars().filter(|c| *c == '0' || *c == '1').enumerate()
                    .filter_map(|(idx, c)| if c == '1' { Some(idx) } else { None }).collect()
            };
            if !kept.is_empty() { out.push(kept); }
        }
        assert_eq!(out.len(), 40, "BRANE_COMPACT_MASK must have 40 rows");
        let tot_e: usize = out.iter().map(|r| r.len()).sum();
        let min_e = out.iter().map(|r| r.len()).min().unwrap_or(256);
        let max_e = out.iter().map(|r| r.len()).max().unwrap_or(256);
        for (li, row) in out.iter().enumerate() {
            unsafe { qwen4_set_layer_experts(li as i32, row.len() as i32); }
        }
        eprintln!("BRANE_COMPACT_MASK active: {tot_e}/10240 experts (avg {:.1}/256, min={min_e}, max={max_e})", tot_e as f64 / 40.0);
        Some(out)
    });
    for layer in 0..40usize {
        let is_qsa = qsa.contains(&layer);
        let has_ple = layer == 1;
        unsafe { qwen4_persist_set_kind(p, layer as i32, is_qsa as i32, has_ple as i32); }
        let lp = format!("model.language_model.layers.{layer}.");
        eprintln!("load layer {layer} {}", if is_qsa { "QSA" } else { "GDN" });
        upload_f32(p, map, &mut open, &format!("{lp}attn_hyper_connection.hc_norm.weight"), layer as i32, 0, 8192);
        upload_mat(p, map, &mut open, &format!("{lp}attn_hyper_connection.input_mix_weight_down.weight"), layer as i32, 0, 256, 8192, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}attn_hyper_connection.input_mix_weight_up.weight"), layer as i32, 1, 8192, 256, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}attn_hyper_connection.block_inject_weight.weight"), layer as i32, 2, 4, 8192, fp8_mode, lora, &mut merged_count);
        upload_f32(p, map, &mut open, &format!("{lp}mlp_hyper_connection.hc_norm.weight"), layer as i32, 1, 8192);
        upload_mat(p, map, &mut open, &format!("{lp}mlp_hyper_connection.input_mix_weight_down.weight"), layer as i32, 3, 256, 8192, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}mlp_hyper_connection.input_mix_weight_up.weight"), layer as i32, 4, 8192, 256, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}mlp_hyper_connection.block_inject_weight.weight"), layer as i32, 5, 4, 8192, fp8_mode, lora, &mut merged_count);
        if let Some(ref cm) = compact_masks {
            let kept = &cm[layer];
            let rloc = must(map, &format!("{lp}mlp.gate.weight"));
            let rraw = read_bytes(&mut open, rloc);
            let row_bytes = rraw.len() / 256;
            let mut sliced = Vec::with_capacity(kept.len() * row_bytes);
            for &orig_e in kept {
                sliced.extend_from_slice(&rraw[orig_e * row_bytes..(orig_e + 1) * row_bytes]);
            }
            unsafe {
                qwen4_persist_upload_mat(p, layer as i32, 6, sliced.as_ptr(), std::ptr::null(), kept.len() as i32, 2048, 0);
            }
        } else {
            upload_mat(p, map, &mut open, &format!("{lp}mlp.gate.weight"), layer as i32, 6, 256, 2048, fp8_mode, lora, &mut merged_count);
        }
        upload_mat(p, map, &mut open, &format!("{lp}mlp.shared_expert.gate_proj.weight"), layer as i32, 7, 512, 2048, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}mlp.shared_expert.up_proj.weight"), layer as i32, 8, 512, 2048, fp8_mode, lora, &mut merged_count);
        upload_mat(p, map, &mut open, &format!("{lp}mlp.shared_expert.down_proj.weight"), layer as i32, 9, 2048, 512, fp8_mode, lora, &mut merged_count);
        upload_f32(p, map, &mut open, &format!("{lp}mlp.shared_expert_gate.weight"), layer as i32, 2, 2048);
        if is_qsa {
            let a = format!("{lp}self_attn.");
            upload_mat(p, map, &mut open, &format!("{a}q_proj.weight"), layer as i32, 15, 8192, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}k_proj.weight"), layer as i32, 16, 512, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}v_proj.weight"), layer as i32, 17, 512, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}o_proj.weight"), layer as i32, 18, 2048, 4096, fp8_mode, lora, &mut merged_count);
            upload_f32(p, map, &mut open, &format!("{a}q_norm.weight"), layer as i32, 7, 256);
            upload_f32(p, map, &mut open, &format!("{a}k_norm.weight"), layer as i32, 8, 256);
            upload_mat(p, map, &mut open, &format!("{a}indexer.index_qk_proj.weight"), layer as i32, 19, 640, 2048, false, lora, &mut merged_count);
            upload_f32(p, map, &mut open, &format!("{a}indexer.q_layernorm.weight"), layer as i32, 9, 128);
            upload_f32(p, map, &mut open, &format!("{a}indexer.k_layernorm.weight"), layer as i32, 10, 128);
        } else {
            let a = format!("{lp}linear_attn.");
            upload_mat(p, map, &mut open, &format!("{a}in_proj_qkv.weight"), layer as i32, 10, 8192, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}in_proj_z.weight"), layer as i32, 11, 4096, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}in_proj_a.weight"), layer as i32, 12, 32, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}in_proj_b.weight"), layer as i32, 13, 32, 2048, fp8_mode, lora, &mut merged_count);
            upload_mat(p, map, &mut open, &format!("{a}out_proj.weight"), layer as i32, 14, 2048, 4096, fp8_mode, lora, &mut merged_count);
            upload_f32(p, map, &mut open, &format!("{a}A_log"), layer as i32, 3, 32);
            upload_f32(p, map, &mut open, &format!("{a}dt_bias"), layer as i32, 4, 32);
            upload_f32(p, map, &mut open, &format!("{a}conv1d.weight"), layer as i32, 5, 8192 * 4);
            upload_f32(p, map, &mut open, &format!("{a}norm.weight"), layer as i32, 6, 128);
        }
        let exp_list: Vec<usize> = match &compact_masks {
            Some(cm) => cm[layer].clone(),
            None => (0..256usize).collect(),
        };
        for (compact_idx, &e) in exp_list.iter().enumerate() {
            let b = format!("{lp}mlp.experts.{e}.");
            let gp = read_bytes(&mut open, must(map, &format!("{b}gate_proj.weight")));
            let gs = read_bytes(&mut open, must(map, &format!("{b}gate_proj.weight_scale")));
            let gts = scalar_f32(map, &mut open, &format!("{b}gate_proj.weight_scale_2"));
            let up = read_bytes(&mut open, must(map, &format!("{b}up_proj.weight")));
            let us = read_bytes(&mut open, must(map, &format!("{b}up_proj.weight_scale")));
            let uts = scalar_f32(map, &mut open, &format!("{b}up_proj.weight_scale_2"));
            let dp = read_bytes(&mut open, must(map, &format!("{b}down_proj.weight")));
            let ds = read_bytes(&mut open, must(map, &format!("{b}down_proj.weight_scale")));
            let dts = scalar_f32(map, &mut open, &format!("{b}down_proj.weight_scale_2"));
            if gp.len() != 524288 || gs.len() != 65536 || up.len() != 524288 || us.len() != 65536 || dp.len() != 524288 || ds.len() != 65536 {
                panic!("expert {layer}/{e} sizes gp {} gs {} up {} us {} dp {} ds {}", gp.len(), gs.len(), up.len(), us.len(), dp.len(), ds.len());
            }
            unsafe {
                qwen4_persist_upload_expert(p, layer as i32, compact_idx as i32, gp.as_ptr(), gs.as_ptr(), gts, up.as_ptr(), us.as_ptr(), uts, dp.as_ptr(), ds.as_ptr(), dts);
            }
            if compact_idx % 64 == 0 { eprintln!("  experts {compact_idx}/{}", exp_list.len()); }
        }
    }
    eprintln!("load final + lm_head + ple proj");
    {
        let key = "model.language_model.hyper_connection_mixer.hc_norm.weight";
        let v = to_f32(&must(map, key).dtype, &read_bytes(&mut open, must(map, key)));
        unsafe { qwen4_persist_upload_final_f32(p, v.as_ptr(), v.len() as i32); }
        for (which, key, n, k) in [
            (0, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192),
            (1, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256),
        ] {
            let raw = read_bytes(&mut open, must(map, key));
            unsafe { qwen4_persist_upload_final_mat(p, which, raw.as_ptr(), std::ptr::null(), n, k, 0); }
        }
        let lm = must(map, "lm_head.weight");
        let raw = read_bytes(&mut open, lm);
        let k = 2048usize;
        if raw.len() % (k * 2) != 0 { panic!("lm_head bytes {}", raw.len()); }
        let n = raw.len() / (k * 2);
        eprintln!("lm_head rows {n}");
        if fp8_mode {
            unsafe { qwen4_persist_upload_lm(p, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 2); }
        } else {
            unsafe { qwen4_persist_upload_lm(p, raw.as_ptr(), std::ptr::null(), n as i32, k as i32, 0); }
        }
        let ple = "model.language_model.layers.1.ple.";
        upload_ple_mat(p, map, &mut open, &format!("{ple}key_proj.weight"), 0, 8192, 2048, fp8_mode);
        upload_ple_mat(p, map, &mut open, &format!("{ple}value_proj.weight"), 1, 2048, 2048, fp8_mode);
        upload_ple_f32(p, map, &mut open, &format!("{ple}norm_key.weight"), 0, 8192);
        upload_ple_f32(p, map, &mut open, &format!("{ple}norm_query.weight"), 1, 8192);
        upload_ple_f32(p, map, &mut open, &format!("{ple}norm_conv.weight"), 2, 8192);
        upload_ple_f32(p, map, &mut open, &format!("{ple}conv1d.weight"), 3, 8192 * 4);
    }
    unsafe { qwen4_persist_finish(p); }
    (p, merged_count)
}

struct PleMeta {
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
    weight_scale: f32,
    shard_size: usize,
}

fn load_i64(map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, key: &str) -> Vec<i64> {
    let loc = must(map, key);
    let raw = read_bytes(open, loc);
    match loc.dtype.as_str() {
        "I64" => raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
        "I32" => raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        other => panic!("{key} dtype {other}"),
    }
}

fn load_ple_meta(map: &HashMap<String, Loc>) -> PleMeta {
    let mut open = HashMap::new();
    let ple = "model.language_model.layers.1.ple.ple_embedding.";
    let mult = load_i64(map, &mut open, &format!("{ple}layer_multipliers"));
    let sizes_v = load_i64(map, &mut open, &format!("{ple}ngram_heads_vocab_sizes"));
    let offs = load_i64(map, &mut open, &format!("{ple}ngram_heads_offsets"));
    let scale = scalar_f32(map, &mut open, &format!("{ple}ngram_embedding.weight_scale"));
    let mut multipliers = [0i64; 3];
    let mut sizes = [0i64; 16];
    let mut offsets = [0i64; 16];
    for i in 0..3 { multipliers[i] = mult[i]; }
    for i in 0..16 { sizes[i] = sizes_v[i]; offsets[i] = offs[i]; }
    let raw_sum: i64 = sizes.iter().sum();
    let org = ((raw_sum + 511) / 512) * 512;
    let shard_size = ((org + 127) / 128) as usize;
    PleMeta { multipliers, sizes, offsets, weight_scale: scale, shard_size }
}

struct FastPleTable {
    embed_ptr: usize,
    embed_len: usize,
    shards: Vec<(usize, usize)>,
    shard_size: usize,
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
    fp8_lut: [f32; 256],
}

static FAST_PLE: std::sync::OnceLock<Option<FastPleTable>> = std::sync::OnceLock::new();

fn init_fast_ple(map: &HashMap<String, Loc>, meta: &PleMeta) -> Option<&'static FastPleTable> {
    FAST_PLE.get_or_init(|| {
        let embed_loc = must(map, "model.language_model.embed_tokens.weight");
        let eptr = mapped_ptr(embed_loc)?;
        let mut shards = Vec::new();
        for s in 0.. {
            let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            let Some(loc) = map.get(&key) else { break; };
            let ptr = mapped_ptr(loc)?;
            shards.push((ptr as usize, loc.len as usize));
        }
        if shards.is_empty() { return None; }
        let mut fp8_lut = [0f32; 256];
        for b in 0..256usize {
            fp8_lut[b] = super::fp8_e4m3_to_f32(b as u8) * meta.weight_scale;
        }
        Some(FastPleTable {
            embed_ptr: eptr as usize,
            embed_len: embed_loc.len as usize,
            shards,
            shard_size: meta.shard_size,
            multipliers: meta.multipliers,
            sizes: meta.sizes,
            offsets: meta.offsets,
            fp8_lut,
        })
    }).as_ref()
}

fn fill_embeds_ples(
    map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta,
    seq: &[i64], pos: usize, m: usize, embeds: &mut Vec<f32>, ples: &mut Vec<f32>,
) {
    embeds.resize(m * 2048, 0.0);
    ples.resize(m * 2048, 0.0);
    if let Some(tbl) = init_fast_ple(map, meta) {
        let fill_one = |i: usize, emb_dst: &mut [f32], ple_dst: &mut [f32]| {
            let t = pos + i;
            let token = seq[t];
            let prev = prev_of(seq, t);
            let eoff = (token as usize).saturating_mul(4096);
            assert!(eoff + 4096 <= tbl.embed_len, "embed oob tok {token}");
            let src_e = unsafe { std::slice::from_raw_parts((tbl.embed_ptr as *const u8).add(eoff), 4096) };
            for (dst_f, c) in emb_dst.iter_mut().zip(src_e.chunks_exact(2)) {
                *dst_f = f32::from_bits(((c[1] as u32) << 8 | c[0] as u32) << 16);
            }
            let eos = 248044i64;
            let m0 = token.wrapping_mul(tbl.multipliers[0]);
            let cand1 = prev[1];
            let cand2 = if cand1 == eos { eos } else { prev[0] };
            let m1 = cand1.wrapping_mul(tbl.multipliers[1]);
            let m2 = cand2.wrapping_mul(tbl.multipliers[2]);
            for h in 0..16usize {
                let mut term = m0 ^ m1;
                if h >= 8 { term ^= m2; }
                let size = tbl.sizes[h];
                let rem = ((term % size) + size) % size;
                let gid = rem + tbl.offsets[h];
                let sidx = (gid / tbl.shard_size as i64) as usize;
                let row = (gid % tbl.shard_size as i64) as usize;
                let (sp, slen) = tbl.shards[sidx];
                let roff = row * 128;
                assert!(roff + 128 <= slen, "ple oob sidx {sidx} row {row}");
                let src_p = unsafe { std::slice::from_raw_parts((sp as *const u8).add(roff), 128) };
                let pdst = &mut ple_dst[h * 128..(h + 1) * 128];
                for j in 0..128usize {
                    pdst[j] = tbl.fp8_lut[src_p[j] as usize];
                }
            }
        };
        if m >= 256 {
            let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12).max(1);
            let chunk_n = (m + nthreads - 1) / nthreads;
            std::thread::scope(|s| {
                for (ti, (ec, pc)) in embeds.chunks_mut(chunk_n * 2048).zip(ples.chunks_mut(chunk_n * 2048)).enumerate() {
                    let base = ti * chunk_n;
                    let cnt = ec.len() / 2048;
                    s.spawn(move || {
                        for j in 0..cnt {
                            fill_one(base + j, &mut ec[j * 2048..(j + 1) * 2048], &mut pc[j * 2048..(j + 1) * 2048]);
                        }
                    });
                }
            });
        } else {
            for i in 0..m {
                fill_one(i, &mut embeds[i * 2048..(i + 1) * 2048], &mut ples[i * 2048..(i + 1) * 2048]);
            }
        }
        return;
    }
    for i in 0..m {
        let t = pos + i;
        let er = embed_row(map, open, seq[t]);
        let pr = ple_embed(map, open, meta, seq[t], prev_of(seq, t));
        embeds[i * 2048..(i + 1) * 2048].copy_from_slice(&er);
        ples[i * 2048..(i + 1) * 2048].copy_from_slice(&pr);
    }
}

fn embed_row(map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, token: i64) -> Vec<f32> {
    let loc = must(map, "model.language_model.embed_tokens.weight");
    let buf = read_span(&loc.path, loc.off + token as u64 * 4096, 4096, open);
    to_f32("BF16", &buf)
}

fn ple_embed(map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta, token: i64, prev: [i64; 2]) -> Vec<f32> {
    let ids = super::compute_ple_ids_rust(token, prev, meta.multipliers, meta.sizes, meta.offsets, 248044);
    let mut out = vec![0f32; 2048];
    for h in 0..16 {
        let gid = ids[h];
        let shard_idx = (gid / meta.shard_size as i64) as usize;
        let row = (gid % meta.shard_size as i64) as usize;
        let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight");
        let loc = must(map, &key);
        let buf = read_span(&loc.path, loc.off + row as u64 * 128, 128, open);
        for j in 0..128 {
            out[h * 128 + j] = super::fp8_e4m3_to_f32(buf[j]) * meta.weight_scale;
        }
    }
    out
}

fn prev_of(seq: &[i64], t: usize) -> [i64; 2] {
    if t == 0 { [248044, 248044] }
    else if t == 1 { [248044, seq[0]] }
    else { [seq[t - 2], seq[t - 1]] }
}

fn cuda_mem() -> (f64, f64) {
    let mut name = [0u8; 64];
    let mut free_b = 0u64;
    let mut total_b = 0u64;
    let mut major = 0i32;
    let mut minor = 0i32;
    unsafe { qwen4_device_info(name.as_mut_ptr(), 64, &mut free_b, &mut total_b, &mut major, &mut minor); }
    (free_b as f64 / 1024f64.powi(3), total_b as f64 / 1024f64.powi(3))
}

fn mem_available_gib() -> f64 {
    let f = File::open("/proc/meminfo").unwrap();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: f64 = rest.split_whitespace().next().unwrap().parse().unwrap();
            return kb / 1024.0 / 1024.0;
        }
    }
    0.0
}

struct Prompt {
    name: String,
    ids: Vec<i64>,
    expect: Vec<i64>,
}

fn load_suite(path: &Path) -> Vec<Prompt> {
    let text = std::fs::read_to_string(path).unwrap();
    let root = super::parse_json(&text);
    let arr = root.get("prompts").and_then(|p| p.arr()).unwrap();
    arr.iter().map(|p| {
        let name = p.get("name").and_then(|s| s.str()).unwrap().to_string();
        let ids = p.get("input_token_ids_tokenizer").and_then(|a| a.arr()).unwrap().iter().map(|n| n.num().unwrap() as i64).collect();
        let expect = p.get("output_token_ids_api").and_then(|a| a.arr()).unwrap().iter().map(|n| n.num().unwrap() as i64).collect();
        Prompt { name, ids, expect }
    }).collect()
}

fn chunk_limit() -> usize {
    let base = PREFILL_CHUNK.load(std::sync::atomic::Ordering::Relaxed);
    match std::env::var("QWEN4_CHUNK") {
        Ok(s) => s.parse::<usize>().unwrap_or(base).clamp(1, 8192),
        Err(_) => base.clamp(1, 8192),
    }
}

static DECODE_PREFILL_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn decode_prefill_cap_env() -> usize {
    *DECODE_PREFILL_CAP.get_or_init(|| {
        std::env::var("QWEN4_DECODE_PREFILL_CHUNK")
            .ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(6144)
    })
}

static DECODE_ROUNDS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn decode_rounds_env() -> usize {
    *DECODE_ROUNDS.get_or_init(|| {
        std::env::var("QWEN4_DECODE_ROUNDS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(1usize)
    })
}

static BATCH_K8_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn batch_k8_cap_env() -> usize {
    *BATCH_K8_CAP.get_or_init(|| {
        std::env::var("QWEN4_BATCH_K8").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| (1..=7).contains(&v)).unwrap_or(3usize)
    })
}

/// Multi-stream batch depth ladder: keeps verify M on 16-row MMA boundaries (B=1..2->7, B=3..4->3 [M<=16], B=5..8->1 [M<=16]).
fn batch_k_cap(b_cnt: usize) -> usize {
    let cap = draft_cap();
    let c = match b_cnt {
        0..=2 => cap,
        3 | 4 => 3,
        5..=12 => batch_k8_cap_env(),
        _ => 1,
    };
    c.min(cap)
}

static EMA_BETA: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
fn ema_beta_env() -> f64 {
    *EMA_BETA.get_or_init(|| {
        std::env::var("QWEN4_EMA_BETA").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&v| v >= 0.0 && v < 1.0).unwrap_or(0.65)
    })
}

static DF_FORCE_K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
fn df_force_k_env() -> Option<usize> {
    *DF_FORCE_K.get_or_init(|| {
        std::env::var("QWEN4_DF_FORCE_K").ok().and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 4 && v <= draft_cap() + 1)
    })
}

static ADAPT_COSTS: std::sync::OnceLock<(f64, f64, f64)> = std::sync::OnceLock::new();

static BRANE_HYBRID_SPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
fn brane_hybrid_spec_on() -> bool {
    *BRANE_HYBRID_SPEC.get_or_init(|| {
        std::env::var("BRANE_HYBRID_SPEC").map(|v| v != "0").unwrap_or(true)
    })
}

/// High-precision longest-suffix n-gram drafter over recent 16K window (up to k_draft=15 / k_step=16).
fn brane_ngram_propose_adaptive(seq: &[i64], base_k: usize, allow_k15: bool) -> Option<Vec<i32>> {
    let n = seq.len();
    if n < 8 || base_k == 0 { return None; }
    let pat = &seq[n - 4..n];
    let floor = n.saturating_sub(16384);
    let mut i = n - 5;
    let mut hits = 0usize;
    let mut best_start = 0usize;
    let mut best_mlen = 0usize;
    loop {
        if seq[i] == pat[0] && seq[i + 1] == pat[1] && seq[i + 2] == pat[2] && seq[i + 3] == pat[3] {
            let start = i + 4;
            if start + base_k <= n {
                hits += 1;
                let max_back = i.min(n - 4).min(12);
                let mut extra = 0usize;
                while extra < max_back && seq[i - 1 - extra] == seq[n - 5 - extra] {
                    extra += 1;
                }
                let mlen = 4 + extra;
                if mlen > best_mlen {
                    best_mlen = mlen;
                    best_start = start;
                    if best_mlen >= 12 { break; }
                }
                if hits >= 48 { break; }
            }
        }
        if i <= floor { break; }
        i -= 1;
    }
    if best_mlen >= 5 || hits >= 2 {
        let want = if allow_k15 && best_start + 15 <= n { 15 } else { base_k };
        if best_start + want <= n {
            let mut out = Vec::with_capacity(want);
            for j in 0..want { out.push(seq[best_start + j] as i32); }
            return Some(out);
        }
    }
    None
}

fn brane_ngram_propose(seq: &[i64], k: usize) -> Option<Vec<i32>> {
    brane_ngram_propose_adaptive(seq, k, false)
}

fn adaptive_k_costs() -> (f64, f64, f64) {
    *ADAPT_COSTS.get_or_init(|| {
        let f = |k: &str, d: f64| {
            std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).filter(|&v| v >= 0.0).unwrap_or(d)
        };
        (f("QWEN4_ADAPT_V1", 19.0), f("QWEN4_ADAPT_VROW", 1.15), f("QWEN4_ADAPT_DRAFT", 2.75))
    })
}

/// Env-gated maximum draft depth: QWEN4_MAX_DRAFT_K ∈ 3..=15, default 7.
/// NOTE: the shipped DFlash2 draft (RadixArk/Qwen4-35B-A3B-Dflash2, config.json
/// `block_size: 8`, <|MASK|> token 248077) can only produce 7 draft tokens; a
/// value > 7 therefore cannot produce valid drafts and is only usable after a
/// retrained 16-token-block draft model is dropped in. See AUDIT.md.
static MAX_DRAFT_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn max_draft_k_env() -> usize {
    *MAX_DRAFT_K.get_or_init(|| {
        std::env::var("QWEN4_MAX_DRAFT_K").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| (3..=15).contains(&v))
            .unwrap_or(7usize)
    })
}
fn draft_cap() -> usize {
    // Shipped draft produces at most 7 draft tokens (BLOCK=8, BLOCK-1 verify... see AUDIT.md).
    max_draft_k_env().min(7)
}
fn k_step_max() -> usize { draft_cap() + 1 }

fn adaptive_k(p: f64) -> usize {
    let costs = adaptive_k_costs();
    let c = crate::adaptive_depth::AdaptiveCosts {
        verify_one_ms: costs.0,
        verify_row_ms: costs.1,
        draft_base_ms: costs.2,
        draft_per_k_ms: 0.0,
        accept_p: p,
    };
    crate::adaptive_depth::choose_max(&c, draft_cap() as i32).k_draft.clamp(3, draft_cap() as i32) as usize
}

fn adaptive_k_discrete(p: f64) -> usize {
    let cap = draft_cap();
    let k = adaptive_k(p).clamp(3, cap);
    let grid: &[usize] = if cap > 7 { &[3, 5, 7, 11, 15] } else { &[3, 5, 7] };
    grid.iter().copied().find(|&g| g >= k).map(|g| g.min(cap)).unwrap_or(3)
}

fn adaptive_k_for_batch(p: f64, b_cnt: usize) -> usize {
    if b_cnt <= 2 {
        return adaptive_k_discrete(p);
    }
    let cap_b = batch_k_cap(b_cnt);
    if cap_b <= 2 {
        return cap_b;
    }
    let k = adaptive_k(p).clamp(2, cap_b);
    let grid: &[usize] = &[2, 3, 5, 7];
    grid.iter().copied().find(|&g| g >= k).map(|g| g.min(cap_b)).unwrap_or(cap_b)
}

static GPU_TABLES_READY: AtomicBool = AtomicBool::new(false);

fn step_chunk(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta,
    seq: &[i64], pos: usize, m: usize, do_lm: i32,
    embeds: &mut Vec<f32>, ples: &mut Vec<f32>,
) -> (Vec<i32>, [f32; 6]) {
    let mut out = vec![0i32; m];
    let mut st = [0f32; 6];
    if GPU_TABLES_READY.load(Ordering::Relaxed) {
        let prev = prev_of(seq, pos);
        let toks: Vec<i32> = seq[pos..pos + m].iter().map(|&x| x as i32).collect();
        unsafe {
            let tok_ptr = if do_lm == 0 { std::ptr::null_mut() } else { out.as_mut_ptr() };
            qwen4_persist_step_batch_gpu(
                p, toks.as_ptr(), prev[0] as i32, prev[1] as i32,
                pos as i32, m as i32, tok_ptr, st.as_mut_ptr(), do_lm,
            );
        }
        return (out, st);
    }
    fill_embeds_ples(map, open, meta, seq, pos, m, embeds, ples);
    unsafe {
        // With do_lm == 0 the argmax is never computed (btok is memset to zero),
        // so no D2H token copy is needed; passing a null token_out lets the CUDA
        // side skip the copy and just drain the stream.
        let tok_ptr = if do_lm == 0 { std::ptr::null_mut() } else { out.as_mut_ptr() };
        qwen4_persist_step_batch(p, embeds.as_ptr(), ples.as_ptr(), pos as i32, m as i32, tok_ptr, st.as_mut_ptr(), do_lm);
    }
    (out, st)
}

fn step_chunk_echo(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta,
    seq: &[i64], pos: usize, m: usize, targets: &[i32], logprobs_out: &mut [f32],
    embeds: &mut Vec<f32>, ples: &mut Vec<f32>,
) -> (Vec<i32>, [f32; 6]) {
    let mut out = vec![0i32; m];
    let mut st = [0f32; 6];
    debug_assert!(targets.len() == logprobs_out.len());
    if GPU_TABLES_READY.load(Ordering::Relaxed) {
        let prev = prev_of(seq, pos);
        let toks: Vec<i32> = seq[pos..pos + m].iter().map(|&x| x as i32).collect();
        unsafe {
            qwen4_persist_step_batch_echo_gpu(
                p, toks.as_ptr(), prev[0] as i32, prev[1] as i32,
                pos as i32, m as i32,
                targets.as_ptr(), logprobs_out.as_mut_ptr(), targets.len() as i32,
                out.as_mut_ptr(), st.as_mut_ptr(),
            );
        }
        return (out, st);
    }
    fill_embeds_ples(map, open, meta, seq, pos, m, embeds, ples);
    unsafe {
        qwen4_persist_step_batch_echo(
            p, embeds.as_ptr(), ples.as_ptr(), pos as i32, m as i32,
            targets.as_ptr(), logprobs_out.as_mut_ptr(), targets.len() as i32,
            out.as_mut_ptr(), st.as_mut_ptr(),
        );
    }
    (out, st)
}

fn is_eos(id: i64) -> bool {
    id == 248046 || id == 248044
}

#[derive(Clone, Copy)]
struct SpecCfg {
    kind: i32,
    num_spec: usize,
    tap: i32,
    lossless: bool,
    adaptive: bool,
    dflash_a4: i32,
    dflash_span: i32,
}

static MTP_FP8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MTP_A4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static MTP_SPAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PREFILL_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);
static DFLASH_A4: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);
static DFLASH_SPAN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static PREFIX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct PrefixBlob {
    eng_dev: *mut u8,
    eng_len: usize,
    df_dev: *mut u8,
    df_len: usize,
    df_host: Vec<u8>,
    mt_host: Vec<u8>,
}
unsafe impl Send for PrefixBlob {}
unsafe impl Sync for PrefixBlob {}

impl PrefixBlob {
    fn total_bytes(&self) -> usize {
        self.eng_len + self.df_len + self.df_host.len() + self.mt_host.len()
    }
}

impl Drop for PrefixBlob {
    fn drop(&mut self) {
        unsafe {
            if !self.eng_dev.is_null() {
                qwen4_pfx_dev_free(self.eng_dev);
                self.eng_dev = std::ptr::null_mut();
            }
            if !self.df_dev.is_null() {
                qwen4_pfx_dev_free(self.df_dev);
                self.df_dev = std::ptr::null_mut();
            }
        }
    }
}

struct PrefixRt {
    cache: crate::prefix_cache::PrefixCache,
    blobs: Vec<Option<PrefixBlob>>,
    salts: Vec<u64>,
}

fn salt_hash(salt: Option<&str>) -> u64 {
    let Some(s) = salt else { return 0; };
    if s.is_empty() { return 0; }
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}
static PREFIX: Mutex<Option<PrefixRt>> = Mutex::new(None);

fn prefix_budget() -> u64 {
    PREFIX_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

fn prefix_clear_requested() {
    let path = "/tmp/qwen4-prefix-clear";
    if std::fs::metadata(path).is_err() { return; }
    let _ = std::fs::remove_file(path);
    if let Ok(mut g) = PREFIX.lock() {
        if let Some(rt) = g.as_mut() {
            rt.cache.clear();
            rt.blobs.clear();
        }
    }
    unsafe { qwen4_pfx_dev_trim(); }
    eprintln!("PREFIX_CLEARED");
}

fn prefix_capture(p: *mut Persist, pos: i32, kind: i32) -> Option<PrefixBlob> {
    prefix_capture_ex(p, pos, kind, false)
}

fn prefix_capture_ex(p: *mut Persist, pos: i32, kind: i32, staged: bool) -> Option<PrefixBlob> {
    unsafe {
        let n_eng = if staged { qwen4_prefix_bytes_staged(p, pos) } else { qwen4_prefix_bytes(p, pos) };
        if n_eng == 0 || n_eng > (8usize << 30) { return None; }
        let eng_dev = qwen4_pfx_dev_alloc(n_eng);
        if eng_dev.is_null() { return None; }
        let mut blob = PrefixBlob {
            eng_dev,
            eng_len: n_eng,
            df_dev: std::ptr::null_mut(),
            df_len: 0,
            df_host: Vec::new(),
            mt_host: Vec::new(),
        };
        let rc_save = if staged {
            qwen4_prefix_save_staged_dev(p, pos, blob.eng_dev, n_eng)
        } else {
            qwen4_prefix_save_dev(p, pos, blob.eng_dev, n_eng)
        };
        if rc_save != 0 { return None; }
        let a4 = DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed) != 0;
        if kind == 2 {
            let nb = if a4 { dfa4_prefix_bytes(pos) } else { df_prefix_bytes(pos) };
            if nb > 0 {
                let n_df = nb as usize;
                if a4 {
                    let df_dev = qwen4_pfx_dev_alloc(n_df);
                    if df_dev.is_null() { return None; }
                    blob.df_dev = df_dev;
                    blob.df_len = n_df;
                    if dfa4_prefix_save_dev(blob.df_dev, pos) != 0 { return None; }
                } else {
                    let mut df_host = vec![0u8; n_df];
                    if df_prefix_save(df_host.as_mut_ptr(), pos) != 0 { return None; }
                    blob.df_host = df_host;
                }
            }
        }
        if kind == 1 {
            let nb = mtp_prefix_bytes();
            if nb > 0 {
                let mut mt_host = vec![0u8; nb as usize];
                if mtp_prefix_save(mt_host.as_mut_ptr()) != 0 { return None; }
                blob.mt_host = mt_host;
            }
        }
        Some(blob)
    }
}

fn prefix_apply(p: *mut Persist, pos: i32, blob: &PrefixBlob, kind: i32) -> i32 {
    if blob.eng_dev.is_null() || blob.eng_len == 0 { return 2; }
    unsafe {
        if qwen4_prefix_load_dev(p, pos, blob.eng_dev as *const u8, blob.eng_len) != 0 { return 3; }
        if kind == 2 {
            let a4 = DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed) != 0;
            if a4 && !blob.df_dev.is_null() && blob.df_len > 0 {
                if dfa4_prefix_load_dev(blob.df_dev as *const u8, pos) != 0 { return 4; }
            } else if !a4 && !blob.df_host.is_empty() {
                if df_prefix_load(blob.df_host.as_ptr(), pos) != 0 { return 4; }
            }
        }
        if kind == 1 && !blob.mt_host.is_empty() && mtp_prefix_load(blob.mt_host.as_ptr()) != 0 {
            return 5;
        }
    }
    0
}

fn prefix_restore(p: *mut Persist, prompt: &[i64], kind: i32, req_salt: u64) -> usize {
    prefix_clear_requested();
    let bytes = prefix_budget();
    if bytes == 0 || prompt.len() < 2 { return 0; }
    let mut guard = PREFIX.lock().unwrap();
    let rt = guard.get_or_insert_with(|| PrefixRt {
        cache: crate::prefix_cache::PrefixCache::new(bytes),
        blobs: Vec::new(),
        salts: Vec::new(),
    });
    let Some(hit) = rt.cache.lookup_longest(prompt) else { return 0; };
    if hit.matched_len == 0 || hit.matched_len >= prompt.len() { return 0; }
    if rt.salts.get(hit.slot_id).copied().unwrap_or(0) != req_salt { return 0; }
    let Some(blob) = rt.blobs.get(hit.slot_id).and_then(|b| b.as_ref()) else { return 0; };
    let matched = hit.matched_len;
    let t_load = Instant::now();
    let rc = prefix_apply(p, matched as i32, blob, kind);
    if rc != 0 {
        eprintln!("PREFIX_LOAD_FAIL {rc} tokens {matched}");
        unsafe { qwen4_persist_reset(p); }
        if kind == 1 { unsafe { mtp_reset_cache() }; }
        return 0;
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    eprintln!("PREFIX_LOAD tokens {matched} bytes {} ms {:.1}", blob.total_bytes(), load_ms);
    matched
}

fn prefix_store(p: *mut Persist, tokens: &[i64], kind: i32, req_salt: u64) {
    prefix_store_ex(p, tokens, kind, req_salt, false);
}

fn prefix_store_staged(p: *mut Persist, tokens: &[i64], kind: i32, req_salt: u64) {
    prefix_store_ex(p, tokens, kind, req_salt, true);
}

fn prefix_store_ex(p: *mut Persist, tokens: &[i64], kind: i32, req_salt: u64, staged: bool) {
    let bytes = prefix_budget();
    let max_save_toks: usize = std::env::var("BRANE_PREFIX_MAX_SAVE_TOKENS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(135168);
    if bytes == 0 || tokens.len() < 512 || tokens.len() > max_save_toks || tokens.len() % 16 != 0 { return; }
    let t_save = Instant::now();
    let meta = crate::prefix_cache::SlotMeta {
        pos: tokens.len(),
        idx_k: 0u64,
        idx_raw: 0u64,
        multi_keep: 0u64,
        last_token: tokens[tokens.len() - 1],
    };
    let plan = {
        let mut guard = PREFIX.lock().unwrap();
        let rt = guard.get_or_insert_with(|| PrefixRt {
            cache: crate::prefix_cache::PrefixCache::new(bytes),
            blobs: Vec::new(),
            salts: Vec::new(),
        });
        let plan = rt.cache.insert(tokens, meta);
        if !plan.inserted {
            eprintln!("PREFIX_SKIP tokens {} est_bytes {}", tokens.len(), plan.bytes);
            return;
        }
        // Evict old blobs BEFORE cudaMallocAsync in prefix_capture so the
        // stream-ordered mempool reuses their VRAM without OS compaction stalls.
        for id in &plan.evict_slots {
            if *id < rt.blobs.len() { rt.blobs[*id] = None; }
            if *id < rt.salts.len() { rt.salts[*id] = 0; }
        }
        while rt.blobs.len() <= plan.slot_id { rt.blobs.push(None); }
        while rt.salts.len() <= plan.slot_id { rt.salts.push(0); }
        rt.blobs[plan.slot_id] = None;
        rt.salts[plan.slot_id] = 0;
        plan
    };
    let Some(blob) = prefix_capture_ex(p, tokens.len() as i32, kind, staged) else {
        eprintln!("PREFIX_SAVE_FAIL tokens {}", tokens.len());
        return;
    };
    let blob_bytes = blob.total_bytes();
    let mut guard = PREFIX.lock().unwrap();
    if let Some(rt) = guard.as_mut() {
        while rt.blobs.len() <= plan.slot_id { rt.blobs.push(None); }
        while rt.salts.len() <= plan.slot_id { rt.salts.push(0); }
        rt.blobs[plan.slot_id] = Some(blob);
        rt.salts[plan.slot_id] = req_salt;
    }
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    eprintln!("PREFIX_SAVE tokens {} bytes {} slot {} ms {:.1}", tokens.len(), blob_bytes, plan.slot_id, save_ms);
}

fn set_mtp_fp8(on: bool) {
    MTP_FP8.store(on, std::sync::atomic::Ordering::Relaxed);
}
fn set_mtp_a4(on: bool) {
    MTP_A4.store(on, std::sync::atomic::Ordering::Relaxed);
}
fn set_mtp_span(on: bool) {
    MTP_SPAN.store(on, std::sync::atomic::Ordering::Relaxed);
}
fn set_prefill_chunk(n: usize) {
    PREFILL_CHUNK.store(n.clamp(1, 8192), std::sync::atomic::Ordering::Relaxed);
}

fn spec_off() -> SpecCfg {
    SpecCfg { kind: 0, num_spec: 3, tap: 1, lossless: true, adaptive: false, dflash_a4: 1, dflash_span: 0 }
}

fn dflash_mode_id(name: &str) -> i32 {
    match name {
        "bf16" => 0,
        "a4-head" => 1,
        "a4-all" => 2,
        "fp8-body" => 3,
        other => panic!("--dflash-mode {other}"),
    }
}

fn tap_id(name: &str) -> i32 {
    match name {
        "mean4" | "mean4_post" => 4,
        "mean4_pre" => 5,
        "next_attn" => 1,
        "attn_in" => 2,
        "mlp_in" => 3,
        other => panic!("--dflash-tap {other}"),
    }
}

fn tap_name(id: i32) -> &'static str {
    match id {
        4 => "mean4_post",
        5 => "mean4_pre",
        1 => "next_attn",
        2 => "attn_in",
        3 => "mlp_in",
        0 => "mean4",
        _ => "off",
    }
}

fn spec_name(kind: i32) -> &'static str {
    match kind {
        1 => "mtp",
        2 => "dflash2",
        3 => "ngram",
        _ => "off",
    }
}

struct Completion {
    generated: Vec<i64>,
    ttft: f64,
    total: f64,
    stages: [f32; 6],
    steps: f32,
    rounds: u32,
    al_sum: u32,
    drafted: u32,
    accepted: u32,
    drafts: Vec<i32>,
    m8: [f32; 6],
    m8n: f32,
    round_n: u32,
    round_target: f64,
    round_draft: f64,
    round_extend: f64,
    round_restore: f64,
    round_total: f64,
    prefix_cached: u32,
}

fn read_at(path: &str, offset: u64, n: usize) -> Vec<u8> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let mut buf = vec![0u8; n];
    f.read_exact_at(&mut buf, offset).unwrap_or_else(|e| panic!("read {path}: {e}"));
    buf
}

fn mtp_tensor_id(name: &str) -> Option<i32> {
    Some(match name {
        "mtp.pre_fc_norm_embedding.weight" => 0,
        "mtp.pre_fc_norm_hidden.weight" => 1,
        "mtp.fc_embedding.weight" => 2,
        "mtp.fc_hidden.weight" => 3,
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight" => 4,
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight" => 5,
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight" => 6,
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight" => 7,
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight" => 8,
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight" => 9,
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight" => 10,
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight" => 11,
        "mtp.hyper_connection_mixer.hc_norm.weight" => 12,
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight" => 13,
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight" => 14,
        "mtp.layers.0.self_attn.q_proj.weight" => 15,
        "mtp.layers.0.self_attn.k_proj.weight" => 16,
        "mtp.layers.0.self_attn.v_proj.weight" => 17,
        "mtp.layers.0.self_attn.o_proj.weight" => 18,
        "mtp.layers.0.self_attn.q_norm.weight" => 19,
        "mtp.layers.0.self_attn.k_norm.weight" => 20,
        "mtp.layers.0.mlp.gate.weight" => 21,
        "mtp.layers.0.mlp.experts.gate_up_proj" => 22,
        "mtp.layers.0.mlp.experts.down_proj" => 23,
        "mtp.layers.0.mlp.shared_expert_gate.weight" => 24,
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight" => 25,
        "mtp.layers.0.mlp.shared_expert.up_proj.weight" => 26,
        "mtp.layers.0.mlp.shared_expert.down_proj.weight" => 27,
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight" => 28,
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight" => 29,
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight" => 30,
        _ => return None,
    })
}

fn load_mtp_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let t0 = Instant::now();
        let rc = unsafe { mtp_init() };
        if rc != 0 { panic!("mtp_init {rc}"); }
        unsafe { mtp_set_streaming(1); mtp_set_acc64(0); }
        let man = std::fs::read_to_string("/home/tt/src/qwen4-rs-mtp/manifest.tsv").unwrap();
        let mut nup = 0;
        for line in man.lines() {
            if line.is_empty() { continue; }
            let p: Vec<&str> = line.split('\t').collect();
            if p.len() != 8 { panic!("bad mtp manifest"); }
            let Some(id) = mtp_tensor_id(p[0]) else { continue; };
            let offset: u64 = p[1].parse().unwrap();
            let nbytes: usize = p[2].parse().unwrap();
            let raw = read_at(p[7], offset, nbytes);
            let rc = unsafe { mtp_upload_bf16(id, raw.as_ptr(), nbytes / 2) };
            if rc != 0 { panic!("mtp upload {id} rc {rc}"); }
            nup += 1;
        }
        if nup != 31 { panic!("mtp tensors {nup}"); }
        eprintln!("MTP_LOAD_S {:.3} tensors {nup}", t0.elapsed().as_secs_f64());
    });
}

fn load_dflash_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let t0 = Instant::now();
        let a4 = DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed);
        let span = DFLASH_SPAN.load(std::sync::atomic::Ordering::Relaxed);
        if a4 != 0 {
            let rc = unsafe { dfa4_set_span(span) };
            if rc != 0 { panic!("dfa4_set_span {rc}"); }
            let rc = unsafe { dfa4_set_layer_a4(if a4 == 2 { 1 } else { 0 }) };
            if rc != 0 { panic!("dfa4_set_layer_a4 {rc}"); }
            let rc = unsafe { dfa4_set_layer_fp8(if a4 == 3 { 1 } else { 0 }) };
            if rc != 0 { panic!("dfa4_set_layer_fp8 {rc}"); }
        }
        eprintln!("DFLASH_MODE a4 {a4} span {span}");
        let man_path = std::env::var("BRANE_DFLASH_MANIFEST").unwrap_or_else(|_| "/home/tt/src/qwen4-rs-mtp/dflash2_manifest.tsv".to_string());
        let man = std::fs::read_to_string(&man_path).unwrap_or_else(|e| panic!("dflash2 manifest {man_path}: {e}"));
        let mut nup = 0;
        for line in man.lines().skip(1) {
            if line.is_empty() { continue; }
            let p: Vec<&str> = line.split('\t').collect();
            if p.len() < 7 { panic!("bad dflash manifest"); }
            let id: i32 = p[0].parse().unwrap();
            let rows: i32 = p[1].parse().unwrap();
            let cols: i32 = p[2].parse().unwrap();
            let offset: u64 = p[4].parse().unwrap();
            let nbytes: usize = p[5].parse().unwrap();
            if nbytes != rows as usize * cols as usize * 2 {
                panic!("dflash {} size", p[6]);
            }
            let raw = read_at(p[3], offset, nbytes);
            let rc = if a4 != 0 {
                unsafe { dfa4_upload(id, raw.as_ptr(), rows, cols) }
            } else {
                unsafe { df_upload(id, raw.as_ptr(), rows, cols) }
            };
            if rc != 0 { panic!("df_upload {id} rc {rc}"); }
            nup += 1;
        }
        if a4 != 0 {
            let rc = unsafe { dfa4_finalize_fusion() };
            if rc != 0 { panic!("dfa4_finalize_fusion {rc}"); }
        }
        eprintln!("DFLASH_LOAD_S {:.3} tensors {nup}", t0.elapsed().as_secs_f64());
    });
}

fn prepare_draft(spec: SpecCfg) {
    DFLASH_A4.store(spec.dflash_a4, std::sync::atomic::Ordering::Relaxed);
    DFLASH_SPAN.store(spec.dflash_span, std::sync::atomic::Ordering::Relaxed);
    if spec.kind == 1 { load_mtp_once(); }
    if spec.kind == 1 || MTP_FP8.load(std::sync::atomic::Ordering::Relaxed) {
        let rc = unsafe { mtp_enable_fp8() };
        eprintln!("MTP_FP8 rc {rc}");
    }
    unsafe { qwen4_mtp_a4_set(if spec.kind == 1 && MTP_A4.load(std::sync::atomic::Ordering::Relaxed) { 1 } else { 0 }, if MTP_SPAN.load(std::sync::atomic::Ordering::Relaxed) { 1 } else { 0 }); }

    if spec.kind == 2 { load_dflash_once(); }
}

fn verify_greedy(draft: &[i32], argmax: &[i32]) -> Vec<i32> {
    let mut out = Vec::new();
    let k = draft.len();
    for i in 0..k {
        if i >= argmax.len() { return out; }
        if draft[i] == argmax[i] {
            out.push(draft[i]);
            if is_eos(draft[i] as i64) { return out; }
        } else {
            out.push(argmax[i]);
            return out;
        }
    }
    if out.len() == k && k < argmax.len() { out.push(argmax[k]); }
    out
}

fn verify_sample(p: *mut Persist, draft: &[i32], m: usize, sampler: &mut crate::serve::Sampler) -> Vec<i32> {
    let v = 248320usize;
    let mut logits = vec![0f32; m * v];
    unsafe { qwen4_persist_logits(p, logits.as_mut_ptr(), logits.len() as i32); }
    let mut out = Vec::new();
    let k = draft.len();
    for i in 0..k {
        if i >= m { return out; }
        let row = &logits[i * v..(i + 1) * v];
        let (idx, scores) = sampler.filtered(row);
        let prob = crate::serve::Sampler::prob_of(&idx, &scores, draft[i] as usize);
        let u = sampler.unit();
        if u < f64::from(prob) {
            out.push(draft[i]);
            if is_eos(draft[i] as i64) { return out; }
        } else {
            out.push(sampler.draw_except(&idx, &scores, draft[i] as usize) as i32);
            return out;
        }
    }
    if out.len() == k && k < m {
        let row = &logits[k * v..(k + 1) * v];
        out.push(sampler.sample(row) as i32);
    }
    out
}

fn verify_sample_slice(logits: &[f32], draft: &[i32], m: usize, sampler: &mut crate::serve::Sampler) -> Vec<i32> {
    let v = 248320usize;
    let mut out = Vec::new();
    let k = draft.len();
    for i in 0..k {
        if i >= m { return out; }
        let row = &logits[i * v..(i + 1) * v];
        let (idx, scores) = sampler.filtered(row);
        let prob = crate::serve::Sampler::prob_of(&idx, &scores, draft[i] as usize);
        let u = sampler.unit();
        if u < f64::from(prob) {
            out.push(draft[i]);
            if is_eos(draft[i] as i64) { return out; }
        } else {
            out.push(sampler.draw_except(&idx, &scores, draft[i] as usize) as i32);
            return out;
        }
    }
    if out.len() == k && k < m {
        let row = &logits[k * v..(k + 1) * v];
        out.push(sampler.sample(row) as i32);
    }
    out
}

fn verify_sample_topk_slice(
    top_ids: &[i32], top_vals: &[f32], draft: &[i32], m: usize, sampler: &mut crate::serve::Sampler,
) -> Vec<i32> {
    let mut out = Vec::new();
    let k = draft.len();
    for i in 0..k {
        if i >= m { return out; }
        let row_ids = &top_ids[i * 128..(i + 1) * 128];
        let row_vals = &top_vals[i * 128..(i + 1) * 128];
        let (idx, scores) = sampler.filtered_sparse(row_ids, row_vals);
        let prob = crate::serve::Sampler::prob_of(&idx, &scores, draft[i] as usize);
        let u = sampler.unit();
        if u < f64::from(prob) {
            out.push(draft[i]);
            if is_eos(draft[i] as i64) { return out; }
        } else {
            out.push(sampler.draw_except(&idx, &scores, draft[i] as usize) as i32);
            return out;
        }
    }
    if out.len() == k && k < m {
        let row_ids = &top_ids[k * 128..(k + 1) * 128];
        let row_vals = &top_vals[k * 128..(k + 1) * 128];
        out.push(sampler.sample_sparse(row_ids, row_vals) as i32);
    }
    out
}

fn sampled_or_argmax(p: *mut Persist, arg: i32, temperature: f32, sampler: &mut crate::serve::Sampler) -> i64 {
    if temperature <= 0.0 { return arg as i64; }
    let mut logits = vec![0f32; 248320];
    unsafe { qwen4_persist_logits(p, logits.as_mut_ptr(), logits.len() as i32); }
    sampler.sample(&logits) as i64
}

fn ensure_mtp_embed(map: &HashMap<String, Loc>, open: &mut HashMap<String, File>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let loc = must(map, "model.language_model.embed_tokens.weight");
        let raw = read_span(&loc.path, loc.off, loc.len as usize, open);
        let rows = (raw.len() / 4096) as i32;
        let rc = unsafe { mtp_set_embed_bf16(raw.as_ptr(), rows, 2048) };
        if rc != 0 { panic!("mtp embed {rc}"); }
        eprintln!("MTP_EMBED rows {rows}");
    });
}

fn mtp_drafts(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, token: i64, pos: i32, n: usize,
) -> (Vec<i32>, i32) {
    ensure_mtp_embed(map, open);
    let cache_before = unsafe { mtp_cache_len() };
    if n == 0 { return (Vec::new(), cache_before); }
    let mut toks = vec![0i32; n];
    let rc = unsafe { mtp_draft_chain(p, qwen4_multi_dev(p), token as i32, pos, n as i32, toks.as_mut_ptr()) };
    if rc != 0 {
        eprintln!("mtp_draft_chain {rc}");
        return (Vec::new(), cache_before);
    }
    (toks, cache_before)
}

fn dflash_extend(p: *mut Persist, pos0: usize, n: usize) {
    if n == 0 { return; }
    if DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        let dst = unsafe { dfa4_ctx_dev() };
        if dst.is_null() { panic!("dfa4_ctx_dev null"); }
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(64);
            unsafe { qwen4_gather_taps_dev(p, (pos0 + off) as i32, chunk as i32, dst); }
            let rc = unsafe { dfa4_extend_dev(chunk as i32, (pos0 + off) as i32) };
            if rc != 0 { eprintln!("dfa4_extend_dev {rc} pos {} n {chunk}", pos0 + off); }
            off += chunk;
        }
        return;
    }
    let mut ctx = vec![0f32; n * 5 * 2048];
    unsafe { qwen4_copy_taps(p, pos0 as i32, n as i32, ctx.as_mut_ptr()); }
    let rc = unsafe { df_extend(ctx.as_ptr(), n as i32, pos0 as i32) };
    if rc != 0 { eprintln!("df_extend {rc} pos {pos0} n {n}"); }
}

fn dflash_drafts(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, token: i64, pos: usize, k: usize,
) -> Vec<i32> {
    if pos == 0 { return Vec::new(); }
    let emb_a = embed_row(map, open, token);
    let emb_m = embed_row(map, open, 248077);
    let mut tok = [0i32; 7];
    let rc = if DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        unsafe { dfa4_draft(pos as i32, token as i32, emb_a.as_ptr(), emb_m.as_ptr(), tok.as_mut_ptr()) }
    } else {
        unsafe { df_draft(pos as i32, token as i32, emb_a.as_ptr(), emb_m.as_ptr(), tok.as_mut_ptr()) }
    };
    if rc != 0 {
        eprintln!("df_draft {rc}");
        return Vec::new();
    }
    let n = k.clamp(3, draft_cap());
    tok[..n].to_vec()
}

static REPEAT_GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
fn repeat_guard_enabled() -> bool {
    *REPEAT_GUARD.get_or_init(|| {
        std::env::var("QWEN4_REPEAT_GUARD").map(|v| v != "0").unwrap_or(true)
    })
}

fn emit_token(
    generated: &mut Vec<i64>, id: i64, max_tokens: usize, stops: &[String], tok: &Tokenizer,
    ignore_eos: bool, on_token: &mut dyn FnMut(i64) -> bool,
) -> bool {
    generated.push(id);
    if on_token(id) { return true; }
    if (!ignore_eos && is_eos(id)) || generated.len() >= max_tokens { return true; }
    if !ignore_eos && repeat_guard_enabled() && crate::serve::detect_repetition_loop(generated) { return true; }
    if stops.is_empty() { return false; }
    let text = tok.decode(&generated.iter().map(|&x| x as u32).collect::<Vec<_>>());
    stops.iter().any(|s| !s.is_empty() && text.contains(s))
}

fn add_stage(stages: &mut [f32; 6], st: [f32; 6]) {
    for i in 0..6 { stages[i] += st[i]; }
}

fn complete(
    p: *mut Persist, map: &HashMap<String, Loc>, meta: &PleMeta, prompt: &[i64], max_tokens: usize,
    temperature: f32, top_k: usize, top_p: f32, seed: u64, stops: &[String], tok: &Tokenizer, spec: SpecCfg,
    on_token: &mut dyn FnMut(i64) -> bool,
) -> Completion {
    complete_ex(p, map, meta, prompt, max_tokens, temperature, top_k, top_p, seed, stops, tok, spec, false, 0, None, on_token)
}

fn complete_ex(
    p: *mut Persist, map: &HashMap<String, Loc>, meta: &PleMeta, prompt: &[i64], max_tokens: usize,
    temperature: f32, top_k: usize, top_p: f32, seed: u64, stops: &[String], tok: &Tokenizer, spec: SpecCfg,
    ignore_eos: bool, req_salt: u64, mut echo_out: Option<&mut Vec<Option<f32>>>,
    on_token: &mut dyn FnMut(i64) -> bool,
) -> Completion {
    let echo_mode = echo_out.is_some();
    unsafe { qwen4_persist_reset(p); }
    unsafe { qwen4_set_tap(p, if spec.kind == 2 { spec.tap } else { -1 }); }
    if spec.kind == 1 { unsafe { mtp_reset_cache() }; }
    let mut open = HashMap::new();
    let prompt_len = prompt.len();
    let mut seq = prompt.to_vec();
    let mut generated: Vec<i64> = Vec::new();
    let mut stages = [0f32; 6];
    let mut steps = 0f32;
    let mut rounds = 0u32;
    let mut al_sum = 0u32;
    let mut drafted_n = 0u32;
    let mut accepted_n = 0u32;
    let mut drafts_log = Vec::new();
    let mut m8 = [0f32; 6];
    let mut m8n = 0f32;
    let mut round_n = 0u32;
    let mut round_target = 0f64;
    let mut round_draft = 0f64;
    let mut round_extend = 0f64;
    let mut round_restore = 0f64;
    let mut round_total = 0f64;
    let chunk = chunk_limit();
    let t0 = Instant::now();
    let pfx_grid = chunk.min(64);
    let mut prefix_cached = if echo_mode { 0u32 } else { prefix_restore(p, prompt, spec.kind, req_salt) as u32 };
    if prefix_cached != 0 && (prefix_cached as usize) % pfx_grid != 0 {
        unsafe { qwen4_persist_reset(p); }
        if spec.kind == 1 { unsafe { mtp_reset_cache() }; }
        prefix_cached = 0;
    }
    // Resume only on the prefill cache grid (1024) when prefix cache is active.
    let boundary = if prefix_budget() > 0 && prompt_len > pfx_grid {
        ((prompt_len - 1) / pfx_grid) * pfx_grid
    } else {
        0
    };
    let df_keep_start = if boundary > 0 && prefix_budget() > 0 {
        boundary.saturating_sub(2048).min(prompt_len.saturating_sub(2048))
    } else {
        prompt_len.saturating_sub(2048)
    };
    let mut t = prefix_cached as usize;
    let mut df_from = t.max(df_keep_start);
    let mut last_outs = Vec::new();
    let mut embeds = Vec::new();
    let mut ples = Vec::new();
    while t < prompt_len {
        let limit = if boundary > t { boundary } else { prompt_len };
        while t < limit {
            let m = (limit - t).min(chunk);
            let need_df = spec.kind == 2 && (t + m > df_keep_start);
            unsafe { qwen4_set_tap(p, if spec.kind == 0 || (spec.kind == 2 && !need_df) { -1 } else { spec.tap }); }
            let last = t + m == prompt_len;
            let do_lm = if spec.kind == 1 {
                if last { 4 } else { 3 }
            } else if last { 1 } else { 0 };
            let (outs, st) = if echo_mode {
                let avail = prompt_len - (t + 1);
                let n_tgt = m.min(avail);
                let targets: Vec<i32> = seq[t + 1..t + 1 + n_tgt].iter().map(|&x| x as i32).collect();
                let mut lps = vec![0f32; n_tgt];
                let (outs, st) = step_chunk_echo(p, map, &mut open, meta, &seq, t, m, &targets, &mut lps, &mut embeds, &mut ples);
                if let Some(lps_out) = echo_out.as_deref_mut() {
                    for (i, &v) in lps.iter().enumerate() {
                        lps_out[t + 1 + i] = Some(v);
                    }
                }
                (outs, st)
            } else {
                step_chunk(p, map, &mut open, meta, &seq, t, m, do_lm, &mut embeds, &mut ples)
            };
            add_stage(&mut stages, st);
            steps += m as f32;
            if spec.kind == 1 && !echo_mode {
                let mut multi = vec![0f32; m * 8192];
                unsafe { qwen4_copy_multi_n(p, multi.as_mut_ptr(), m as i32); }
                let mut n_kv = 0usize;
                for i in 0..m {
                    if t + i + 1 < prompt_len { n_kv = i + 1; }
                }
                if n_kv > 0 {
                    let mut emb = vec![0f32; n_kv * 2048];
                    for i in 0..n_kv {
                        let row = embed_row(map, &mut open, seq[t + i + 1]);
                        emb[i * 2048..(i + 1) * 2048].copy_from_slice(&row);
                    }
                    let rc = unsafe { mtp_prefill_kv_batch(multi.as_ptr(), emb.as_ptr(), t as i32, n_kv as i32) };
                    if rc != 0 {
                        eprintln!("mtp kv batch {rc} pos {t} n {n_kv}");
                    }
                }
            }
            t += m;
            last_outs = outs;
        }
        if boundary > 0 && t == boundary {
            if spec.kind == 2 && boundary > df_from {
                dflash_extend(p, df_from, boundary - df_from);
                df_from = boundary;
            }
            if boundary % 64 == 0 { prefix_store(p, &seq[..boundary], spec.kind, req_salt); }
        }
    }
    unsafe { qwen4_set_tap(p, if spec.kind == 0 { -1 } else { spec.tap }); }
    if spec.kind == 2 && prompt_len > df_from { dflash_extend(p, df_from, prompt_len - df_from); }
    let ttft = t0.elapsed().as_secs_f64();
    let blank = Completion { generated, ttft, total: ttft, stages, steps, rounds, al_sum, drafted: drafted_n, accepted: accepted_n, drafts: drafts_log, m8, m8n, round_n, round_target, round_draft, round_extend, round_restore, round_total, prefix_cached };
    if prompt_len == 0 || last_outs.is_empty() { return blank; }
    let mut generated = blank.generated;
    let mut drafts_log = blank.drafts;
    let mut stages = blank.stages;
    let mut steps = blank.steps;
    let mut rounds = blank.rounds;
    let mut al_sum = blank.al_sum;
    let mut drafted_n = blank.drafted;
    let mut accepted_n = blank.accepted;
    let mut m8 = blank.m8;
    let mut m8n = blank.m8n;
    let mut round_n = blank.round_n;
    let mut round_target = blank.round_target;
    let mut round_draft = blank.round_draft;
    let mut round_extend = blank.round_extend;
    let mut round_restore = blank.round_restore;
    let mut round_total = blank.round_total;
    let mut drafter = if spec.kind == 3 {
        let mut d = crate::ngram_draft::NgramDrafter::new();
        d.ingest(&seq);
        Some(d)
    } else {
        None
    };
    let mut next = last_outs[last_outs.len() - 1] as i64;
    let mut sampler = crate::serve::Sampler::new(temperature, top_k, top_p, seed);
    let mut ema = crate::adaptive_depth::EmaAccept::new(0.68, 0.8);
    let hybrid_on = brane_hybrid_spec_on();
    let mut ngram_cooldown: usize = 0;
    let mut hybrid_ngram_rounds: usize = 0;
    let mut hybrid_ngram_acc: usize = 0;
    if temperature > 0.0 {
        let mut logits = vec![0f32; 248320];
        unsafe { qwen4_persist_logits(p, logits.as_mut_ptr(), logits.len() as i32); }
        next = sampler.sample(&logits) as i64;
    }
    let use_spec = spec.kind != 0;
    loop {
        if std::env::var("QWEN4_TOP3").ok().as_deref() == Some("1") && generated.len() == 5 {
            let mut logits = vec![0f32; 248320];
            unsafe { qwen4_persist_logits(p, logits.as_mut_ptr(), logits.len() as i32); }
            let mut best = [(-1.0e30f32, -1i32); 3];
            for (i, &v) in logits.iter().enumerate() {
                if v > best[2].0 {
                    best[2] = (v, i as i32);
                    if best[2].0 > best[1].0 { best.swap(1, 2); }
                    if best[1].0 > best[0].0 { best.swap(0, 1); }
                }
            }
            eprintln!(
                "TOP3 {} {:.6} {} {:.6} {} {:.6} margin {:.6}",
                best[0].1, best[0].0, best[1].1, best[1].0, best[2].1, best[2].0, best[0].0 - best[1].0
            );
        }
        if emit_token(&mut generated, next, max_tokens, stops, tok, ignore_eos, on_token) { break; }
        if !use_spec {
            seq.push(next);
            let pos = seq.len() - 1;
            let (outs, st) = step_chunk(p, map, &mut open, meta, &seq, pos, 1, 1, &mut embeds, &mut ples);
            add_stage(&mut stages, st);
            steps += 1.0;
            next = outs[0] as i64;
            if temperature > 0.0 {
                let mut logits = vec![0f32; 248320];
                unsafe { qwen4_persist_logits(p, logits.as_mut_ptr(), logits.len() as i32); }
                next = sampler.sample(&logits) as i64;
            }
            continue;
        }
        let wall = Instant::now();
        let pos = seq.len();
        if pos + k_step_max() >= SLOT0_MAX_SEQ {
            seq.push(next);
            let tt = Instant::now();
            let (outs, st) = step_chunk(p, map, &mut open, meta, &seq, pos, 1, 1, &mut embeds, &mut ples);
            let target_ms = tt.elapsed().as_secs_f64() * 1000.0;
            add_stage(&mut stages, st);
            steps += 1.0;
            next = sampled_or_argmax(p, outs[0], temperature, &mut sampler);
            if spec.kind == 2 {
                round_n += 1;
                round_target += target_ms;
                round_total += wall.elapsed().as_secs_f64() * 1000.0;
            }
            continue;
        }
        seq.push(next);
        let td = Instant::now();
        let (drafts, cache_before) = if spec.kind == 1 {
            mtp_drafts(p, map, &mut open, next, pos as i32, spec.num_spec)
        } else if spec.kind == 3 {
            let d = drafter.as_mut().unwrap();
            if d.tokens().len() < seq.len() { d.append(&seq[d.tokens().len()..]); }
            let drafts = d.propose(7).map(|pr| pr.tokens.iter().map(|&t| t as i32).collect()).unwrap_or_default();
            (drafts, 0)
        } else {
            let k_want = if spec.adaptive { adaptive_k(ema.p) } else { draft_cap() };
            let ng = if hybrid_on && ngram_cooldown == 0 { brane_ngram_propose(&seq, k_want) } else { None };
            if let Some(ng_drafts) = ng {
                (ng_drafts, 999)
            } else {
                if ngram_cooldown > 0 { ngram_cooldown -= 1; }
                (dflash_drafts(p, map, &mut open, next, pos, k_want), 0)
            }
        };
        let draft_ms = td.elapsed().as_secs_f64() * 1000.0;
        if drafts_log.is_empty() { drafts_log = drafts.clone(); }
        if drafts.is_empty() {
            let tt = Instant::now();
            let (outs, st) = step_chunk(p, map, &mut open, meta, &seq, pos, 1, 1, &mut embeds, &mut ples);
            let target_ms = tt.elapsed().as_secs_f64() * 1000.0;
            add_stage(&mut stages, st);
            steps += 1.0;
            next = sampled_or_argmax(p, outs[0], temperature, &mut sampler);
            if spec.kind == 2 {
                round_n += 1;
                round_target += target_ms;
                round_draft += draft_ms;
                round_total += wall.elapsed().as_secs_f64() * 1000.0;
            }
            if spec.kind == 3 {
                rounds += 1;
                al_sum += 1;
            }
            continue;
        }
        let m = 1 + drafts.len();
        for d in &drafts { seq.push(*d as i64); }
        unsafe { qwen4_set_save_snaps(p, 1); }
        let tt = Instant::now();
        let (outs, st) = step_chunk(p, map, &mut open, meta, &seq, pos, m, 2, &mut embeds, &mut ples);
        let target_ms = tt.elapsed().as_secs_f64() * 1000.0;
        unsafe { qwen4_set_save_snaps(p, 0); }
        if m >= 8 {
            add_stage(&mut m8, st);
            m8n += 1.0;
        }
        let verified = if temperature > 0.0 {
            verify_sample(p, &drafts, m, &mut sampler)
        } else {
            verify_greedy(&drafts, &outs)
        };
        let mut commit = vec![next];
        commit.extend(verified.into_iter().map(|x| x as i64));
        let pending = commit.pop().unwrap();
        let acc = commit.len();
        unsafe { qwen4_keep_multi(p, (acc - 1) as i32); }
        let tr = Instant::now();
        unsafe { qwen4_commit_spec(p, acc as i32, (pos + acc) as i32, m as i32); }
        let restore_ms = tr.elapsed().as_secs_f64() * 1000.0;
        if spec.kind == 1 {
            unsafe { mtp_cache_set(cache_before + (acc as i32 - 1)); }
        }
        let te = Instant::now();
        if spec.kind == 2 {
            dflash_extend(p, pos, acc);
        }
        let extend_ms = te.elapsed().as_secs_f64() * 1000.0;
        if spec.kind == 1 || spec.kind == 2 {
            round_n += 1;
            round_target += target_ms;
            round_draft += draft_ms;
            round_extend += extend_ms;
            round_restore += restore_ms;
            round_total += wall.elapsed().as_secs_f64() * 1000.0;
        }
        seq.truncate(pos);
        seq.extend_from_slice(&commit);
        add_stage(&mut stages, st);
        steps += m as f32;
        rounds += 1;
        let mut got = 1u32;
        let mut halted = false;
        for tok_id in commit.iter().skip(1) {
            got += 1;
            if emit_token(&mut generated, *tok_id, max_tokens, stops, tok, ignore_eos, on_token) {
                halted = true;
                break;
            }
        }
        al_sum += got;
        drafted_n += drafts.len() as u32;
        accepted_n += got.saturating_sub(1);
        if cache_before == 999 {
            hybrid_ngram_rounds += 1;
            hybrid_ngram_acc += got as usize;
            if got <= 1 { ngram_cooldown = 2; }
        }
        if spec.adaptive && spec.kind == 2 { ema.observe(got.saturating_sub(1), drafts.len() as u32); }
        next = pending;
        if halted { break; }
    }
    if hybrid_ngram_rounds > 0 {
        eprintln!("BRANE_HYBRID_SPEC ngram_rounds={}/{} ngram_al={:.2}", hybrid_ngram_rounds, rounds, hybrid_ngram_acc as f64 / hybrid_ngram_rounds as f64);
    }
    let total = t0.elapsed().as_secs_f64();
    Completion { generated, ttft, total, stages, steps, rounds, al_sum, drafted: drafted_n, accepted: accepted_n, drafts: drafts_log, m8, m8n, round_n, round_target, round_draft, round_extend, round_restore, round_total, prefix_cached }
}

fn log_stages(done: &Completion, prompt_len: usize) {
    let s = done.stages;
    let tok = (prompt_len as f32).max(1.0);
    eprintln!(
        "STAGE_MS gdn {:.3} qsa {:.3} moe {:.3} hc {:.3} ple {:.3} lm {:.3} steps {:.0} prompt {}",
        s[0], s[1], s[2], s[3], s[4], s[5], done.steps, prompt_len
    );
    eprintln!(
        "STAGE_PER_TOK gdn {:.4} qsa {:.4} moe {:.4} hc {:.4} ple {:.4} lm {:.4}",
        s[0] / tok, s[1] / tok, s[2] / tok, s[3] / tok, s[4] / tok, s[5] / tok
    );
}

fn log_df(done: &Completion) {
    if done.round_n == 0 { return; }
    let n = done.round_n as f64;
    let al = if done.rounds > 0 { done.al_sum as f64 / done.rounds as f64 } else { 0.0 };
    eprintln!(
        "MTP_MS draft {:.3} target {:.3} round {:.3} rounds {} al {:.3}",
        done.round_draft / n, done.round_target / n, done.round_total / n, done.rounds, al
    );
    eprintln!(
        "DF_MS mode {} span {} draft {:.3} extend {:.3} round {:.3} rounds {} al {:.3}",
        DFLASH_A4.load(std::sync::atomic::Ordering::Relaxed),
        DFLASH_SPAN.load(std::sync::atomic::Ordering::Relaxed),
        done.round_draft / n, done.round_extend / n, done.round_total / n, done.rounds, al
    );
}

fn print_done(tag: &str, prompt: &Prompt, done: &Completion, tok: &Tokenizer) {
    log_df(done);
    let generated = &done.generated;
    let stages = done.stages;
    let steps = done.steps;
    let total = done.total;
    let ttft = done.ttft;
    let decode_s = (total - ttft).max(0.0);
    let n = generated.len();
    let decode_tps = if n > 1 { (n - 1) as f64 / decode_s } else { 1.0 / total };
    let e2e = n as f64 / total;
    let mut matched = 0usize;
    let mut mismatch = -1i32;
    if !prompt.expect.is_empty() {
        for i in 0..generated.len().max(prompt.expect.len()) {
            if i >= generated.len() || i >= prompt.expect.len() || generated[i] != prompt.expect[i] {
                mismatch = i as i32;
                break;
            }
            matched += 1;
        }
        if generated.as_slice() == prompt.expect.as_slice() { mismatch = -1; }
    }
    let text = tok.decode(&generated.iter().map(|&x| x as u32).collect::<Vec<_>>());
    println!("PROMPT {tag} {}", prompt.name);
    println!("PROMPT_TOKS {}", prompt.ids.len());
    println!("OUT_IDS {}", generated.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("EXPECT_IDS {}", prompt.expect.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("TEXT {}", text.replace('\n', "\\n"));
    println!("MATCH {matched}/{} first_mismatch {mismatch}", prompt.expect.len());
    println!("PREFILL_S {ttft:.4}");
    println!("PREFIX_CACHED {}", done.prefix_cached);
    println!("DECODE_S {decode_s:.4}");
    println!("DECODE_TPS {decode_tps:.3}");
    println!("E2E_TPS {e2e:.3}");
    println!(
        "STAGE_MS gdn {:.3} qsa {:.3} moe {:.3} hc {:.3} ple {:.3} lm {:.3}",
        stages[0] / steps.max(1.0), stages[1] / steps.max(1.0), stages[2] / steps.max(1.0),
        stages[3] / steps.max(1.0), stages[4] / steps.max(1.0), stages[5] / steps.max(1.0)
    );
    if done.rounds > 0 {
        println!("ROUNDS {}", done.rounds);
        println!("AL {:.3}", done.al_sum as f64 / done.rounds as f64);
        println!("DRAFT7 {}", done.drafts.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    }
    if done.m8n > 0.0 {
        println!(
            "M8_MS gdn {:.3} qsa {:.3} moe {:.3} hc {:.3} ple {:.3} lm {:.3}",
            done.m8[0] / done.m8n, done.m8[1] / done.m8n, done.m8[2] / done.m8n,
            done.m8[3] / done.m8n, done.m8[4] / done.m8n, done.m8[5] / done.m8n
        );
    }
    if done.round_n > 0 {
        let n = done.round_n as f64;
        let other = (done.round_total - done.round_target - done.round_draft - done.round_extend - done.round_restore) / n;
        println!(
            "ROUND_MS target {:.3} draft {:.3} extend {:.3} restore {:.3} other {:.3} total {:.3}",
            done.round_target / n, done.round_draft / n, done.round_extend / n, done.round_restore / n, other, done.round_total / n
        );
    }
}

fn run_prompt(p: *mut Persist, map: &HashMap<String, Loc>, meta: &PleMeta, tok: &Tokenizer, prompt: &Prompt, max_tokens: usize, eos: i64, spec: SpecCfg) {
    let _ = eos;
    if spec.kind != 0 && spec.lossless {
        let off = complete(p, map, meta, &prompt.ids, max_tokens, 0.0, 0, 1.0, 1, &[], tok, spec_off(), &mut |_| false);
        let on = complete(p, map, meta, &prompt.ids, max_tokens, 0.0, 0, 1.0, 1, &[], tok, spec, &mut |_| false);
        let same = off.generated == on.generated;
        println!("LOSSLESS {} {}", spec_name(spec.kind), if same { "MATCH" } else { "DIFF" });
        if !same {
            let n = off.generated.len().min(on.generated.len());
            let mut at = n;
            for i in 0..n {
                if off.generated[i] != on.generated[i] { at = i; break; }
            }
            println!("LOSSLESS_AT {at} off_len {} on_len {}", off.generated.len(), on.generated.len());
        }
        println!("BASE_DECODE_TPS {:.3}", if off.generated.len() > 1 { (off.generated.len() - 1) as f64 / (off.total - off.ttft).max(1e-9) } else { 0.0 });
        println!("BASE_MOE_MS {:.3}", off.stages[2] / off.steps.max(1.0));
        print_done(spec_name(spec.kind), prompt, &on, tok);
    } else {
        let done = complete(p, map, meta, &prompt.ids, max_tokens, 0.0, 0, 1.0, 1, &[], tok, spec, &mut |_| false);
        print_done(spec_name(spec.kind), prompt, &done, tok);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0f32;
    let mut na = 0f32;
    let mut nb = 0f32;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn cmp_layer0(model: &Path, embed: &[f32]) {
    let index = super::read_index(model);
    let w0 = super::LayerWeights::load(&index, 0, model);
    let gdn = super::GdnWeights::load(&index, 0, model);
    let mut h = Vec::with_capacity(8192);
    for _ in 0..4 { h.extend_from_slice(embed); }
    let mut xn = vec![0f32; 8192];
    let mut block = vec![0f32; 2048];
    let mut inj = vec![0f32; 4];
    super::attn_hc_mix(&h, &w0, "bf16", &mut xn, &mut block, &mut inj);
    let raw = std::fs::read("/tmp/qwen4_l0.bin").unwrap();
    let f = |off: usize, n: usize| -> Vec<f32> {
        raw[off * 4..(off + n) * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let gpu_block = f(0, 2048);
    let gpu_attn = f(2048, 2048);
    let gpu_h = f(4096, 8192);
    let gpu_moe = f(4096 + 8192, 2048);
    eprintln!("CMP L0 attn_block cos {:.6} head gpu {:?} ref {:?}", cosine(&gpu_block, &block), &gpu_block[..4], &block[..4]);
    let mut attn = vec![0f32; 2048];
    let conv_in = vec![0f32; 8192 * 3];
    let tem_in = vec![0f32; 32 * 128 * 128];
    let mut conv_out = vec![0f32; 8192 * 3];
    let mut tem_out = vec![0f32; 32 * 128 * 128];
    super::gdn_forward_stack4(&block, &gdn, &conv_in, &tem_in, &mut attn, &mut conv_out, &mut tem_out);
    eprintln!("CMP L0 gdn cos {:.6}", cosine(&gpu_attn, &attn));
    let mut combined = vec![0f32; 8192];
    let mut xn2 = vec![0f32; 8192];
    let mut block_m = vec![0f32; 2048];
    let mut inj_m = vec![0f32; 4];
    super::mlp_hc_combine_and_mix(&h, &attn, &inj, &w0, "bf16", &mut combined, &mut xn2, &mut block_m, &mut inj_m);
    eprintln!("CMP L0 h_after cos {:.6}", cosine(&gpu_h, &combined));
    let mut ids = Vec::new();
    let mut wts = Vec::new();
    let mut out = vec![0f32; 2048];
    let mut ex = vec![0f32; 2048];
    let mut sh = vec![0f32; 2048];
    super::moe_forward_stack4(&index, model, 0, &block_m, &w0, &mut ids, &mut wts, &mut out, &mut ex, &mut sh, "bf16");
    eprintln!("CMP L0 moe cos {:.6} ids {:?}", cosine(&gpu_moe, &out), &ids);
    let h_mat = super::hc_combine(&combined, &out, Some(&inj_m));
    let ple_w = super::PleWeights::load(&index, 1, model);
    let mut ple_state = vec![0f32; 8192 * 9];
    let mut ple_embed = vec![0f32; 2048];
    let mut ple_out = vec![0f32; 8192];
    let mut conv_s = vec![0f32; 8192 * 9];
    let mut gated = vec![0f32; 8192];
    let mut normed = vec![0f32; 8192];
    let mut conv_y = vec![0f32; 8192];
    let prev = vec![248044i64, 248044];
    super::ple_forward_stack4(&h_mat, 760, &prev, &ple_w, model, &mut ple_state, "bf16", &mut ple_embed, &mut ple_out, &mut conv_s, &mut gated, &mut normed, &mut conv_y);
    let praw = std::fs::read("/tmp/qwen4_ple.bin").unwrap();
    let gpu_ple: Vec<f32> = praw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    eprintln!("CMP L1 ple cos {:.6} head gpu {:?} ref {:?}", cosine(&gpu_ple, &ple_out), &gpu_ple[..4], &ple_out[..4]);
}

fn cmp_sample(golden_path: &Path) {
    let g = super::Golden::load(golden_path);
    for t in 0..3 {
        let reference = g.f32(&format!("sample_hidden_states_t{t}"));
        let raw = std::fs::read(format!("/tmp/qwen4_pos{t}.bin")).unwrap();
        let start = 14336 * 4;
        let gpu: Vec<f32> = raw[start..start + 2048 * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        eprintln!("CMP sample t{t} cos {:.6} head gpu {:?} ref {:?}", cosine(&gpu, &reference), &gpu[..4], &reference[..4]);
    }
}

pub fn run(args: &[String]) {
    let mut model = String::new();
    let mut dense = "bf16".to_string();
    let mut prompt_ids = String::new();
    let mut prompt_text = String::new();
    let mut max_tokens = 64usize;
    let mut suite = false;
    let mut synth: usize = 0;
    let mut golden = "/home/tt/src/qwen4-rs-prep/vllm-greedy-golden.json".to_string();
    let mut spec = spec_off();
    let mut ple_mode = -1i32;
    let mut cuda_graph = 1i32;
    let mut profile = 0i32;
    let mut ssm_dtype = "bf16".to_string();
    let mut hc_bf16 = false;
    let mut lm_head_mode = 0i32;
    let mut fp8_act = false;
    let mut moe_mode = 0i32;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { model = args[i + 1].clone(); i += 2; }
            "--dense" => { dense = args[i + 1].clone(); i += 2; }
            "--prompt-ids" => { prompt_ids = args[i + 1].clone(); i += 2; }
            "--prompt" => { prompt_text = args[i + 1].clone(); i += 2; }
            "--max-tokens" => { max_tokens = args[i + 1].parse().unwrap(); i += 2; }
            "--suite" => { suite = true; i += 1; }
            "--synth-prefill" => { synth = args[i + 1].parse().unwrap(); i += 2; }
            "--golden" => { golden = args[i + 1].clone(); i += 2; }
            "--cuda-graph" => { cuda_graph = 1; i += 1; }
            "--no-cuda-graph" => { cuda_graph = 0; i += 1; }
            "--profile-stages" => { profile = 1; i += 1; }
            "--spec" => {
                spec.kind = match args[i + 1].as_str() {
                    "off" => 0,
                    "mtp" => 1,
                    "dflash2" => 2,
                    "ngram" => 3,
                    other => panic!("--spec {other}"),
                };
                i += 2;
            }
            "--num-spec" => { spec.num_spec = args[i + 1].parse().unwrap(); i += 2; }
            "--adaptive-depth" => { spec.adaptive = true; i += 1; }
            "--mtp-fp8" => { set_mtp_fp8(true); i += 1; }
            "--mtp-a4-head" => { set_mtp_a4(args[i + 1].parse::<i32>().unwrap_or(1) != 0); i += 2; }
            "--mtp-span" => { set_mtp_span(args[i + 1].parse::<i32>().unwrap_or(0) != 0); i += 2; }
            "--prefill-chunk" => { set_prefill_chunk(args[i + 1].parse::<usize>().unwrap_or(1024)); i += 2; }
            "--dflash-mode" => { spec.dflash_a4 = dflash_mode_id(&args[i + 1]); i += 2; }
            "--dflash-span" => { spec.dflash_span = args[i + 1].parse().unwrap(); i += 2; }
            "--prefix-cache-gb" => {
                let gb: f64 = args[i + 1].parse().unwrap();
                let bytes = if gb <= 0.0 { 0 } else { (gb * 1024.0 * 1024.0 * 1024.0) as u64 };
                PREFIX_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
                i += 2;
            }
            "--dflash-tap" => { spec.tap = tap_id(&args[i + 1]); i += 2; }
            "--no-lossless" => { spec.lossless = false; i += 1; }
            "--ple-ram" => { ple_mode = 1; i += 1; }
            "--ple-disk" => { ple_mode = 0; i += 1; }
            "--ssm-dtype" => { ssm_dtype = args[i + 1].clone(); i += 2; }
            "--hc-bf16" => { hc_bf16 = true; i += 1; }
            "--fp8-act" => { fp8_act = true; i += 1; }
            "--moe-mode" => {
                moe_mode = match args[i + 1].as_str() {
                    "w4a4" => 1,
                    "w4a4-hybrid" => 2,
                    "w4a16" => 0,
                    other => panic!("--moe-mode must be w4a4, w4a4-hybrid, or w4a16, got {other}"),
                };
                i += 2;
            }
            "--lm-head" => {
                lm_head_mode = match args[i + 1].as_str() {
                    "fp8" => 0,
                    "a4" => 1,
                    "a4-span" => 2,
                    other => panic!("--lm-head must be fp8, a4, or a4-span, got {other}"),
                };
                i += 2;
            }
            other => panic!("unknown flag {other}"),
        }
    }
    if model.is_empty() { panic!("--model required"); }
    let fp8 = match dense.as_str() {
        "bf16" => false,
        "fp8-selective" => true,
        other => panic!("--dense must be bf16 or fp8-selective, got {other}"),
    };
    let ssm_bf16 = match ssm_dtype.as_str() {
        "bf16" => 1i32,
        "fp32" => 0i32,
        other => panic!("--ssm-dtype must be bf16 or fp32, got {other}"),
    };
    if profile != 0 { cuda_graph = 0; }
    unsafe {
        qwen4_set_profile(profile); qwen4_set_cuda_graph(cuda_graph);
        qwen4_set_ssm_bf16(ssm_bf16); qwen4_set_hc_fp8(if hc_bf16 { 0 } else { 1 });
        qwen4_set_w8a8(if fp8_act { 1 } else { 0 });
        qwen4_hc_set_w8a8(if fp8_act { 1 } else { 0 });
        qwen4_set_moe_w4a4(moe_mode);
    }
    eprintln!("W8A8_ACT {} MOE_W4A4 {}", if fp8_act { 1 } else { 0 }, moe_mode);
    println!("SSM_DTYPE {ssm_dtype}");
    println!("MODE {dense}");
    println!("CUDA_GRAPH {cuda_graph} PROFILE {profile}");
    println!("SPEC {} tap {} num_spec {} adaptive {} prefix_bytes {}", spec_name(spec.kind), tap_name(spec.tap), spec.num_spec, spec.adaptive, prefix_budget());
    let (free0, total0) = cuda_mem();
    println!("CUDA_BEFORE free_gib {free0:.2} total_gib {total0:.2} memavail_gib {:.2}", mem_available_gib());
    let t_load = Instant::now();
    let model_path = Path::new(&model);
    let map = index_model(model_path);
    install_ple(&map, ple_mode);
    let (engine, _merged) = load_engine(model_path, &map, fp8, None);
    unsafe { qwen4_bench_fp8_m1(engine); qwen4_lm_a4_set(lm_head_mode); }
    if lm_head_mode > 0 {
        let rc = unsafe { qwen4_lm_a4_prepare() };
        if rc != 0 { panic!("qwen4_lm_a4_prepare {rc}"); }
    }
    prepare_draft(spec);
    let meta = load_ple_meta(&map);
    let load_s = t_load.elapsed().as_secs_f64();
    let (free1, total1) = cuda_mem();
    let bytes = unsafe { qwen4_persist_bytes(engine) };
    println!("LOAD_S {load_s:.3}");
    println!("WEIGHT_GIB {:.3}", bytes as f64 / 1024f64.powi(3));
    println!("CUDA_AFTER free_gib {free1:.2} total_gib {total1:.2} memavail_gib {:.2}", mem_available_gib());
    let _ = total1;
    let tok = Tokenizer::load(model_path.join("tiktoken.model")).unwrap();
    let prompts = if synth > 0 {
        vec![Prompt { name: format!("synth-{synth}"), ids: vec![760; synth], expect: Vec::new() }]
    } else if suite {
        load_suite(Path::new(&golden))
    } else if !prompt_ids.is_empty() {
        let ids = prompt_ids.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse::<i64>().unwrap()).collect();
        vec![Prompt { name: "prompt-ids".into(), ids, expect: Vec::new() }]
    } else if !prompt_text.is_empty() {
        let ids = tok.encode(&prompt_text).unwrap().into_iter().map(|x| x as i64).collect();
        vec![Prompt { name: "prompt-text".into(), ids, expect: Vec::new() }]
    } else {
        panic!("pass --suite, --prompt-ids, or --prompt");
    };
    for prompt in &prompts {
        if std::env::var("QWEN4_CMP").is_ok() {
            let mut open = HashMap::new();
            let emb = embed_row(&map, &mut open, prompt.ids[0]);
            run_prompt(engine, &map, &meta, &tok, prompt, max_tokens, 248046, spec);
            if let Ok(gpath) = std::env::var("QWEN4_GOLDEN") {
                cmp_sample(Path::new(&gpath));
            } else {
                cmp_layer0(model_path, &emb);
            }
        } else {
            run_prompt(engine, &map, &meta, &tok, prompt, max_tokens, 248046, spec);
        }
    }
}

fn json_f32(v: Option<&super::Json>, default: f32) -> f32 {
    v.and_then(|n| n.num()).map(|n| n as f32).unwrap_or(default)
}

fn json_usize(v: Option<&super::Json>, default: usize) -> usize {
    v.and_then(|n| n.num()).map(|n| n as usize).unwrap_or(default)
}

fn json_u64(v: Option<&super::Json>, default: u64) -> u64 {
    v.and_then(|n| n.num()).map(|n| n as u64).unwrap_or(default)
}

fn json_bool(v: Option<&super::Json>) -> bool {
    match v {
        Some(super::Json::Bool(b)) => *b,
        Some(super::Json::Num(n)) => *n != 0.0,
        _ => false,
    }
}

fn stops_of(body: &super::Json) -> Vec<String> {
    match body.get("stop") {
        Some(super::Json::Str(s)) => vec![s.clone()],
        Some(super::Json::Arr(items)) => items.iter().filter_map(|x| x.str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    }
}

fn extract_message_content(val: Option<&super::Json>) -> String {
    let Some(v) = val else { return String::new(); };
    if let Some(s) = v.str() {
        return s.to_string();
    }
    if let Some(arr) = v.arr() {
        let mut parts: Vec<&str> = Vec::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|x| x.str())
                .or_else(|| item.get("content").and_then(|x| x.str()))
                .or_else(|| item.str())
            {
                if !t.is_empty() {
                    parts.push(t);
                }
            }
        }
        return parts.join("\n");
    }
    String::new()
}

fn tool_param_types_of(body: &super::Json) -> HashMap<(String, String), String> {
    let mut out = HashMap::new();
    let Some(tools) = body.get("tools").and_then(|t| t.arr()) else { return out; };
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(fn_name) = fn_obj.get("name").and_then(|v| v.str()) else { continue; };
        let Some(props) = fn_obj.get("parameters").and_then(|p| p.get("properties")) else { continue; };
        if let super::Json::Obj(entries) = props {
            for (param_name, spec) in entries {
                if let Some(ty) = spec.get("type").and_then(|v| v.str()) {
                    out.insert((fn_name.to_string(), param_name.clone()), ty.to_string());
                }
            }
        }
    }
    out
}

const SLOT0_MAX_SEQ: usize = 262208;

fn push_sp(tok: &Tokenizer, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
    if !text.is_empty() {
        out.extend(tok.encode(text)?);
    }
    Ok(())
}

fn push_dt(tok: &Tokenizer, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
    if !text.is_empty() {
        out.extend(tok.encode_plain(text)?);
    }
    Ok(())
}

fn json_id_str(v: &super::Json) -> Option<String> {
    match v {
        super::Json::Str(s) => Some(s.clone()),
        super::Json::Num(n) if n.is_finite() => {
            if n.fract() == 0.0 { Some(format!("{}", *n as i64)) } else { Some(format!("{n}")) }
        }
        _ => None,
    }
}

/// Reorder each run of consecutive `tool` messages to match the preceding
/// assistant's `tool_calls[].id` order (matching official `Qwen4ChatEncoder._reorder_tool_results`).
fn reorder_tool_results<'a>(items: &'a [super::Json]) -> Vec<&'a super::Json> {
    let mut out: Vec<&'a super::Json> = Vec::with_capacity(items.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i < items.len() {
        let m = &items[i];
        let role = m.get("role").and_then(|r| r.str()).unwrap_or("user");
        if role == "assistant" {
            id_index.clear();
            if let Some(calls) = m.get("tool_calls").and_then(|c| c.arr()) {
                for (idx, tc) in calls.iter().enumerate() {
                    if let Some(cid) = tc.get("id").and_then(json_id_str) {
                        id_index.entry(cid).or_insert(idx + 1);
                    }
                }
            }
            out.push(m);
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(m);
            i += 1;
            continue;
        }
        let mut run: Vec<(usize, usize, &'a super::Json)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < items.len() && items[i].get("role").and_then(|r| r.str()) == Some("tool") {
            let tm = &items[i];
            let cid = tm.get("tool_call_id").or_else(|| tm.get("id")).and_then(json_id_str);
            if let Some(pos) = cid.as_deref().and_then(|k| id_index.get(k).copied()) {
                run.push((pos, off, tm));
            } else {
                unresolved = true;
                run.push((usize::MAX, off, tm));
            }
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(pos, orig, _)| (*pos, *orig));
        }
        for (_, _, tm) in run {
            out.push(tm);
        }
    }
    out
}

fn render_tools_segments(tok: &Tokenizer, tools: &[super::Json], out: &mut Vec<u32>) -> Result<(), String> {
    push_sp(tok, out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")?;
    for tool in tools {
        let schema = if let Some(fn_obj) = tool.get("function") {
            if tool.get("type").and_then(|v| v.str()) == Some("function") {
                crate::serve::json_python_dumps(tool)
            } else {
                format!("{{\"type\": \"function\", \"function\": {}}}", crate::serve::json_python_dumps(fn_obj))
            }
        } else {
            format!("{{\"type\": \"function\", \"function\": {}}}", crate::serve::json_python_dumps(tool))
        };
        push_dt(tok, out, &schema)?;
        push_sp(tok, out, "\n")?;
    }
    push_sp(tok, out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
    push_sp(tok, out, "<tool_call>\n")?;
    push_dt(tok, out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
    push_sp(tok, out, "</tool_call>")?;
    Ok(())
}

fn render_prompt_tool_calls_segments(tok: &Tokenizer, calls: &[super::Json], out: &mut Vec<u32>) -> Result<(), String> {
    for tc in calls {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let name = fn_obj.get("name").and_then(|v| v.str()).unwrap_or("");
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(name);
        body.push_str(">\n");
        let parsed_str;
        let args_entries = match fn_obj.get("arguments") {
            Some(super::Json::Obj(entries)) => Some(entries),
            Some(super::Json::Str(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else if let Ok(super::Json::Obj(entries)) = std::panic::catch_unwind(|| super::parse_json(t)) {
                    parsed_str = entries;
                    Some(&parsed_str)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(entries) = args_entries {
            for (k, v) in entries {
                body.push_str("<parameter=");
                body.push_str(k);
                body.push_str(">\n");
                match v {
                    super::Json::Str(sv) => body.push_str(sv),
                    other => body.push_str(&crate::serve::json_python_dumps(other)),
                }
                body.push_str("\n</parameter>\n");
            }
        }
        body.push_str("</function>\n");
        push_sp(tok, out, "<tool_call>\n")?;
        push_dt(tok, out, &body)?;
        push_sp(tok, out, "</tool_call>")?;
    }
    Ok(())
}

/// Segment-based chat encoder matching official `Qwen4ChatEncoder`:
/// - `allow_special=True` (`push_sp`) ONLY for protocol scaffolding/delimiters
/// - `allow_special=False` (`push_dt`) for all user/system/tool/assistant data, reasoning, and tool schemas
/// - Python `json.dumps(..., ensure_ascii=False)` spacing in `<tools>` and non-string tool args
/// - Consecutive `tool` messages reordered to match preceding assistant `tool_calls[].id`
fn chat_prompt_ids(tok: &Tokenizer, body: &super::Json) -> Result<(Vec<u32>, bool), String> {
    let effort = body.get("reasoning_effort").and_then(|v| v.str()).map(|s| s.to_ascii_lowercase());
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| match v {
            super::Json::Bool(b) => Some(*b),
            _ => None,
        });
    let no_thinking = matches!(effort.as_deref(), Some("off") | Some("none") | Some("minimal"))
        || enable_thinking == Some(false);
    let eff_label = if no_thinking {
        "off"
    } else {
        match effort.as_deref() {
            Some("low") => "low",
            Some("xhigh") => "xhigh",
            Some("high") | Some("medium") | None => "high",
            _ => "high",
        }
    };
    let mut ids: Vec<u32> = Vec::with_capacity(256);
    push_sp(tok, &mut ids, "<|im_start|>system\n")?;
    push_dt(tok, &mut ids, &format!("Reasoning effort is set to {eff_label}."))?;
    if let Some(tools) = body.get("tools").and_then(|t| t.arr()) {
        if !tools.is_empty() {
            push_sp(tok, &mut ids, "\n\n")?;
            render_tools_segments(tok, tools, &mut ids)?;
        }
    }
    push_sp(tok, &mut ids, "<|im_end|>\n")?;
    if let Some(raw_items) = body.get("messages").and_then(|m| m.arr()) {
        let items = reorder_tool_results(raw_items);
        for message in items {
            let raw_role = message.get("role").and_then(|r| r.str()).unwrap_or("user");
            let role = if raw_role == "developer" { "system" } else { raw_role };
            let content = extract_message_content(message.get("content"));
            if role == "assistant" {
                let r1 = extract_message_content(message.get("reasoning_content"));
                let reasoning = if r1.is_empty() { extract_message_content(message.get("reasoning")) } else { r1 };
                push_sp(tok, &mut ids, "<|im_start|>assistant\n")?;
                push_sp(tok, &mut ids, "<think>")?;
                push_dt(tok, &mut ids, reasoning.trim())?;
                push_sp(tok, &mut ids, "</think>")?;
                push_dt(tok, &mut ids, content.trim())?;
                if let Some(calls) = message.get("tool_calls").and_then(|c| c.arr()) {
                    if !calls.is_empty() {
                        render_prompt_tool_calls_segments(tok, calls, &mut ids)?;
                    }
                }
                push_sp(tok, &mut ids, "<|im_end|>")?;
                push_sp(tok, &mut ids, "\n")?;
            } else if role == "tool" {
                push_sp(tok, &mut ids, "<|im_start|>tool\n")?;
                push_dt(tok, &mut ids, &content)?;
                push_sp(tok, &mut ids, "\n<|im_end|>\n")?;
            } else {
                push_sp(tok, &mut ids, &format!("<|im_start|>{role}\n"))?;
                push_dt(tok, &mut ids, &content)?;
                push_sp(tok, &mut ids, "<|im_end|>\n")?;
            }
        }
    }
    push_sp(tok, &mut ids, "<|im_start|>assistant\n")?;
    push_sp(tok, &mut ids, "<think>")?;
    if no_thinking {
        push_sp(tok, &mut ids, "</think>")?;
    }
    Ok((ids, no_thinking))
}

fn parse_prompt_ids(val: Option<&super::Json>) -> Option<Vec<i64>> {
    let arr = val?.arr()?;
    if arr.is_empty() {
        return Some(Vec::new());
    }
    let slice = if arr[0].num().is_some() {
        arr
    } else {
        arr[0].arr()?
    };
    let mut out = Vec::with_capacity(slice.len());
    for item in slice {
        let n = item.num()?;
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
            return None;
        }
        out.push(n as i64);
    }
    Some(out)
}

fn extract_completion_prompt(val: Option<&super::Json>) -> (String, Option<Vec<i64>>) {
    if let Some(ids) = parse_prompt_ids(val) {
        return (String::new(), Some(ids));
    }
    if let Some(s) = val.and_then(|p| p.str()) {
        return (s.to_string(), None);
    }
    if let Some(arr) = val.and_then(|p| p.arr()) {
        if let Some(s) = arr.first().and_then(|x| x.str()) {
            return (s.to_string(), None);
        }
    }
    (String::new(), None)
}

fn handle_tokenize_req(sock: &mut TcpStream, body: &super::Json, tok: &Tokenizer) {
    let ids_res = if let Some(p) = body.get("prompt").and_then(|p| p.str()) {
        tok.encode(p)
    } else if body.get("messages").is_some() {
        chat_prompt_ids(tok, body).map(|(ids, _)| ids)
    } else {
        Ok(Vec::new())
    };
    let ids = match ids_res {
        Ok(ids) => ids,
        Err(err) => { crate::serve::write_error(sock, "400 Bad Request", &err); return; }
    };
    let tok_json = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let payload = format!("{{\"count\":{},\"tokens\":[{tok_json}]}}", ids.len());
    let _ = crate::serve::write_http(sock, "application/json", &payload);
}

fn handle_client(
    mut sock: TcpStream, engine: *mut Persist, map: &HashMap<String, Loc>, meta: &PleMeta, tok: &Tokenizer, model_name: &str,
    spec: SpecCfg,
) {
    let _ = sock.set_nodelay(true);
    let req = match crate::serve::read_http(&mut sock) {
        Ok(req) => req,
        Err(err) => { crate::serve::write_error(&mut sock, "400 Bad Request", &err); return; }
    };
    if req.method == "GET" && req.path == "/v1/brane/dump_experts" {
        let cpath = std::ffi::CString::new("/tmp/brane_experts.csv").unwrap();
        let rc = unsafe { brane_dump_expert_profile(cpath.as_ptr()) };
        let payload = format!("{{\"ok\":{},\"rc\":{},\"path\":\"/tmp/brane_experts.csv\"}}", rc == 0, rc);
        let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
        return;
    }
    if req.method == "GET" && req.path == "/v1/models" {
        let payload = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"qwen4-rs\"}}]}}",
            crate::serve::json_escape(model_name)
        );
        let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
        return;
    }
    if req.method != "POST" {
        crate::serve::write_error(&mut sock, "404 Not Found", "unsupported method");
        return;
    }
    let parsed = std::panic::catch_unwind(|| super::parse_json(&req.body));
    let body = match parsed {
        Ok(body) => body,
        Err(_) => { crate::serve::write_error(&mut sock, "400 Bad Request", "bad json"); return; }
    };
    if req.path == "/tokenize" || req.path == "/v1/tokenize" {
        handle_tokenize_req(&mut sock, &body, tok);
        return;
    }
    let chat = req.path == "/v1/chat/completions";
    let completion = req.path == "/v1/completions";
    if !chat && !completion {
        crate::serve::write_error(&mut sock, "404 Not Found", "unknown path");
        return;
    }
    let (ids, no_thinking) = if completion {
        let (prompt_text, prompt_ids) = extract_completion_prompt(body.get("prompt"));
        let ids = if let Some(v) = prompt_ids {
            v
        } else {
            match tok.encode(&prompt_text) {
                Ok(ids) => ids.into_iter().map(|x| x as i64).collect::<Vec<_>>(),
                Err(err) => { crate::serve::write_error(&mut sock, "400 Bad Request", &err); return; }
            }
        };
        (ids, false)
    } else {
        match chat_prompt_ids(tok, &body) {
            Ok((ids, nt)) => (ids.into_iter().map(|x| x as i64).collect::<Vec<_>>(), nt),
            Err(err) => { crate::serve::write_error(&mut sock, "400 Bad Request", &err); return; }
        }
    };
    let tool_param_types = if chat { tool_param_types_of(&body) } else { HashMap::new() };
    let ignore_eos = json_bool(body.get("ignore_eos"));
    let req_salt = salt_hash(body.get("cache_salt").and_then(|v| v.str()));
    if ids.is_empty() {
        crate::serve::write_error(&mut sock, "400 Bad Request", "empty prompt");
        return;
    }
    let echo = completion && json_bool(body.get("echo"));
    let logprobs_count = if echo { json_usize(body.get("logprobs"), 0) } else { 0 };
    let mut logprobs = if echo && logprobs_count > 0 { vec![None; ids.len()] } else { Vec::new() };
    let mut echo_out = if echo && logprobs_count > 0 { Some(&mut logprobs) } else { None };
    let max_tokens = json_usize(body.get("max_tokens").or_else(|| body.get("max_completion_tokens")), 256);
    let temperature = json_f32(body.get("temperature"), 0.0);
    let top_p = json_f32(body.get("top_p"), 1.0);
    let top_k = json_usize(body.get("top_k"), 0);
    let seed = json_u64(body.get("seed"), 1);
    let stream = json_bool(body.get("stream"));
    let stops = stops_of(&body);
    let make_split = || {
        if no_thinking { crate::serve::ThinkSplitter::new_content() } else { crate::serve::ThinkSplitter::new() }
    };
    if stream {
        if crate::serve::write_sse_open(&mut sock).is_err() { return; }
        if chat && crate::serve::write_sse_event(&mut sock, &crate::serve::chat_role_json(model_name)).is_err() { return; }
        let mut split = make_split();
        let mut tool_parser = crate::serve::StreamToolParser::new();
        let mut utf8_pending = Vec::new();
        let mut failed = false;
        let done = complete_ex(engine, map, meta, &ids, max_tokens, temperature, top_k, top_p, seed, &stops, tok, spec, ignore_eos, req_salt, echo_out.as_mut().map(|o| &mut **o), &mut |id| {
            if failed { return true; }
            let piece = tok.decode_step(id as u32, &mut utf8_pending);
            if chat {
                let delta = split.push_token_live(id as u32, &piece);
                let (vis_content, calls) = tool_parser.push(&delta.content, &tool_param_types);
                if !delta.reasoning.is_empty() || !vis_content.is_empty() {
                    failed = crate::serve::write_sse_event(&mut sock, &crate::serve::chat_delta_json(model_name, &delta.reasoning, &vis_content)).is_err();
                }
                if !failed {
                    for (idx, tc) in calls {
                        if crate::serve::write_sse_event(&mut sock, &crate::serve::chat_tool_call_delta_json(model_name, idx, &tc)).is_err() {
                            failed = true;
                            break;
                        }
                    }
                }
            } else {
                if piece.is_empty() { return false; }
                failed = crate::serve::write_sse_event(&mut sock, &crate::serve::completion_delta_json(model_name, &piece)).is_err();
            }
            failed
        });
        log_df(&done);
        log_stages(&done, ids.len());
        let hit_eos = !ignore_eos && done.generated.last().copied().map(is_eos).unwrap_or(false);
        let finish = if hit_eos { "stop" } else { "length" };
        if chat {
            let end = split.finish();
            let (mut vis_end, mut end_calls) = tool_parser.push(&end.content, &tool_param_types);
            let (vis_rem, rem_calls) = tool_parser.finish(&tool_param_types);
            vis_end.push_str(&vis_rem);
            end_calls.extend(rem_calls);
            if !end.reasoning.is_empty() || !vis_end.is_empty() {
                let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::chat_delta_json(model_name, &end.reasoning, &vis_end));
            }
            for (idx, tc) in end_calls {
                let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::chat_tool_call_delta_json(model_name, idx, &tc));
            }
            let eff_finish = if tool_parser.emitted_count() > 0 && finish == "stop" { "tool_calls" } else { finish };
            let decode_s = (done.total - done.ttft).max(0.0);
            let n = done.generated.len();
            let tok_s = if n > 1 { (n - 1) as f64 / decode_s.max(1e-9) } else { 0.0 };
            let tpr = if done.rounds > 0 { done.al_sum as f64 / done.rounds as f64 } else { 0.0 };
            let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::chat_finish_json(
                model_name, &done.generated, ids.len(), n, split.reasoning_tokens(), eff_finish, done.ttft, tok_s, tpr, done.accepted, done.drafted, done.rounds, done.prefix_cached,
            ));
        } else if !logprobs.is_empty() {
            let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::completion_finish_json_logprobs(model_name, &done.generated, ids.len(), done.generated.len(), finish, done.prefix_cached, &logprobs));
        } else {
            let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::completion_finish_json(model_name, &done.generated, ids.len(), done.generated.len(), finish, done.prefix_cached));
        }
        let _ = crate::serve::write_sse_event(&mut sock, "[DONE]");
        return;
    }
    let done = complete_ex(engine, map, meta, &ids, max_tokens, temperature, top_k, top_p, seed, &stops, tok, spec, ignore_eos, req_salt, echo_out.as_mut().map(|o| &mut **o), &mut |_| false);
    log_df(&done);
    let hit_eos = !ignore_eos && done.generated.last().copied().map(is_eos).unwrap_or(false);
    let finish = if hit_eos { "stop" } else { "length" };
    if completion {
        let text = tok.decode(&done.generated.iter().map(|&x| x as u32).collect::<Vec<_>>());
        let payload = if !logprobs.is_empty() {
            crate::serve::completion_body_with_logprobs(model_name, &text, &done.generated, ids.len(), done.generated.len(), finish, done.prefix_cached, &logprobs)
        } else {
            crate::serve::completion_body(model_name, &text, &done.generated, ids.len(), done.generated.len(), finish, done.prefix_cached)
        };
        let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
        return;
    }
    let mut split = make_split();
    let mut utf8_pending = Vec::new();
    for id in &done.generated {
        let piece = tok.decode_step(*id as u32, &mut utf8_pending);
        split.push_token(*id as u32, &piece);
    }
    split.finish();
    let payload = crate::serve::chat_body(model_name, split.content(), split.reasoning(), &done.generated, ids.len(), done.generated.len(), split.reasoning_tokens(), finish, done.prefix_cached, &tool_param_types);
    let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
}

enum SlotMsg {
    Token { id: u32, piece: String },
    Done {
        prompt_tokens: usize, ids: Vec<i64>, finish: String, ttft: f64, total: f64, prefix_cached: u32,
        rounds: u32, al_sum: u32, accepted: u32, drafted: u32,
        logprobs: Vec<Option<f32>>,
    },
    Err(String),
}

struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

struct BatchReq {
    prompt_ids: Vec<i64>,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    stops: Vec<String>,
    ignore_eos: bool,
    cache_salt: Option<String>,
    echo: bool,
    logprobs_count: usize,
    alive: Arc<AtomicBool>,
    tx: std::sync::mpsc::SyncSender<SlotMsg>,
}

struct ActiveSlot {
    seq: Vec<i64>,
    next_tok: i64,
    max_seq: usize,
    prompt_len: usize,
    generated: Vec<i64>,
    utf8_pending: Vec<u8>,
    gen_text: String,
    max_stop_bytes: usize,
    max_tokens: usize,
    temperature: f32,
    sampler: crate::serve::Sampler,
    stops: Vec<String>,
    ignore_eos: bool,
    alive: Arc<AtomicBool>,
    t0: Instant,
    ttft: f64,
    prefix_cached: u32,
    rounds: u32,
    al_sum: u32,
    accepted: u32,
    drafted: u32,
    ema: crate::adaptive_depth::EmaAccept,
    ngram_cooldown: u8,
    logprobs: Vec<Option<f32>>,
    tx: std::sync::mpsc::SyncSender<SlotMsg>,
}

struct PrefillSlot {
    req: BatchReq,
    ids: Vec<i64>,
    salt: u64,
    max_seq: usize,
    eff_max: usize,
    t0: Instant,
    prefix_cached: u32,
    boundary: usize,
    t: usize,
    last_outs: Vec<i32>,
    echo: bool,
    logprobs: Vec<Option<f32>>,
    staged_pfx: usize,
    df_pending_from: usize,
}

enum SlotState {
    Prefilling(PrefillSlot),
    Decoding(ActiveSlot),
}

fn push_and_check_stop(gen_text: &mut String, piece: &str, stops: &[String], max_stop_bytes: usize) -> bool {
    gen_text.push_str(piece);
    if stops.is_empty() || max_stop_bytes == 0 {
        return false;
    }
    let mut start = gen_text.len().saturating_sub(max_stop_bytes + piece.len());
    while start > 0 && !gen_text.is_char_boundary(start) {
        start -= 1;
    }
    let tail = &gen_text[start..];
    stops.iter().any(|s| !s.is_empty() && tail.contains(s.as_str()))
}

fn serve_client_conn(
    mut sock: TcpStream, model_name: String, tok: Arc<Tokenizer>, q_tx: std::sync::mpsc::Sender<BatchReq>,
) {
    let _ = sock.set_nodelay(true);
    let req = match crate::serve::read_http(&mut sock) {
        Ok(req) => req,
        Err(err) => { crate::serve::write_error(&mut sock, "400 Bad Request", &err); return; }
    };
    if req.method == "GET" && req.path == "/v1/brane/dump_experts" {
        let cpath = std::ffi::CString::new("/tmp/brane_experts.csv").unwrap();
        let rc = unsafe { brane_dump_expert_profile(cpath.as_ptr()) };
        let payload = format!("{{\"ok\":{},\"rc\":{},\"path\":\"/tmp/brane_experts.csv\"}}", rc == 0, rc);
        let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
        return;
    }
    if req.method == "GET" && req.path == "/v1/models" {
        let payload = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"qwen4-rs\"}}]}}",
            crate::serve::json_escape(&model_name)
        );
        let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
        return;
    }
    if req.method != "POST" {
        crate::serve::write_error(&mut sock, "404 Not Found", "unsupported method");
        return;
    }
    let parsed = std::panic::catch_unwind(|| super::parse_json(&req.body));
    let body = match parsed {
        Ok(body) => body,
        Err(_) => { crate::serve::write_error(&mut sock, "400 Bad Request", "bad json"); return; }
    };
    if req.path == "/tokenize" || req.path == "/v1/tokenize" {
        handle_tokenize_req(&mut sock, &body, &tok);
        return;
    }
    let chat = req.path == "/v1/chat/completions";
    let completion = req.path == "/v1/completions";
    if !chat && !completion {
        crate::serve::write_error(&mut sock, "404 Not Found", "unknown path");
        return;
    }
    let (prompt_ids, no_thinking) = if completion {
        let (prompt_text, prompt_ids) = extract_completion_prompt(body.get("prompt"));
        let ids = match prompt_ids {
            Some(v) if !v.is_empty() => v,
            Some(_) => { crate::serve::write_error(&mut sock, "400 Bad Request", "empty prompt"); return; }
            None if prompt_text.is_empty() => { crate::serve::write_error(&mut sock, "400 Bad Request", "empty prompt"); return; }
            None => match tok.encode(&prompt_text) {
                Ok(v) if !v.is_empty() => v.into_iter().map(|x| x as i64).collect::<Vec<_>>(),
                Ok(_) => { crate::serve::write_error(&mut sock, "400 Bad Request", "empty prompt"); return; }
                Err(e) => { crate::serve::write_error(&mut sock, "400 Bad Request", &e); return; }
            },
        };
        (ids, false)
    } else {
        match chat_prompt_ids(&tok, &body) {
            Ok((v, nt)) if !v.is_empty() => (v.into_iter().map(|x| x as i64).collect::<Vec<_>>(), nt),
            Ok(_) => { crate::serve::write_error(&mut sock, "400 Bad Request", "empty prompt"); return; }
            Err(e) => { crate::serve::write_error(&mut sock, "400 Bad Request", &e); return; }
        }
    };
    let tool_param_types = if chat { tool_param_types_of(&body) } else { HashMap::new() };
    let ignore_eos = json_bool(body.get("ignore_eos"));
    let cache_salt = body.get("cache_salt").and_then(|v| v.str()).map(|s| s.to_string());
    let max_tokens = json_usize(body.get("max_tokens").or_else(|| body.get("max_completion_tokens")), 256);
    let temperature = json_f32(body.get("temperature"), 0.0);
    let top_p = json_f32(body.get("top_p"), 1.0);
    let top_k = json_usize(body.get("top_k"), 0);
    let seed = json_u64(body.get("seed"), 1);
    let stream = json_bool(body.get("stream"));
    let stops = stops_of(&body);
    let echo = completion && json_bool(body.get("echo"));
    let logprobs_count = if echo { json_usize(body.get("logprobs"), 0) } else { 0 };
    let alive = Arc::new(AtomicBool::new(true));
    let _alive_guard = AliveGuard(alive.clone());
    let (ev_tx, ev_rx) = std::sync::mpsc::sync_channel::<SlotMsg>(4096);
    if q_tx.send(BatchReq {
        prompt_ids, max_tokens, temperature, top_k, top_p, seed, stops, ignore_eos, cache_salt,
        echo, logprobs_count, alive, tx: ev_tx,
    }).is_err() {
        crate::serve::write_error(&mut sock, "503 Service Unavailable", "scheduler stopped");
        return;
    }
    let mut split = if no_thinking {
        crate::serve::ThinkSplitter::new_content()
    } else {
        crate::serve::ThinkSplitter::new()
    };
    if stream {
        let mut opened = false;
        let mut tool_parser = crate::serve::StreamToolParser::new();
        while let Ok(ev) = ev_rx.recv() {
            match ev {
                SlotMsg::Err(msg) => {
                    if !opened { crate::serve::write_error(&mut sock, "400 Bad Request", &msg); }
                    return;
                }
                SlotMsg::Token { id, piece } => {
                    if !opened {
                        if crate::serve::write_sse_open(&mut sock).is_err() { return; }
                        if chat && crate::serve::write_sse_event(&mut sock, &crate::serve::chat_role_json(&model_name)).is_err() { return; }
                        opened = true;
                    }
                    if chat {
                        let delta = split.push_token_live(id, &piece);
                        let (vis_content, calls) = tool_parser.push(&delta.content, &tool_param_types);
                        if !delta.reasoning.is_empty() || !vis_content.is_empty() {
                            if crate::serve::write_sse_event(&mut sock, &crate::serve::chat_delta_json(&model_name, &delta.reasoning, &vis_content)).is_err() {
                                return;
                            }
                        }
                        for (idx, tc) in calls {
                            if crate::serve::write_sse_event(&mut sock, &crate::serve::chat_tool_call_delta_json(&model_name, idx, &tc)).is_err() {
                                return;
                            }
                        }
                    } else if !piece.is_empty() {
                        if crate::serve::write_sse_event(&mut sock, &crate::serve::completion_delta_json(&model_name, &piece)).is_err() {
                            return;
                        }
                    }
                }
                SlotMsg::Done { prompt_tokens, ids, finish, ttft, total, prefix_cached, rounds, al_sum, accepted, drafted, logprobs } => {
                    if !opened {
                        if crate::serve::write_sse_open(&mut sock).is_err() { return; }
                        if chat && crate::serve::write_sse_event(&mut sock, &crate::serve::chat_role_json(&model_name)).is_err() { return; }
                    }
                    if chat {
                        let end = split.finish();
                        let (mut vis_end, mut end_calls) = tool_parser.push(&end.content, &tool_param_types);
                        let (vis_rem, rem_calls) = tool_parser.finish(&tool_param_types);
                        vis_end.push_str(&vis_rem);
                        end_calls.extend(rem_calls);
                        if !end.reasoning.is_empty() || !vis_end.is_empty() {
                            if crate::serve::write_sse_event(&mut sock, &crate::serve::chat_delta_json(&model_name, &end.reasoning, &vis_end)).is_err() {
                                return;
                            }
                        }
                        for (idx, tc) in end_calls {
                            if crate::serve::write_sse_event(&mut sock, &crate::serve::chat_tool_call_delta_json(&model_name, idx, &tc)).is_err() {
                                return;
                            }
                        }
                        let eff_finish = if tool_parser.emitted_count() > 0 && finish == "stop" { "tool_calls" } else { finish.as_str() };
                        let decode_s = (total - ttft).max(0.0);
                        let n = ids.len();
                        let tok_s = if n > 1 { (n - 1) as f64 / decode_s.max(1e-9) } else { 0.0 };
                        let tpr = if rounds > 0 { al_sum as f64 / rounds as f64 } else { 0.0 };
                        let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::chat_finish_json(
                            &model_name, &ids, prompt_tokens, n, split.reasoning_tokens(), eff_finish, ttft, tok_s, tpr, accepted, drafted, rounds, prefix_cached,
                        ));
                    } else if !logprobs.is_empty() {
                        let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::completion_finish_json_logprobs(&model_name, &ids, prompt_tokens, ids.len(), &finish, prefix_cached, &logprobs));
                    } else {
                        let _ = crate::serve::write_sse_event(&mut sock, &crate::serve::completion_finish_json(&model_name, &ids, prompt_tokens, ids.len(), &finish, prefix_cached));
                    }
                    let _ = crate::serve::write_sse_event(&mut sock, "[DONE]");
                    return;
                }
            }
        }
        return;
    }
    let mut comp_text = String::new();
    while let Ok(ev) = ev_rx.recv() {
        match ev {
            SlotMsg::Err(msg) => { crate::serve::write_error(&mut sock, "400 Bad Request", &msg); return; }
            SlotMsg::Token { id, piece } => {
                if chat {
                    split.push_token(id, &piece);
                } else {
                    comp_text.push_str(&piece);
                }
            }
            SlotMsg::Done { prompt_tokens, ids, finish, prefix_cached, logprobs, .. } => {
                if completion {
                    let payload = if !logprobs.is_empty() {
                        crate::serve::completion_body_with_logprobs(&model_name, &comp_text, &ids, prompt_tokens, ids.len(), &finish, prefix_cached, &logprobs)
                    } else {
                        crate::serve::completion_body(&model_name, &comp_text, &ids, prompt_tokens, ids.len(), &finish, prefix_cached)
                    };
                    let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
                } else {
                    split.finish();
                    let payload = crate::serve::chat_body(&model_name, split.content(), split.reasoning(), &ids, prompt_tokens, ids.len(), split.reasoning_tokens(), &finish, prefix_cached, &tool_param_types);
                    let _ = crate::serve::write_http(&mut sock, "application/json", &payload);
                }
                return;
            }
        }
    }
}

fn try_install_gpu_tables(
    engine: *mut Persist,
    map: &HashMap<String, Loc>,
    open: &mut HashMap<String, File>,
    meta: &PleMeta,
) -> bool {
    let embed_loc = must(map, "model.language_model.embed_tokens.weight");
    assert_eq!(embed_loc.len, 248320 * 4096, "unexpected embed_tokens byte length");
    let Some(embed_ptr) = mapped_ptr(embed_loc) else {
        return false;
    };
    if (embed_ptr as usize) & 1 != 0 {
        eprintln!("GPU_TABLES_SKIP unaligned embed ptr");
        return false;
    }
    let mut shard_ptrs: Vec<*const std::ffi::c_void> = Vec::with_capacity(128);
    for shard_idx in 0..128 {
        let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight");
        let loc = must(map, &key);
        let Some(ptr) = mapped_ptr(loc) else {
            return false;
        };
        shard_ptrs.push(ptr as *const std::ffi::c_void);
    }
    let rc = unsafe {
        qwen4_install_gpu_tables(
            engine,
            embed_ptr as *const std::ffi::c_void,
            shard_ptrs.as_ptr(),
            shard_ptrs.len() as i32,
            meta.shard_size as i32,
            meta.multipliers.as_ptr(),
            meta.sizes.as_ptr(),
            meta.offsets.as_ptr(),
            meta.weight_scale,
            248044,
        )
    };
    if rc != 0 {
        return false;
    }
    let test_toks: [i32; 4] = [0, 100, 248044, 248077];
    let test_prevs: [[i64; 2]; 4] = [
        [248044, 248044],
        [248044, 0],
        [10, 20],
        [5, 248044],
    ];
    let mut prev2_flat: [i32; 8] = [0; 8];
    let mut exp_emb = Vec::with_capacity(4 * 2048);
    let mut exp_ple = Vec::with_capacity(4 * 2048);
    for i in 0..4 {
        prev2_flat[i * 2] = test_prevs[i][0] as i32;
        prev2_flat[i * 2 + 1] = test_prevs[i][1] as i32;
        exp_emb.extend(embed_row(map, open, test_toks[i] as i64));
        exp_ple.extend(ple_embed(map, open, meta, test_toks[i] as i64, test_prevs[i]));
    }
    let vrc = unsafe {
        qwen4_verify_gpu_tables(
            engine,
            test_toks.as_ptr(),
            prev2_flat.as_ptr(),
            4,
            exp_emb.as_ptr(),
            exp_ple.as_ptr(),
        )
    };
    if vrc != 0 {
        panic!("qwen4_verify_gpu_tables mismatch rc={vrc}");
    }
    if std::env::var("QWEN4_PLE_GPU").ok().as_deref() == Some("1") {
        if let Some(ref maps) = *RAM.lock().unwrap() {
            for m in maps.values() {
                unsafe { madvise(m.ptr, m.len, 4); } // MADV_DONTNEED: release clean file cache
            }
        }
    }
    GPU_TABLES_READY.store(true, Ordering::Relaxed);
    true
}

fn prewarm_round_graphs(engine: *mut Persist, spec: SpecCfg, max_batch: usize, mask: &[f32]) {
    if std::env::var_os("QWEN4_SKIP_ROUND_WARM").is_some() { return; }
    if spec.kind != 2 || spec.dflash_a4 <= 0 || max_batch <= 1 { return; }
    unsafe { qwen4_set_tap(engine, spec.tap); }
    let n_slots = max_batch.min(8);
    let warm = |Bn: usize, k_step: usize, regime: i32| {
        let pos = if regime == 1 { 2048 } else { 0 };
        let slot_ids: Vec<i32> = (0..Bn).map(|i| i as i32).collect();
        let pos_arr: Vec<i32> = slot_ids.iter().map(|_| pos as i32).collect();
        let anchor_ids: Vec<i32> = slot_ids.iter().map(|_| 248077).collect();
        let prev2_pairs: Vec<i32> = slot_ids.iter().flat_map(|_| [248044, 248077].into_iter()).collect();
        let mut drafts = vec![0i32; Bn * draft_cap()];
        let mut verify = vec![0i32; Bn * k_step];
        for _ in 0..2 {
            let rc = unsafe {
                qwen4_dflash_batch_round(
                    engine, slot_ids.as_ptr(), pos_arr.as_ptr(),
                    anchor_ids.as_ptr(), prev2_pairs.as_ptr(), mask.as_ptr(),
                    Bn as i32, k_step as i32, drafts.as_mut_ptr(), verify.as_mut_ptr(),
                    std::ptr::null_mut(), 0,
                )
            };
            if rc != 0 {
                eprintln!("prewarm B={Bn} k={k_step} regime={regime}: rc={rc}");
                return false;
            }
        }
        true
    };
    let ks: &[usize] = if spec.adaptive {
        if draft_cap() > 7 { &[4usize, 6, 8, 12, 16] } else { &[4usize, 6, 8] }
    } else { &[8] };
    let batch_ks: &[usize] = &[2usize, 3, 4, 6, 8];
    for Bn in 1..=n_slots {
        let max_ks = batch_k_cap(Bn) + 1;
        let cand: &[usize] = if Bn == 1 { ks } else { batch_ks };
        for &k in cand {
            if Bn > 1 && k > max_ks { continue; }
            if Bn > 1 && max_ks <= 3 && k < max_ks { continue; }
            for regime in 0..2 {
                if !warm(Bn, k, regime) { return; }
            }
        }
    }
    if brane_hybrid_spec_on() {
        let slot_ids = [0i32];
        let anchor_ids = [248077i32];
        let draft_ids = [248077i32; 15];
        let prev2_pairs = [248044i32, 248077i32];
        for &k in &[4usize, 6, 8, 16] {
            let mut verify = vec![0i32; k];
            for regime in 0..2 {
                let pos_arr = [if regime == 1 { 2048i32 } else { 0i32 }];
                for _ in 0..2 {
                    let _ = unsafe {
                        qwen4_ngram_batch_verify(
                            engine, slot_ids.as_ptr(), pos_arr.as_ptr(),
                            anchor_ids.as_ptr(), draft_ids.as_ptr(), prev2_pairs.as_ptr(),
                            1, k as i32, verify.as_mut_ptr(),
                            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0,
                        )
                    };
                }
            }
        }
    }
}

fn serve_batched(
    listener: TcpListener, engine: *mut Persist, map: &HashMap<String, Loc>, meta: &PleMeta, tok: Arc<Tokenizer>,
    model_name: &str, max_batch: usize, slot_max_seq: usize, spec: SpecCfg,
) {
    let (q_tx, q_rx) = std::sync::mpsc::channel::<BatchReq>();
    let mut open: HashMap<String, File> = HashMap::new();
    let mut slots: Vec<Option<SlotState>> = (0..max_batch).map(|_| None).collect();
    let mut pending: std::collections::VecDeque<BatchReq> = std::collections::VecDeque::new();
    let chunk = chunk_limit();
    let use_dflash_batch = spec.kind == 2 && spec.dflash_a4 > 0;
    let df_kind = if use_dflash_batch { 2i32 } else { 0i32 };
    let mut logits_buf = vec![0f32; max_batch * 248320];
    let mut spec_logits_buf: Vec<f32> = Vec::new();
    let max_k_step = (draft_cap() + 1).max(16);
    let mut spec_top_ids = vec![0i32; max_batch * max_k_step * 128];
    let mut spec_top_vals = vec![0f32; max_batch * max_k_step * 128];
    let emb_mask = if use_dflash_batch { embed_row(map, &mut open, 248077) } else { Vec::new() };
    let gpu_tables_ok = try_install_gpu_tables(engine, map, &mut open, meta);
    if use_dflash_batch && gpu_tables_ok && max_batch > 1 {
        prewarm_round_graphs(engine, spec, max_batch, &emb_mask);
    }
    let mut embeds: Vec<f32> = Vec::new();
    let mut ples: Vec<f32> = Vec::new();
    // Warm up prefill cuBLASLt descriptors + HC-wide + QSA dense/sparse scratch before accepting HTTP traffic
    if std::env::var_os("QWEN4_SKIP_PREFILL_WARM").is_none() {
        let warm_m = chunk.clamp(256, 8192);
        let warm_seq = vec![100i64; warm_m * 2];
        unsafe {
            qwen4_persist_bind_slot(engine, 0);
            qwen4_persist_reset(engine);
            qwen4_set_tap(engine, -1);
        }
        let _ = step_chunk(engine, map, &mut open, meta, &warm_seq, 0, warm_m, 0, &mut embeds, &mut ples);
        let _ = step_chunk(engine, map, &mut open, meta, &warm_seq, warm_m, warm_m, 0, &mut embeds, &mut ples);
        unsafe { qwen4_persist_reset(engine); }
    }
    let name_c = model_name.to_string();
    let tok_accept = Arc::clone(&tok);
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            match conn {
                Ok(sock) => {
                    let tx = q_tx.clone();
                    let nm = name_c.clone();
                    let tk = Arc::clone(&tok_accept);
                    std::thread::spawn(move || serve_client_conn(sock, nm, tk, tx));
                }
                Err(err) => eprintln!("accept {err}"),
            }
        }
    });
    let mut active_ids: Vec<i32> = Vec::with_capacity(max_batch);
    let mut pos_arr: Vec<i32> = Vec::with_capacity(max_batch);
    let mut anchor_ids: Vec<i32> = Vec::with_capacity(max_batch);
    let mut prev2_pairs: Vec<i32> = Vec::with_capacity(max_batch * 2);
    let mut drafts_flat: Vec<i32> = Vec::with_capacity(max_batch * 15);
    let mut tok_out: Vec<i32> = Vec::with_capacity(max_batch * max_k_step);
    let mut acc_arr: Vec<i32> = Vec::with_capacity(max_batch);
    let mut cache_len_arr: Vec<i32> = Vec::with_capacity(max_batch);

    loop {
        if slots.iter().all(|s| s.is_none()) && pending.is_empty() {
            match q_rx.recv() {
                Ok(req) => pending.push_back(req),
                Err(_) => break,
            }
        }
        while let Ok(req) = q_rx.try_recv() {
            pending.push_back(req);
        }

        // Admit waiting requests into free slots as Prefilling
        for s in 0..max_batch {
            if slots[s].is_some() { continue; }
            let max_seq_s = if s == 0 { SLOT0_MAX_SEQ } else { slot_max_seq };
            let req = loop {
                let Some(r) = pending.pop_front() else { break None; };
                if !r.alive.load(Ordering::Relaxed) { continue; }
                if s > 0 && r.prompt_ids.len() >= slot_max_seq && r.prompt_ids.len() < SLOT0_MAX_SEQ {
                    pending.push_front(r);
                    break None;
                }
                break Some(r);
            };
            let Some(mut req) = req else { break; };
            let ids = std::mem::take(&mut req.prompt_ids);
            if ids.is_empty() { let _ = req.tx.send(SlotMsg::Err("empty prompt".into())); continue; }
            if ids.len() >= max_seq_s {
                let _ = req.tx.send(SlotMsg::Err(format!("prompt {} >= slot_max_seq {}", ids.len(), max_seq_s)));
                continue;
            }
            let eff_max = req.max_tokens.min(max_seq_s - ids.len());
            if eff_max == 0 {
                let _ = req.tx.send(SlotMsg::Done {
                    prompt_tokens: ids.len(), ids: Vec::new(), finish: "length".into(),
                    ttft: 0.0, total: 0.0, prefix_cached: 0, rounds: 0, al_sum: 0, accepted: 0, drafted: 0,
                    logprobs: Vec::new(),
                });
                continue;
            }
            let t0 = Instant::now();
            unsafe {
                qwen4_persist_bind_slot(engine, s as i32);
                qwen4_persist_reset(engine);
                if use_dflash_batch {
                    qwen4_set_tap(engine, spec.tap);
                    let rc = dfa4_set_slot(s as i32);
                    if rc != 0 { panic!("dfa4_set_slot {s} rc {rc}"); }
                    let _ = dfa4_reset();
                } else {
                    qwen4_set_tap(engine, -1);
                }
            }
            let prompt_len = ids.len();
            let pfx_grid = chunk.min(16);
            let req_salt = salt_hash(req.cache_salt.as_deref());
            let echo = req.echo && req.logprobs_count > 0;
            let mut prefix_cached = if echo {
                0u32
            } else {
                prefix_restore(engine, &ids, df_kind, req_salt) as u32
            };
            if prefix_cached != 0 && (prefix_cached as usize) % pfx_grid != 0 {
                unsafe {
                    qwen4_persist_reset(engine);
                    if use_dflash_batch { let _ = dfa4_reset(); }
                }
                prefix_cached = 0;
            }
            let boundary = if prefix_budget() > 0 && prompt_len > pfx_grid {
                ((prompt_len - 1) / pfx_grid) * pfx_grid
            } else {
                0
            };
            let t = prefix_cached as usize;
            let mut logprobs = vec![None; prompt_len];
            if echo {
                logprobs[0] = None;
            } else {
                logprobs = Vec::new();
            }
            slots[s] = Some(SlotState::Prefilling(PrefillSlot {
                req, ids, salt: req_salt, max_seq: max_seq_s, eff_max, t0, prefix_cached, boundary, t, last_outs: Vec::new(),
                echo, logprobs, staged_pfx: 0, df_pending_from: usize::MAX,
            }));
        }

        // Run Shortest-Remaining-First prefill chunks; full solo chunk when no slot is decoding.
        let has_decoding = slots.iter().any(|sl| matches!(sl, Some(SlotState::Decoding(_))));
        let decode_prefill_cap = decode_prefill_cap_env();
        let eff_chunk = if has_decoding { chunk.min(decode_prefill_cap) } else { chunk };
        let mut prefill_tokens_done = 0usize;
        loop {
            for s in 0..max_batch {
                if let Some(SlotState::Prefilling(pf)) = &slots[s] {
                    if !pf.req.alive.load(Ordering::Relaxed) {
                        slots[s] = None;
                    }
                }
            }
            let mut best_pf: Option<(usize, usize)> = None;
            for s in 0..max_batch {
                if let Some(SlotState::Prefilling(pf)) = &slots[s] {
                    let rem = pf.ids.len().saturating_sub(pf.t);
                    if best_pf.map_or(true, |(_, br)| rem + 1024 < br) {
                        best_pf = Some((s, rem));
                    }
                }
            }
            let Some((ps, _)) = best_pf else { break; };
            let next_m = {
                let Some(SlotState::Prefilling(pf)) = &slots[ps] else { unreachable!() };
                let prompt_len = pf.ids.len();
                let limit = if pf.boundary > pf.t { pf.boundary } else { prompt_len };
                (limit - pf.t).min(eff_chunk)
            };
            if prefill_tokens_done > 0 && prefill_tokens_done + next_m > eff_chunk {
                break;
            }
            let active_slots = slots.iter().filter(|sl| sl.is_some()).count();
            let solo_prefill = !has_decoding && active_slots == 1;
            let mut finish_to_decode = false;
            {
                let Some(SlotState::Prefilling(pf)) = slots[ps].as_mut() else { unreachable!() };
                let prompt_len = pf.ids.len();
                let df_keep_start = if pf.boundary > 0 && prefix_budget() > 0 {
                    pf.boundary.saturating_sub(2048).min(prompt_len.saturating_sub(2048))
                } else {
                    prompt_len.saturating_sub(2048)
                };
                let limit = if pf.boundary > pf.t { pf.boundary } else { prompt_len };
                let m = (limit - pf.t).min(eff_chunk);
                let need_df = use_dflash_batch && (pf.t + m > df_keep_start);
                unsafe {
                    qwen4_persist_bind_slot(engine, ps as i32);
                    qwen4_set_tap(engine, if need_df { spec.tap } else { -1 });
                }
                if m > 0 {
                    let last = pf.t + m == prompt_len;
                    let (outs, _) = if pf.echo {
                        let avail = prompt_len - (pf.t + 1);
                        let n_tgt = m.min(avail);
                        let targets: Vec<i32> = pf.ids[pf.t + 1..pf.t + 1 + n_tgt].iter().map(|&x| x as i32).collect();
                        let mut lps = vec![0f32; n_tgt];
                        let (outs, st) = step_chunk_echo(engine, map, &mut open, meta, &pf.ids, pf.t, m, &targets, &mut lps, &mut embeds, &mut ples);
                        for (i, &v) in lps.iter().enumerate() {
                            pf.logprobs[pf.t + 1 + i] = Some(v);
                        }
                        (outs, st)
                    } else {
                        step_chunk(engine, map, &mut open, meta, &pf.ids, pf.t, m, if last { 1 } else { 0 }, &mut embeds, &mut ples)
                    };
                    if need_df {
                        let ext_s = pf.t.max(df_keep_start);
                        if solo_prefill {
                            pf.df_pending_from = pf.df_pending_from.min(ext_s);
                        } else {
                            let ext_n = (pf.t + m) - ext_s;
                            unsafe { let _ = dfa4_set_slot(ps as i32); }
                            dflash_extend(engine, ext_s, ext_n);
                        }
                    }
                    pf.t += m;
                    pf.last_outs = outs;
                    prefill_tokens_done += m;
                    if !has_decoding && !pf.echo && pf.boundary > 0 && pf.t == pf.boundary && pf.boundary % 16 == 0 {
                        if solo_prefill {
                            unsafe { qwen4_pfx_stage_recurrent(engine, pf.boundary as i32); }
                            pf.staged_pfx = pf.boundary;
                        } else {
                            prefix_store(engine, &pf.ids[..pf.boundary], df_kind, pf.salt);
                        }
                    }
                }
                if pf.t >= prompt_len {
                    finish_to_decode = true;
                }
            }
            if finish_to_decode {
                let Some(SlotState::Prefilling(mut pf)) = slots[ps].take() else { unreachable!() };
                if pf.req.alive.load(Ordering::Relaxed) {
                    let prompt_len = pf.ids.len();
                    let ttft = pf.t0.elapsed().as_secs_f64();
                    let mut sampler = crate::serve::Sampler::new(pf.req.temperature, pf.req.top_k, pf.req.top_p, pf.req.seed);
                    let tok0 = sampled_or_argmax(engine, *pf.last_outs.last().unwrap_or(&0), pf.req.temperature, &mut sampler);
                    let mut utf8_pending = Vec::new();
                    let piece0 = tok.decode_step(tok0 as u32, &mut utf8_pending);
                    let generated = vec![tok0];
                    let max_stop_bytes = pf.req.stops.iter().map(|s| s.len()).max().unwrap_or(0);
                    let mut gen_text = String::new();
                    let stop_hit = push_and_check_stop(&mut gen_text, &piece0, &pf.req.stops, max_stop_bytes);
                    let send_ok = pf.req.tx.send(SlotMsg::Token { id: tok0 as u32, piece: piece0 }).is_ok();
                    let eos_hit = !pf.req.ignore_eos && is_eos(tok0);
                    let hit_stop = eos_hit || generated.len() >= pf.eff_max || stop_hit;
                    if send_ok && (pf.staged_pfx > 0 || (!hit_stop && pf.df_pending_from < prompt_len)) {
                        unsafe {
                            qwen4_persist_bind_slot(engine, ps as i32);
                            if use_dflash_batch { let _ = dfa4_set_slot(ps as i32); }
                        }
                        if pf.staged_pfx > 0 {
                            if use_dflash_batch && pf.df_pending_from < pf.staged_pfx {
                                dflash_extend(engine, pf.df_pending_from, pf.staged_pfx - pf.df_pending_from);
                                pf.df_pending_from = pf.staged_pfx;
                            }
                            prefix_store_staged(engine, &pf.ids[..pf.staged_pfx], df_kind, pf.salt);
                        }
                        if !hit_stop && use_dflash_batch && pf.df_pending_from < prompt_len {
                            dflash_extend(engine, pf.df_pending_from, prompt_len - pf.df_pending_from);
                        }
                    } else if pf.staged_pfx > 0 {
                        unsafe { qwen4_pfx_stage_recurrent(engine, -1); }
                    }
                    if send_ok {
                        if hit_stop {
                            let finish = if eos_hit || stop_hit { "stop" } else { "length" };
                            let _ = pf.req.tx.send(SlotMsg::Done {
                                prompt_tokens: prompt_len, ids: generated, finish: finish.into(), ttft,
                                total: pf.t0.elapsed().as_secs_f64(), prefix_cached: pf.prefix_cached,
                                rounds: 0, al_sum: 0, accepted: 0, drafted: 0,
                                logprobs: pf.logprobs,
                            });
                        } else {
                            let mut seq = pf.ids;
                            if !use_dflash_batch { seq.push(tok0); }
                            slots[ps] = Some(SlotState::Decoding(ActiveSlot {
                                seq, next_tok: tok0, max_seq: pf.max_seq, prompt_len, generated,
                                utf8_pending, gen_text, max_stop_bytes, max_tokens: pf.eff_max,
                                temperature: pf.req.temperature, sampler, stops: pf.req.stops, ignore_eos: pf.req.ignore_eos, alive: pf.req.alive,
                                t0: pf.t0, ttft, prefix_cached: pf.prefix_cached,
                                rounds: 0, al_sum: 0, accepted: 0, drafted: 0,
                                ema: crate::adaptive_depth::EmaAccept::new(0.68, ema_beta_env()),
                                ngram_cooldown: 0,
                                logprobs: pf.logprobs, tx: pf.req.tx,
                            }));
                        }
                    }
                }
            }
            if prefill_tokens_done >= chunk {
                break;
            }
        }

        // Run interleaved decode rounds (4 per prefill chunk while prefill work remains)
        let has_prefill = slots.iter().any(|s| matches!(s, Some(SlotState::Prefilling(_))));
        let decode_rounds = if has_prefill { decode_rounds_env() } else { 1usize };
        for _dr in 0..decode_rounds {
            for s in 0..max_batch {
                if let Some(SlotState::Decoding(st)) = &slots[s] {
                    if !st.alive.load(Ordering::Relaxed) {
                        slots[s] = None;
                    }
                }
            }
            active_ids.clear();
            for s in 0..max_batch {
                if matches!(slots[s], Some(SlotState::Decoding(_))) { active_ids.push(s as i32); }
            }
            if active_ids.is_empty() { break; }
            let b_cnt = active_ids.len();

            if use_dflash_batch {
                let can_k8 = b_cnt <= 32 && active_ids.iter().all(|&sid| {
                    let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                    st.seq.len() + 8 < st.max_seq
                });
                unsafe { qwen4_set_tap(engine, spec.tap); }
                if can_k8 {
                    let mut n_draft = draft_cap();
                    let mut k_draft = if spec.adaptive {
                        let p = if b_cnt > 1 {
                            let sum: f64 = active_ids.iter().map(|&sid| match &slots[sid as usize] {
                                Some(SlotState::Decoding(st)) => st.ema.p,
                                _ => 0.55,
                            }).sum();
                            sum / b_cnt as f64
                        } else {
                            let Some(SlotState::Decoding(st)) = &slots[active_ids[0] as usize] else { unreachable!() };
                            st.ema.p
                        };
                        adaptive_k_for_batch(p, b_cnt)
                    } else { batch_k_cap(b_cnt) };
                    if let Some(fk) = df_force_k_env() {
                        k_draft = fk.saturating_sub(1).min(draft_cap());
                    }
                    let mut k_step = k_draft + 1;
                    let mut m_tot = b_cnt * k_step;
                    pos_arr.clear();
                    drafts_flat.clear();
                    drafts_flat.resize(b_cnt * n_draft, 0i32);
                    tok_out.clear();
                    tok_out.resize(m_tot, 0i32);
                    let mut want_mode = 0i32;
                    let mut used_ngram = false;
                    if gpu_tables_ok {
                        anchor_ids.clear();
                        prev2_pairs.clear();
                        let mut any_sample = false;
                        let mut all_topk128 = true;
                        for &sid in &active_ids {
                            let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                            if st.temperature > 0.0 {
                                any_sample = true;
                                if !st.sampler.can_use_topk128() { all_topk128 = false; }
                            }
                            pos_arr.push(st.seq.len() as i32);
                            anchor_ids.push(st.next_tok as i32);
                            let p2 = prev_of(&st.seq, st.seq.len());
                            prev2_pairs.push(p2[0] as i32);
                            prev2_pairs.push(p2[1] as i32);
                        }
                        want_mode = if !any_sample { 0 } else if all_topk128 { 2 } else { 1 };
                        if b_cnt >= 1 && brane_hybrid_spec_on() {
                            let batch_allow_k15 = b_cnt == 1 || (5..=8).contains(&b_cnt);
                            let mut ng_props: Vec<Option<Vec<i32>>> = Vec::with_capacity(b_cnt);
                            let mut all_hit = true;
                            for &sid in &active_ids {
                                let si = sid as usize;
                                let mut prop = None;
                                if let Some(SlotState::Decoding(sti)) = slots[si].as_mut() {
                                    if sti.ngram_cooldown == 0 {
                                        let allow_k15 = batch_allow_k15 && sti.seq.len() + 16 < sti.max_seq;
                                        sti.seq.push(sti.next_tok);
                                        prop = brane_ngram_propose_adaptive(&sti.seq, k_draft, allow_k15);
                                        sti.seq.pop();
                                    } else {
                                        sti.ngram_cooldown -= 1;
                                    }
                                }
                                if prop.is_none() {
                                    all_hit = false;
                                }
                                ng_props.push(prop);
                            }
                            if all_hit {
                                let ng_k = ng_props.iter().map(|o| o.as_ref().unwrap().len()).min().unwrap();
                                k_draft = ng_k;
                                n_draft = ng_k;
                                k_step = ng_k + 1;
                                m_tot = b_cnt * k_step;
                                drafts_flat.clear();
                                for prop in &ng_props {
                                    drafts_flat.extend_from_slice(&prop.as_ref().unwrap()[..ng_k]);
                                }
                                tok_out.resize(m_tot, 0i32);
                                used_ngram = true;
                            }
                        }
                        let rrc = if used_ngram {
                            let logits_ptr = if want_mode == 1 {
                                let need = m_tot * 248320;
                                if spec_logits_buf.len() < need { spec_logits_buf.resize(need, 0.0); }
                                spec_logits_buf.as_mut_ptr()
                            } else {
                                std::ptr::null_mut()
                            };
                            let (ti_ptr, tv_ptr) = if want_mode == 2 {
                                (spec_top_ids.as_mut_ptr(), spec_top_vals.as_mut_ptr())
                            } else {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            unsafe {
                                qwen4_ngram_batch_verify(
                                    engine, active_ids.as_ptr(), pos_arr.as_ptr(),
                                    anchor_ids.as_ptr(), drafts_flat.as_ptr(), prev2_pairs.as_ptr(),
                                    b_cnt as i32, k_step as i32, tok_out.as_mut_ptr(),
                                    logits_ptr, ti_ptr, tv_ptr, want_mode,
                                )
                            }
                        } else if want_mode == 2 {
                            unsafe {
                                qwen4_dflash_batch_round_topk(
                                    engine, active_ids.as_ptr(), pos_arr.as_ptr(),
                                    anchor_ids.as_ptr(), prev2_pairs.as_ptr(), emb_mask.as_ptr(),
                                    b_cnt as i32, k_step as i32, drafts_flat.as_mut_ptr(), tok_out.as_mut_ptr(),
                                    spec_top_ids.as_mut_ptr(), spec_top_vals.as_mut_ptr(),
                                )
                            }
                        } else {
                            let logits_ptr = if want_mode == 1 {
                                let need = m_tot * 248320;
                                if spec_logits_buf.len() < need { spec_logits_buf.resize(need, 0.0); }
                                spec_logits_buf.as_mut_ptr()
                            } else {
                                std::ptr::null_mut()
                            };
                            unsafe {
                                qwen4_dflash_batch_round(
                                    engine, active_ids.as_ptr(), pos_arr.as_ptr(),
                                    anchor_ids.as_ptr(), prev2_pairs.as_ptr(), emb_mask.as_ptr(),
                                    b_cnt as i32, k_step as i32, drafts_flat.as_mut_ptr(), tok_out.as_mut_ptr(),
                                    logits_ptr, want_mode,
                                )
                            }
                        };
                        if rrc != 0 { panic!("qwen4_dflash_batch_round {rrc} mode={want_mode} ngram={used_ngram}"); }
                    } else {
                        let mut anchor_ids = Vec::with_capacity(b_cnt);
                        let mut emb_a_batch = Vec::with_capacity(b_cnt * 2048);
                        for &sid in &active_ids {
                            let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                            pos_arr.push(st.seq.len() as i32);
                            anchor_ids.push(st.next_tok as i32);
                            emb_a_batch.extend(embed_row(map, &mut open, st.next_tok));
                        }
                        let drc = unsafe {
                            dfa4_draft_batch(
                                b_cnt as i32, active_ids.as_ptr(), pos_arr.as_ptr(), anchor_ids.as_ptr(),
                                emb_a_batch.as_ptr(), emb_mask.as_ptr(), drafts_flat.as_mut_ptr(),
                            )
                        };
                        if drc != 0 { panic!("dfa4_draft_batch {drc}"); }

                        let mut embeds = Vec::with_capacity(m_tot * 2048);
                        let mut ples = Vec::with_capacity(m_tot * 2048);
                        let mut want_logits = false;
                        for (b, &sid) in active_ids.iter().enumerate() {
                            let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                            if st.temperature > 0.0 { want_logits = true; }
                            let mut p2 = prev_of(&st.seq, st.seq.len());
                            let drafts_b = &drafts_flat[b * n_draft..(b * n_draft + k_draft)];
                            let mut round_toks = Vec::with_capacity(k_step);
                            round_toks.push(st.next_tok);
                            for &d in drafts_b { round_toks.push(d as i64); }
                            for &tk in &round_toks {
                                embeds.extend(embed_row(map, &mut open, tk));
                                ples.extend(ple_embed(map, &mut open, meta, tk, p2));
                                p2 = [p2[1], tk];
                            }
                        }
                        want_mode = if want_logits { 1 } else { 0 };
                        let logits_ptr = if want_logits {
                            let need = m_tot * 248320;
                            if spec_logits_buf.len() < need { spec_logits_buf.resize(need, 0.0); }
                            spec_logits_buf.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        };
                        unsafe {
                            qwen4_persist_step_multi_spec(
                                engine, active_ids.as_ptr(), embeds.as_ptr(), ples.as_ptr(), pos_arr.as_ptr(),
                                b_cnt as i32, k_step as i32, tok_out.as_mut_ptr(), logits_ptr,
                                want_mode,
                            );
                        }
                    }

                    let mut commits: Vec<(Vec<i64>, i64)> = Vec::with_capacity(b_cnt);
                    acc_arr.clear();
                    cache_len_arr.clear();
                    for (b, &sid) in active_ids.iter().enumerate() {
                        let Some(SlotState::Decoding(st)) = slots[sid as usize].as_mut() else { unreachable!() };
                        let drafts_b = &drafts_flat[b * n_draft..(b * n_draft + k_draft)];
                        let verified = if st.temperature > 0.0 {
                            if want_mode == 2 {
                                let tids = &spec_top_ids[b * k_step * 128..(b + 1) * k_step * 128];
                                let tvals = &spec_top_vals[b * k_step * 128..(b + 1) * k_step * 128];
                                verify_sample_topk_slice(tids, tvals, drafts_b, k_step, &mut st.sampler)
                            } else {
                                let lslice = &spec_logits_buf[b * k_step * 248320..(b + 1) * k_step * 248320];
                                verify_sample_slice(lslice, drafts_b, k_step, &mut st.sampler)
                            }
                        } else {
                            let oslice = &tok_out[b * k_step..(b + 1) * k_step];
                            verify_greedy(drafts_b, oslice)
                        };
                        let mut commit = Vec::with_capacity(1 + verified.len());
                        commit.push(st.next_tok);
                        commit.extend(verified.into_iter().map(|x| x as i64));
                        let pending_tok = commit.pop().unwrap();
                        let acc_b = commit.len();
                        acc_arr.push(acc_b as i32);
                        cache_len_arr.push(pos_arr[b] + acc_b as i32);
                        commits.push((commit, pending_tok));
                    }

                    unsafe {
                        let er = qwen4_commit_and_extend_multi_spec(
                            engine, active_ids.as_ptr(), pos_arr.as_ptr(), acc_arr.as_ptr(),
                            cache_len_arr.as_ptr(), b_cnt as i32, k_step as i32,
                        );
                        if er != 0 { eprintln!("commit_and_extend {er}"); }
                    }

                    for (b, &sid) in active_ids.iter().enumerate() {
                        let s = sid as usize;
                        let (commit, pending_tok) = std::mem::take(&mut commits[b]);
                        let acc_b = commit.len();
                        let mut finish_now: Option<&'static str> = None;
                        let mut drop_now = false;
                        {
                            let Some(SlotState::Decoding(st)) = slots[s].as_mut() else { unreachable!() };
                            st.seq.extend_from_slice(&commit);
                            st.rounds += 1;
                            st.al_sum += acc_b as u32;
                            st.drafted += k_draft as u32;
                            if used_ngram {
                                if acc_b <= 2 {
                                    st.ngram_cooldown = 4;
                                } else if k_draft > 7 && acc_b <= 4 {
                                    st.ngram_cooldown = 1;
                                }
                            } else if spec.adaptive {
                                st.ema.observe((acc_b - 1) as u32, k_draft as u32);
                            }
                            st.accepted += (acc_b - 1) as u32;
                            for &ntok in commit.iter().skip(1).chain(std::iter::once(&pending_tok)) {
                                let piece = tok.decode_step(ntok as u32, &mut st.utf8_pending);
                                st.generated.push(ntok);
                                let stop_hit = push_and_check_stop(&mut st.gen_text, &piece, &st.stops, st.max_stop_bytes);
                                if st.tx.send(SlotMsg::Token { id: ntok as u32, piece }).is_err() {
                                    drop_now = true;
                                    break;
                                }
                                if (!st.ignore_eos && is_eos(ntok)) || stop_hit {
                                    finish_now = Some("stop");
                                    break;
                                }
                                if st.generated.len() >= st.max_tokens || (!st.ignore_eos && repeat_guard_enabled() && crate::serve::detect_repetition_loop(&st.generated)) {
                                    finish_now = Some("length");
                                    break;
                                }
                            }
                            if !drop_now && finish_now.is_none() {
                                st.next_tok = pending_tok;
                            }
                        }
                        if drop_now {
                            slots[s] = None;
                        } else if let Some(fin) = finish_now {
                            let Some(SlotState::Decoding(st)) = slots[s].take() else { unreachable!() };
                            let total = st.t0.elapsed().as_secs_f64();
                            let _ = st.tx.send(SlotMsg::Done {
                                prompt_tokens: st.prompt_len, ids: st.generated, finish: fin.into(), ttft: st.ttft,
                                total, prefix_cached: st.prefix_cached,
                                rounds: st.rounds, al_sum: st.al_sum, accepted: st.accepted, drafted: st.drafted,
                                logprobs: st.logprobs,
                            });
                        }
                    }
                } else {
                    let mut pos_arr = Vec::with_capacity(b_cnt);
                    let mut tok_out = vec![0i32; b_cnt];
                    let mut want_mode = 0i32;
                    if gpu_tables_ok {
                        let mut tok_ids = Vec::with_capacity(b_cnt);
                        let mut prev2_pairs = Vec::with_capacity(b_cnt * 2);
                        let mut any_sample = false;
                        let mut all_topk128 = true;
                        for &sid in &active_ids {
                            let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                            if st.temperature > 0.0 {
                                any_sample = true;
                                if !st.sampler.can_use_topk128() { all_topk128 = false; }
                            }
                            let pos = st.seq.len();
                            let p2 = prev_of(&st.seq, st.seq.len());
                            pos_arr.push(pos as i32);
                            tok_ids.push(st.next_tok as i32);
                            prev2_pairs.push(p2[0] as i32);
                            prev2_pairs.push(p2[1] as i32);
                        }
                        want_mode = if !any_sample { 0 } else if all_topk128 { 2 } else { 1 };
                        let rc = if want_mode == 2 {
                            unsafe {
                                qwen4_persist_step_multi_spec_gpu_topk(
                                    engine, active_ids.as_ptr(), pos_arr.as_ptr(),
                                    tok_ids.as_ptr(), prev2_pairs.as_ptr(), b_cnt as i32,
                                    tok_out.as_mut_ptr(), spec_top_ids.as_mut_ptr(), spec_top_vals.as_mut_ptr(),
                                )
                            }
                        } else {
                            unsafe {
                                qwen4_persist_step_multi_spec_gpu(
                                    engine, active_ids.as_ptr(), pos_arr.as_ptr(),
                                    tok_ids.as_ptr(), prev2_pairs.as_ptr(), b_cnt as i32,
                                    tok_out.as_mut_ptr(),
                                    if want_mode == 1 { logits_buf.as_mut_ptr() } else { std::ptr::null_mut() },
                                    want_mode,
                                )
                            }
                        };
                        if rc != 0 { panic!("qwen4_persist_step_multi_spec_gpu {rc}"); }
                    } else {
                        let mut embeds = Vec::with_capacity(b_cnt * 2048);
                        let mut ples = Vec::with_capacity(b_cnt * 2048);
                        let mut want_logits = false;
                        for &sid in &active_ids {
                            let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                            if st.temperature > 0.0 { want_logits = true; }
                            let pos = st.seq.len();
                            let p2 = prev_of(&st.seq, st.seq.len());
                            embeds.extend(embed_row(map, &mut open, st.next_tok));
                            ples.extend(ple_embed(map, &mut open, meta, st.next_tok, p2));
                            pos_arr.push(pos as i32);
                        }
                        want_mode = if want_logits { 1 } else { 0 };
                        unsafe {
                            qwen4_persist_step_multi_spec(
                                engine, active_ids.as_ptr(), embeds.as_ptr(), ples.as_ptr(), pos_arr.as_ptr(),
                                b_cnt as i32, 1, tok_out.as_mut_ptr(),
                                if want_logits { logits_buf.as_mut_ptr() } else { std::ptr::null_mut() },
                                want_mode,
                            );
                        }
                    }
                    unsafe {
                        let acc_arr = vec![1i32; b_cnt];
                        let cache_len_arr: Vec<i32> = pos_arr.iter().map(|&p| p + 1).collect();
                        let er = qwen4_commit_and_extend_multi_spec(
                            engine, active_ids.as_ptr(), pos_arr.as_ptr(), acc_arr.as_ptr(),
                            cache_len_arr.as_ptr(), b_cnt as i32, 1,
                        );
                        if er != 0 { eprintln!("commit_and_extend k1 {er}"); }
                    }
                    for (b, &sid) in active_ids.iter().enumerate() {
                        let s = sid as usize;
                        let mut finish_now: Option<&'static str> = None;
                        let mut drop_now = false;
                        {
                            let Some(SlotState::Decoding(st)) = slots[s].as_mut() else { unreachable!() };
                            st.seq.push(st.next_tok);
                            let ntok = if st.temperature > 0.0 {
                                if want_mode == 2 {
                                    st.sampler.sample_sparse(&spec_top_ids[b * 128..(b + 1) * 128], &spec_top_vals[b * 128..(b + 1) * 128]) as i64
                                } else {
                                    let row = &logits_buf[b * 248320..(b + 1) * 248320];
                                    st.sampler.sample(row) as i64
                                }
                            } else {
                                tok_out[b] as i64
                            };
                            st.rounds += 1;
                            st.al_sum += 1;
                            let piece = tok.decode_step(ntok as u32, &mut st.utf8_pending);
                            st.generated.push(ntok);
                            let stop_hit = push_and_check_stop(&mut st.gen_text, &piece, &st.stops, st.max_stop_bytes);
                            if st.tx.send(SlotMsg::Token { id: ntok as u32, piece }).is_err() {
                                drop_now = true;
                            } else if (!st.ignore_eos && is_eos(ntok)) || stop_hit {
                                finish_now = Some("stop");
                            } else if st.generated.len() >= st.max_tokens || (!st.ignore_eos && repeat_guard_enabled() && crate::serve::detect_repetition_loop(&st.generated)) {
                                finish_now = Some("length");
                            } else {
                                st.next_tok = ntok;
                            }
                        }
                        if drop_now {
                            slots[s] = None;
                        } else if let Some(fin) = finish_now {
                            let Some(SlotState::Decoding(st)) = slots[s].take() else { unreachable!() };
                            let total = st.t0.elapsed().as_secs_f64();
                            let _ = st.tx.send(SlotMsg::Done {
                                prompt_tokens: st.prompt_len, ids: st.generated, finish: fin.into(), ttft: st.ttft,
                                total, prefix_cached: st.prefix_cached,
                                rounds: st.rounds, al_sum: st.al_sum, accepted: st.accepted, drafted: st.drafted,
                                logprobs: st.logprobs,
                            });
                        }
                    }
                }
            } else {
                let mut embeds: Vec<f32> = Vec::with_capacity(b_cnt * 2048);
                let mut ples: Vec<f32> = Vec::with_capacity(b_cnt * 2048);
                let mut pos_arr: Vec<i32> = Vec::with_capacity(b_cnt);
                let mut want_logits = false;
                for &sid in &active_ids {
                    let Some(SlotState::Decoding(st)) = &slots[sid as usize] else { unreachable!() };
                    let pos = st.seq.len() - 1;
                    let cur_tok = st.seq[pos];
                    embeds.extend(embed_row(map, &mut open, cur_tok));
                    ples.extend(ple_embed(map, &mut open, meta, cur_tok, prev_of(&st.seq, pos)));
                    pos_arr.push(pos as i32);
                    if st.temperature > 0.0 { want_logits = true; }
                }
                let mut tok_out = vec![0i32; b_cnt];
                unsafe {
                    qwen4_persist_step_multi_slot(
                        engine, active_ids.as_ptr(), embeds.as_ptr(), ples.as_ptr(), pos_arr.as_ptr(),
                        b_cnt as i32, tok_out.as_mut_ptr(),
                        if want_logits { logits_buf.as_mut_ptr() } else { std::ptr::null_mut() },
                        if want_logits { 1 } else { 0 },
                    );
                }
                for (idx, &sid) in active_ids.iter().enumerate() {
                    let s = sid as usize;
                    let mut finish_now: Option<&'static str> = None;
                    let mut drop_now = false;
                    {
                        let Some(SlotState::Decoding(st)) = slots[s].as_mut() else { unreachable!() };
                        let next_tok = if st.temperature > 0.0 {
                            let row = &logits_buf[idx * 248320..(idx + 1) * 248320];
                            st.sampler.sample(row) as i64
                        } else {
                            tok_out[idx] as i64
                        };
                        let piece = tok.decode_step(next_tok as u32, &mut st.utf8_pending);
                        st.generated.push(next_tok);
                        let stop_hit = push_and_check_stop(&mut st.gen_text, &piece, &st.stops, st.max_stop_bytes);
                        if st.tx.send(SlotMsg::Token { id: next_tok as u32, piece }).is_err() {
                            drop_now = true;
                        } else if (!st.ignore_eos && is_eos(next_tok)) || stop_hit {
                            finish_now = Some("stop");
                        } else if st.generated.len() >= st.max_tokens || (!st.ignore_eos && repeat_guard_enabled() && crate::serve::detect_repetition_loop(&st.generated)) {
                            finish_now = Some("length");
                        } else {
                            st.seq.push(next_tok);
                        }
                    }
                    if drop_now {
                        slots[s] = None;
                    } else if let Some(fin) = finish_now {
                        let Some(SlotState::Decoding(st)) = slots[s].take() else { unreachable!() };
                        let total = st.t0.elapsed().as_secs_f64();
                        let _ = st.tx.send(SlotMsg::Done {
                            prompt_tokens: st.prompt_len, ids: st.generated, finish: fin.into(), ttft: st.ttft, total,
                            prefix_cached: st.prefix_cached, rounds: 0, al_sum: 0, accepted: 0, drafted: 0,
                            logprobs: st.logprobs,
                        });
                    }
                }
            }

            if slots.iter().any(|s| s.is_none()) {
                while let Ok(req) = q_rx.try_recv() {
                    pending.push_back(req);
                }
                if !pending.is_empty() {
                    break;
                }
            }
        }
    }
}

pub fn serve(args: &[String]) {
    let mut model = String::new();
    let mut dense = "fp8-selective".to_string();
    let mut host = "0.0.0.0".to_string();
    let mut port = 8000u16;
    let mut name = "Qwen4-35B-A3B".to_string();
    let mut spec = spec_off();
    spec.lossless = false;
    let mut ple_mode = -1i32;
    let mut cuda_graph = 1i32;
    let mut profile = 0i32;
    let mut max_batch = 1usize;
    let mut slot_max_seq = 16384usize;
    let mut loop_depth = 1usize;
    let mut loop_cd_omega = 0.0f32;
    let mut loop_cd_ref = 0usize;  // 0 = prev pass, 1 = first pass
    let mut loop_zero = false;
    let mut loop_dir = String::new();
    let mut loop_depth_bumped = false;
    let mut ssm_dtype = "bf16".to_string();
    let mut hc_bf16 = false;
    let mut lm_head_mode = 0i32;
    let mut fp8_act = false;
    let mut moe_mode = 0i32;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { model = args[i + 1].clone(); i += 2; }
            "--dense" => { dense = args[i + 1].clone(); i += 2; }
            "--host" => { host = args[i + 1].clone(); i += 2; }
            "--port" => { port = args[i + 1].parse().unwrap(); i += 2; }
            "--max-batch" => { max_batch = args[i + 1].parse::<usize>().unwrap().clamp(1, 32); i += 2; }
            "--slot-max-seq" => { slot_max_seq = args[i + 1].parse::<usize>().unwrap().clamp(1024, SLOT0_MAX_SEQ); i += 2; }
            "--served-model-name" => { name = args[i + 1].clone(); i += 2; }
            "--spec" => {
                spec.kind = match args[i + 1].as_str() {
                    "off" => 0,
                    "mtp" => 1,
                    "dflash2" => 2,
                    "ngram" => 3,
                    other => panic!("--spec {other}"),
                };
                i += 2;
            }
            "--num-spec" => { spec.num_spec = args[i + 1].parse().unwrap(); i += 2; }
            "--adaptive-depth" => { spec.adaptive = true; i += 1; }
            "--mtp-fp8" => { set_mtp_fp8(true); i += 1; }
            "--mtp-a4-head" => { set_mtp_a4(args[i + 1].parse::<i32>().unwrap_or(1) != 0); i += 2; }
            "--mtp-span" => { set_mtp_span(args[i + 1].parse::<i32>().unwrap_or(0) != 0); i += 2; }
            "--prefill-chunk" => { set_prefill_chunk(args[i + 1].parse::<usize>().unwrap_or(1024)); i += 2; }
            "--dflash-mode" => { spec.dflash_a4 = dflash_mode_id(&args[i + 1]); i += 2; }
            "--dflash-span" => { spec.dflash_span = args[i + 1].parse().unwrap(); i += 2; }
            "--prefix-cache-gb" => {
                let gb: f64 = args[i + 1].parse().unwrap();
                let bytes = if gb <= 0.0 { 0 } else { (gb * 1024.0 * 1024.0 * 1024.0) as u64 };
                PREFIX_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
                i += 2;
            }
            "--dflash-tap" => { spec.tap = tap_id(&args[i + 1]); i += 2; }
            "--ple-ram" => { ple_mode = 1; i += 1; }
            "--ple-disk" => { ple_mode = 0; i += 1; }
            "--cuda-graph" => { cuda_graph = 1; i += 1; }
            "--no-cuda-graph" => { cuda_graph = 0; i += 1; }
            "--profile-stages" => { profile = 1; i += 1; }
            "--loop-depth" => { loop_depth = args[i + 1].parse::<usize>().unwrap().clamp(1, 4); loop_depth_bumped = true; i += 2; }
            "--loop-dir" => { loop_dir = args[i + 1].clone(); i += 2; }
            "--loop-cd-omega" => { loop_cd_omega = args[i + 1].parse::<f32>().unwrap(); i += 2; }
            "--loop-cd-ref" => {
                loop_cd_ref = match args[i + 1].as_str() {
                    "prev" => 0usize,
                    "first" => 1usize,
                    other => panic!("--loop-cd-ref {other} (prev|first)"),
                };
                i += 2;
            }
            "--loop-zero" => { loop_zero = true; i += 1; }
            "--ssm-dtype" => { ssm_dtype = args[i + 1].clone(); i += 2; }
            "--hc-bf16" => { hc_bf16 = true; i += 1; }
            "--fp8-act" => { fp8_act = true; i += 1; }
            "--moe-mode" => {
                moe_mode = match args[i + 1].as_str() {
                    "w4a4" => 1,
                    "w4a4-hybrid" => 2,
                    "w4a16" => 0,
                    other => panic!("--moe-mode must be w4a4, w4a4-hybrid, or w4a16, got {other}"),
                };
                i += 2;
            }
            "--lm-head" => {
                lm_head_mode = match args[i + 1].as_str() {
                    "fp8" => 0,
                    "a4" => 1,
                    "a4-span" => 2,
                    other => panic!("--lm-head must be fp8, a4, or a4-span, got {other}"),
                };
                i += 2;
            }
            other => panic!("unknown flag {other}"),
        }
    }
    if model.is_empty() { panic!("--model required"); }
    let ssm_bf16 = match ssm_dtype.as_str() {
        "bf16" => 1i32,
        "fp32" => 0i32,
        other => panic!("--ssm-dtype must be bf16 or fp32, got {other}"),
    };
    unsafe {
        qwen4_set_ssm_bf16(ssm_bf16); qwen4_set_hc_fp8(if hc_bf16 { 0 } else { 1 });
        qwen4_set_w8a8(if fp8_act { 1 } else { 0 });
        qwen4_hc_set_w8a8(if fp8_act { 1 } else { 0 });
        qwen4_set_moe_w4a4(moe_mode);
    }
    eprintln!("W8A8_ACT {} MOE_W4A4 {}", if fp8_act { 1 } else { 0 }, moe_mode);
    if profile != 0 { cuda_graph = 0; }
    if max_batch > 32 && spec.kind == 2 && spec.dflash_a4 > 0 {
        panic!("--spec dflash2 with --max-batch > 32 is not supported (max_batch<=32)");
    }
    // qwen4-loop-v1 adapter checkpoint (--loop-dir).
    let mut loop_ckpt: Option<LoopCheckpoint> = None;
    if !loop_dir.is_empty() {
        let cp = load_loop_checkpoint(Path::new(&loop_dir));
        if !loop_depth_bumped {
            loop_depth = cp.config.passes.min(4);
        }
        eprintln!("LOOP_DIR {loop_dir} depth {loop_depth} passes {} lora_entries {} config {:?}", cp.config.passes, cp.lora.entries.len(), cp.config.lora_targets);
        loop_ckpt = Some(cp);
    }
    if loop_depth > 1 {
        if max_batch > 1 {
            panic!("--loop-depth > 1 is not supported with --max-batch > 1 yet (B=4 wiring pending; use --max-batch 1)");
        }
        if spec.kind != 0 {
            panic!("--loop-depth > 1 requires --spec off (spec + loop not wired yet)");
        }
        cuda_graph = 0;
        // Per-pass L24..35 buffers (passes 1..R-1) are not restored from the prefix
        // cache; disable prefix reuse for loop mode to keep passes consistent.
        if prefix_budget() > 0 {
            eprintln!("WARN: prefix cache disabled with --loop-depth > 1");
            PREFIX_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let fp8 = match dense.as_str() {
        "bf16" => false,
        "fp8-selective" => true,
        other => panic!("--dense must be bf16 or fp8-selective, got {other}"),
    };
    let model_path = Path::new(&model);
    let map = index_model(model_path);
    let (engine, merged_n) = load_engine(model_path, &map, fp8, loop_ckpt.as_ref().map(|c| &c.lora));
    eprintln!("LOOP_LORA_MERGED count {merged_n}");
    if loop_depth > 1 {
        unsafe { qwen4_persist_init_loop(engine, loop_depth as i32, loop_cd_omega, loop_cd_ref as i32, loop_zero as i32); }
    }
    if let Some(cp) = loop_ckpt.as_ref() {
        for (qi, entry) in cp.entries.iter().enumerate() {
            let pass_idx = qi + 1;
            if pass_idx < loop_depth {
                unsafe {
                    qwen4_persist_upload_loop_entry(
                        engine, pass_idx as i32,
                        entry.gs.as_ptr(), entry.gm.as_ptr(), entry.a.as_ptr(), entry.b.as_ptr(),
                        entry.entry_rank as i32, entry.delta_rms_match as i32,
                    );
                }
            }
        }
    }
    if max_batch > 1 {
        unsafe { qwen4_persist_init_slots(engine, max_batch as i32, slot_max_seq as i32); }
    }
    unsafe { qwen4_bench_fp8_m1(engine); qwen4_lm_a4_set(lm_head_mode); }
    if lm_head_mode > 0 {
        let rc = unsafe { qwen4_lm_a4_prepare() };
        if rc != 0 { panic!("qwen4_lm_a4_prepare {rc}"); }
    }
    unsafe { qwen4_set_profile(profile); qwen4_set_cuda_graph(cuda_graph); }
    let (free1, total1) = cuda_mem();
    eprintln!("CUDA_AFTER free_gib {free1:.2} total_gib {total1:.2} memavail_gib {:.2}", mem_available_gib());
    prepare_draft(spec);
    if max_batch > 1 && spec.kind == 2 && spec.dflash_a4 > 0 {
        let rc = unsafe { dfa4_init_slots(max_batch as i32, slot_max_seq as i32) };
        if rc != 0 { panic!("dfa4_init_slots {rc}"); }
    }
    install_ple(&map, ple_mode);
    let meta = load_ple_meta(&map);
    let tok = Arc::new(Tokenizer::load(model_path.join("tiktoken.model")).unwrap());
    let listener = TcpListener::bind(format!("{host}:{port}")).unwrap();
    eprintln!("SERVE {host}:{port} model {name} dense {dense} ssm {ssm_dtype} spec {} tap {} prefix_bytes {} max_batch {max_batch} loop_depth {loop_depth} cd_omega {loop_cd_omega:.3} cd_ref {loop_cd_ref} loop_zero {}", spec_name(spec.kind), tap_name(spec.tap), prefix_budget(), loop_zero as i32);
    if max_batch > 1 {
        serve_batched(listener, engine, &map, &meta, Arc::clone(&tok), &name, max_batch, slot_max_seq, spec);
        return;
    }
    for conn in listener.incoming() {
        match conn {
            Ok(sock) => handle_client(sock, engine, &map, &meta, &tok, &name, spec),
            Err(err) => eprintln!("accept {err}"),
        }
    }
}

// ---- qwen4-loop-v1 Stem Dumper ---------------------------------------------
// Runs the Stem L0..23 (no Loop Core, no Coda, no LM head) for each JSONL
// record and writes the Contract B binary:
//   header: b"Q4ST0001" | num_samples u32 LE | hidden4 u32 LE (8192)
//   per sample: sample_id u32 | seq_len u32 | prompt_len u32 |
//               ids[seq_len] i32 LE | anchor_bf16[seq_len * 8192] u16 LE.

struct StemRecord {
    id: i64,
    prompt_len: usize,
    ids: Vec<i64>,
    anchor: Vec<u16>,
}

fn write_stem_binary(path: &Path, records: &[StemRecord]) {
    let file_name = path.file_name().unwrap().to_string_lossy().to_string();
    let tmp = path.with_file_name(format!("{file_name}.tmp"));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"Q4ST0001");
    bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&8192u32.to_le_bytes());
    for r in records {
        bytes.extend_from_slice(&(r.id as u32).to_le_bytes());
        bytes.extend_from_slice(&(r.ids.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(r.prompt_len as u32).to_le_bytes());
        for &id in &r.ids {
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        for &v in &r.anchor {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&tmp, &bytes).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn json_int_list(values: &[i64]) -> String {
    let mut out = String::new();
    for (i, v) in values.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&v.to_string());
    }
    out
}

fn encode_stem_seq(tok: &Tokenizer, prompt: &str, answer: &str) -> (Vec<i64>, usize) {
    let prompt_ids = tok.encode(prompt).unwrap();
    let ans_ids = tok.encode(answer).unwrap();
    let prompt_len = prompt_ids.len();
    let mut seq: Vec<i64> = prompt_ids.iter().map(|&x| x as i64).collect();
    seq.extend(ans_ids.iter().map(|&x| x as i64));
    (seq, prompt_len)
}

fn stem_chunks(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta,
    seq: &[i64], prefill_chunk: usize,
    out: &mut Vec<u16>,
) {
    let mut pos = 0usize;
    while pos < seq.len() {
        let m = (seq.len() - pos).min(prefill_chunk);
        let mut embeds = Vec::with_capacity(m * 2048);
        let mut ples = Vec::with_capacity(m * 2048);
        for i in 0..m {
            let t = pos + i;
            embeds.extend(embed_row(map, open, seq[t]));
            ples.extend(ple_embed(map, open, meta, seq[t], prev_of(seq, t)));
        }
        let mut chunk = vec![0u16; m * 8192];
        unsafe {
            qwen4_persist_step_stem(p, embeds.as_ptr(), ples.as_ptr(), pos as i32, m as i32, chunk.as_mut_ptr());
        }
        out[pos * 8192..(pos + m) * 8192].copy_from_slice(&chunk);
        pos += m;
    }
}

fn full_chunks(
    p: *mut Persist, map: &HashMap<String, Loc>, open: &mut HashMap<String, File>, meta: &PleMeta,
    seq: &[i64], _prefill_chunk: usize,
) -> Vec<i64> {
    let mut argmax: Vec<i64> = Vec::new();
    let mut pos = 0usize;
    while pos < seq.len() {
        let m = (seq.len() - pos).min(8);
        let mut embeds = Vec::with_capacity(m * 2048);
        let mut ples = Vec::with_capacity(m * 2048);
        for i in 0..m {
            let t = pos + i;
            embeds.extend(embed_row(map, open, seq[t]));
            ples.extend(ple_embed(map, open, meta, seq[t], prev_of(seq, t)));
        }
        let mut tok_out = vec![0i32; m];
        let mut st = [0f32; 6];
        unsafe {
            qwen4_persist_step_batch(p, embeds.as_ptr(), ples.as_ptr(), pos as i32, m as i32, tok_out.as_mut_ptr(), st.as_mut_ptr(), 2);
        }
        argmax.extend(tok_out.iter().map(|&x| x as i64));
        pos += m;
    }
    argmax
}

pub fn dump_stem(args: &[String]) {
    let mut model = String::new();
    let mut dense = "bf16".to_string();
    let mut ple_mode = -1i32;
    let mut prefill_chunk = 1024usize;
    let mut input_jsonl = String::new();
    let mut out_bin = String::new();
    let mut sample0_out = String::new();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { model = args[i + 1].clone(); i += 2; }
            "--dense" => { dense = args[i + 1].clone(); i += 2; }
            "--ple-ram" => { ple_mode = 1; i += 1; }
            "--ple-disk" => { ple_mode = 0; i += 1; }
            "--in" => { input_jsonl = args[i + 1].clone(); i += 2; }
            "--out" => { out_bin = args[i + 1].clone(); i += 2; }
            "--sample0-out" => { sample0_out = args[i + 1].clone(); i += 2; }
            "--prefill-chunk" => { prefill_chunk = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("unknown flag {other}"),
        }
    }
    if model.is_empty() { panic!("--model required"); }
    if input_jsonl.is_empty() { panic!("--in required"); }
    if out_bin.is_empty() { panic!("--out required"); }
    let fp8 = match dense.as_str() {
        "bf16" => false,
        "fp8-selective" => true,
        other => panic!("--dense must be bf16 or fp8-selective, got {other}"),
    };
    let model_path = Path::new(&model);
    let map = index_model(model_path);
    install_ple(&map, ple_mode);
    let (engine, _merged) = load_engine(model_path, &map, fp8, None);
    let meta = load_ple_meta(&map);
    let tok = Tokenizer::load(model_path.join("tiktoken.model")).unwrap();
    let text = std::fs::read_to_string(&input_jsonl).unwrap();
    let mut records: Vec<(i64, String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let j = super::parse_json(line);
        let id = j.get("id").and_then(|v| v.num()).map(|n| n as i64).unwrap();
        let prompt = j.get("prompt").and_then(|v| v.str()).unwrap().to_string();
        let answer = j.get("answer").and_then(|v| v.str()).unwrap().to_string();
        records.push((id, prompt, answer));
    }
    let mut open = HashMap::new();
    let mut out_records: Vec<StemRecord> = Vec::new();
    for (id, prompt, answer) in &records {
        let (seq, prompt_len) = encode_stem_seq(&tok, prompt, answer);
        unsafe { qwen4_persist_reset(engine); }
        let mut anchor = vec![0u16; seq.len() * 8192];
        stem_chunks(engine, &map, &mut open, &meta, &seq, prefill_chunk, &mut anchor);
        out_records.push(StemRecord { id: *id, prompt_len, ids: seq, anchor });
    }
    write_stem_binary(Path::new(&out_bin), &out_records);
    eprintln!("DUMP_STEM records {} out {out_bin}", out_records.len());

    if !sample0_out.is_empty() {
        if records.is_empty() {
            panic!("--sample0-out requires at least one record");
        }
        let (id, prompt, answer) = &records[0];
        let (seq, prompt_len) = encode_stem_seq(&tok, prompt, answer);
        unsafe { qwen4_persist_reset(engine); }
        let argmax = full_chunks(engine, &map, &mut open, &meta, &seq, prefill_chunk);
        let json = format!(
            "{{\"id\": {}, \"prompt_len\": {}, \"ids\": [{}], \"argmax\": [{}]}}",
            id, prompt_len, json_int_list(&seq), json_int_list(&argmax),
        );
        std::fs::write(&sample0_out, &json).unwrap();
        eprintln!("DUMP_STEM_SAMPLE0 id {id} prompt_len {prompt_len} positions {} out {sample0_out}", seq.len());
    }
}


#[cfg(test)]
mod stage3b_graph_key_tests {
    /// Replication of the decode-round graph key in cuda/step_batch.cu
    /// (`int key = (B & 63) | (((p->tap_mode + 2) & 15) << 6) | ((regime & 1) << 10)
    ///                        | ((want_logits & 3) << 11) | ((k_step & 31) << 13);`)
    /// after the Sprint 3B bitmask fix. Byte-faithful: B uses bits 0-5,
    /// tap uses bits 6-9, regime bit 10, want_logits bits 11-12, k_step bits 13-17.
    fn round_key(b: u32, tap: u32, regime: u32, want: u32, k_step: u32) -> u32 {
        (b & 63)
            | (((tap + 2) & 15) << 6)
            | ((regime & 1) << 10)
            | ((want & 3) << 11)
            | ((k_step & 31) << 13)
    }

    #[test]
    fn key_ok_for_k_step_up_to_16() {
        // every (B, tap, regime, want, k_step) combo must be unique
        for b in 1..=16usize {
            for tap in 0..=5usize {
                for regime in 0..=1usize {
                    for want in 0..=2usize {
                        for k_step in 1..=16usize {
                            let key = round_key(b as u32, tap as u32, regime as u32, want as u32, k_step as u32);
                            let b_bits = key & 63;
                            assert_eq!(b_bits as usize, b, "B bits wrong for key {key:#x}");
                            let tap_bits = (key >> 6) & 15;
                            assert_eq!(tap_bits as usize, (tap + 2) & 15, "tap bits wrong for key {key:#x}");
                            let k_bits = (key >> 13) & 31;
                            assert_eq!(k_bits as usize, k_step, "k_step bits wrong for key {key:#x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn key_uniqueness_full_grid() {
        let mut seen = std::collections::HashSet::new();
        for b in 1..=16usize {
            for tap in 0..=5usize {
                for regime in 0..=1usize {
                    for want in 0..=2usize {
                        for k_step in 1..=16usize {
                            let key = round_key(b as u32, tap as u32, regime as u32, want as u32, k_step as u32);
                            assert!(seen.insert(key), "collision on key {key:#x} (b={b} tap={tap} regime={regime} want={want} k_step={k_step})");
                        }
                    }
                }
            }
        }
        assert_eq!(seen.len(), 16 * 6 * 2 * 3 * 16, "expected unique keys");
    }

    #[test]
    fn snap_grid_matches_original_behavior_for_default_cap() {
        // Snap grid {3,5,7} (default cap 7) reproduces the legacy snap rules
        // (k<4→3, k<6→5, else 7) exactly.
        let grid: Vec<usize> = vec![3, 5, 7];
        let pick = |k: usize| grid.iter().copied().find(|&g| g >= k).unwrap_or(3);
        let legacy = |k: usize| if k < 4 { 3 } else if k < 6 { 5 } else { 7 };
        for k in 3..=7usize { assert_eq!(pick(k), legacy(k), "grid must match legacy rule for k={k}"); }
        // extended grid {3,5,7,11,15}
        let grid16: Vec<usize> = vec![3, 5, 7, 11, 15];
        let pick16 = |k: usize| grid16.iter().copied().find(|&g| g >= k).unwrap_or(3);
        for k in 3..=15usize { assert!(pick16(k) >= k && pick16(k) <= 15); }
    }
}
