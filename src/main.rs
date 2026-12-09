use std::env;
use std::fs;
use std::path::Path;

mod adaptive_depth;
mod cascade;
mod generate;
mod prefix_cache;
mod ngram_draft;
mod serve;
mod tokenizer;

// ==============================================================
// Minimal JSON parser (objects, arrays, strings, numbers, bools)
// ==============================================================
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a [u8]) -> Self {
        Parser { s, i: 0 }
    }
    fn skip_ws(&mut self) {
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
                self.i += 1;
            } else {
                break;
            }
        }
    }
    fn peek(&self) -> Option<u8> {
        if self.i < self.s.len() {
            Some(self.s[self.i])
        } else {
            None
        }
    }
    fn value(&mut self) -> Json {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Json::Str(self.string()),
            Some(b't') => {
                self.expect("true");
                Json::Bool(true)
            }
            Some(b'f') => {
                self.expect("false");
                Json::Bool(false)
            }
            Some(b'n') => {
                self.expect("null");
                Json::Null
            }
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            _ => panic!("unexpected char at byte {}: {:?}", self.i, self.peek()),
        }
    }
    fn expect(&mut self, word: &str) {
        let bytes = word.as_bytes();
        if self.s[self.i..].starts_with(bytes) {
            self.i += bytes.len();
        } else {
            panic!("expected '{}' at byte {}", word, self.i);
        }
    }
    fn number(&mut self) -> Json {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || c == b'+' || c == b'-' {
                self.i += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).unwrap();
        Json::Num(text.parse::<f64>().unwrap())
    }
    fn string(&mut self) -> String {
        // caller has peeked a '"'
        self.i += 1;
        let mut out = String::new();
        loop {
            if self.i >= self.s.len() {
                panic!("unterminated string");
            }
            let c = self.s[self.i];
            if c == b'"' {
                self.i += 1;
                return out;
            }
            if c == b'\\' {
                self.i += 1;
                if self.i >= self.s.len() {
                    panic!("bad escape");
                }
                let e = self.s[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).unwrap();
                        let cp = u32::from_str_radix(hex, 16).unwrap();
                        self.i += 4;
                        if (0xD800..=0xDBFF).contains(&cp)
                            && self.i + 6 <= self.s.len()
                            && self.s[self.i] == b'\\'
                            && self.s[self.i + 1] == b'u'
                        {
                            if let Ok(hex2) = std::str::from_utf8(&self.s[self.i + 2..self.i + 6]) {
                                if let Ok(cp2) = u32::from_str_radix(hex2, 16) {
                                    if (0xDC00..=0xDFFF).contains(&cp2) {
                                        self.i += 6;
                                        let combined = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00);
                                        out.push(char::from_u32(combined).unwrap_or('\u{fffd}'));
                                        continue;
                                    }
                                }
                            }
                        }
                        out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                    }
                    _ => panic!("unknown escape {:?}", e as char),
                }
                continue;
            }
            // UTF-8 passthrough
            let mut len = 1;
            if c >= 0xF0 {
                len = 4;
            } else if c >= 0xE0 {
                len = 3;
            } else if c >= 0xC0 {
                len = 2;
            }
            let slice = &self.s[self.i..self.i + len];
            out.push_str(std::str::from_utf8(slice).unwrap());
            self.i += len;
        }
    }
    fn array(&mut self) -> Json {
        self.i += 1; // consume '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                return Json::Arr(items);
            }
            items.push(self.value());
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.i += 1;
                continue;
            }
            if self.peek() == Some(b']') {
                self.i += 1;
                return Json::Arr(items);
            }
            panic!("expected comma or right-bracket at {}", self.i);
        }
    }
    fn object(&mut self) -> Json {
        self.i += 1; // consume '{'
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Json::Obj(items);
            }
            self.skip_ws();
            let key = self.string();
            self.skip_ws();
            if self.peek() != Some(b':') {
                panic!("expected ':' at {}", self.i);
            }
            self.i += 1;
            let val = self.value();
            items.push((key, val));
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.i += 1;
                continue;
            }
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Json::Obj(items);
            }
            panic!("expected comma or right-brace at {}", self.i);
        }
    }
}

fn parse_json(s: &str) -> Json {
    let mut p = Parser::new(s.as_bytes());
    let v = p.value();
    p.skip_ws();
    if p.i != p.s.len() {
        panic!("trailing data at {}", p.i);
    }
    v
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn arr(&self) -> Option<&Vec<Json>> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn num(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
}

// ==============================================================
// Inspect
// ==============================================================

fn dtype_size(dtype: &str) -> u64 {
    match dtype {
        "F64" => 8,
        "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E4M3FN" | "F8_E5M2" | "I8" | "U8" | "BOOL" | "F4" | "I4" | "U4" => 1,
        _ => 0,
    }
}

fn classify(key: &str) -> &'static str {
    if key.starts_with("model.visual") {
        return "visual";
    }
    if key.contains("embed_tokens") {
        return "embed_tokens";
    }
    if key.contains("lm_head") {
        return "lm_head";
    }
    if key.contains("hyper_connection_mixer") {
        return "hyper_connection_mixer";
    }
    if key.contains("linear_attn") {
        return "linear_attn";
    }
    if key.contains("self_attn") {
        return "self_attn";
    }
    if key.contains("ple") {
        return "ple";
    }
    if key.contains(".mlp.experts.") {
        return "mlp.experts";
    }
    if key.contains("shared_expert") {
        return "mlp.shared_expert";
    }
    if key.contains("mtp") {
        return "mtp";
    }
    if key.contains("hyper_connection") {
        return "hyper_connection";
    }
    if key.contains("mlp.gate") {
        return "mlp.gate/router";
    }
    "other"
}

struct ComponentStat {
    tensors: usize,
    bytes: u64,
    sample_key: String,
}

impl ComponentStat {
    fn new() -> Self {
        ComponentStat { tensors: 0, bytes: 0, sample_key: String::new() }
    }
}

fn inspect(model_dir: &Path) {
    let mut files: Vec<_> = fs::read_dir(model_dir)
        .expect("cannot read model dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "safetensors").unwrap_or(false))
        .collect();
    files.sort();
    println!("== model dir: {}", model_dir.display());
    println!("== safetensors shards: {}", files.len());

    let mut comps: Vec<(&'static str, ComponentStat)> = Vec::new();
    let mut seen: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();

    let mut embed_shape: Vec<u64> = Vec::new();
    let mut lm_head_shape: Vec<u64> = Vec::new();
    let mut ple_first_shape: Vec<u64> = Vec::new();
    let mut ple_shards = 0usize;
    let mut experts_bytes = 0u64;
    let mut experts_tensors = 0usize;
    let mut layer_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();

    for f in &files {
        let data = fs::read(f).unwrap();
        if data.len() < 8 {
            panic!("file too small: {:?}", f);
        }
        let n = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        if data.len() < 8 + n {
            panic!("header truncated in {:?}", f);
        }
        let header_str = std::str::from_utf8(&data[8..8 + n]).unwrap();
        let header = parse_json(header_str);

        let obj = match &header {
            Json::Obj(items) => items,
            _ => panic!("header not an object"),
        };

        for (key, spec) in obj {
            if key == "__metadata__" {
                continue;
            }
            let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap_or("UNKNOWN");
            let shape: Vec<u64> = spec
                .get("shape")
                .and_then(|s| s.arr())
                .map(|a| a.iter().map(|v| v.num().unwrap_or(0.0) as u64).collect())
                .unwrap_or_default();
            let numel: u64 = shape.iter().product();
            let dsize = dtype_size(dtype);
            let bytes = numel * dsize;

            let comp = classify(key);
            let idx = match seen.get(comp) {
                Some(&i) => i,
                None => {
                    let i = comps.len();
                    seen.insert(comp, i);
                    comps.push((comp, ComponentStat::new()));
                    i
                }
            };
            let (_, stat) = &mut comps[idx];
            stat.tensors += 1;
            stat.bytes += bytes;
            if stat.sample_key.is_empty() {
                stat.sample_key = key.clone();
            }

            if comp == "embed_tokens" {
                embed_shape = shape.clone();
            } else if comp == "lm_head" {
                lm_head_shape = shape.clone();
            } else if comp == "ple" {
                if ple_first_shape.is_empty() {
                    ple_first_shape = shape.clone();
                }
                ple_shards += 1;
            } else if comp == "mlp.experts" {
                experts_bytes += bytes;
                experts_tensors += 1;
            }

            // collect layer index for dedup
            if let Some(pos) = key.find(".layers.") {
                let rest = &key[pos + ".layers.".len()..];
                let end = rest.find('.').unwrap_or(rest.len());
                if let Ok(id) = rest[..end].parse::<u64>() {
                    layer_ids.insert(id);
                }
            }
        }
    }

    // ---------- report ----------
    println!("\n== components ==");
    println!("{:<32} {:>10} {:>14} {:>16}", "component", "tensors", "bytes (GB)", "sample key");
    let mut total_bytes = 0u64;
    for (comp, stat) in &comps {
        println!(
            "{:<32} {:>10} {:>13.4} {:>16}",
            comp,
            stat.tensors,
            stat.bytes as f64 / 1e9,
            stat.sample_key
        );
        total_bytes += stat.bytes;
    }
    println!("{:<32} {:>10} {:>13.4}", "TOTAL", comps.iter().map(|(_, s)| s.tensors).sum::<usize>(), total_bytes as f64 / 1e9);

    let num_layers = layer_ids.len();
    println!("\n== model facts ==");
    println!("distinct layer ids seen : {}", num_layers);
    println!("embed_tokens shape     : {:?}", embed_shape);
    println!("lm_head shape          : {:?}", lm_head_shape);
    println!("ple sample shape       : {:?} (shards: {})", ple_first_shape, ple_shards);
    println!("expert tensors         : {}, total bytes {:.4} GB", experts_tensors, experts_bytes as f64 / 1e9);

    // ---------- single-token decode active read estimate ----------
    const TOP_K: f64 = 8.0;
    const NUM_EXPERTS: f64 = 256.0;

    let mut active: Vec<(&'static str, f64)> = Vec::new();

    // embed: 1 row (assume BF16 2 bytes/elem)
    let embed_row = embed_shape.get(1).copied().unwrap_or(0) as f64 * 2.0;
    active.push(("embed_tokens", embed_row));

    // lm_head: full vocab logits every token
    let lm_head_bytes = if lm_head_shape.len() == 2 {
        lm_head_shape[0] as f64 * lm_head_shape[1] as f64 * 2.0
    } else {
        0.0
    };
    active.push(("lm_head", lm_head_bytes));

    // hyper connection (top-level mixer + layer-level): full weights
    let hyper: f64 = comps
        .iter()
        .filter(|(c, _)| *c == "hyper_connection" || *c == "hyper_connection_mixer")
        .map(|(_, s)| s.bytes as f64)
        .sum();
    active.push(("hyper_connection", hyper));

    // linear_attn + self_attn: full
    let attn: f64 = comps
        .iter()
        .filter(|(c, _)| *c == "linear_attn" || *c == "self_attn")
        .map(|(_, s)| s.bytes as f64)
        .sum();
    active.push(("linear_attn + self_attn", attn));

    // ple: 3 n-gram contexts x 1 row (F8, 128B)
    let ple_row_bytes = 128.0; // F8, shape[1]
    let ple_active = 3.0 * ple_row_bytes;
    active.push(("ple", ple_active));

    // mlp.experts: 8 of 256 experts per layer, all layers
    let experts_active = experts_bytes as f64 * (TOP_K / NUM_EXPERTS);
    active.push(("mlp.experts (8/256)", experts_active));

    // shared_expert + router: full
    let mlp_shared: f64 = comps
        .iter()
        .filter(|(c, _)| *c == "mlp.shared_expert" || *c == "mlp.gate/router")
        .map(|(_, s)| s.bytes as f64)
        .sum();
    active.push(("mlp.shared_expert + router", mlp_shared));

    // mtp: full (small)
    let mtp_full: f64 = comps.iter().filter(|(c, _)| *c == "mtp").map(|(_, s)| s.bytes as f64).sum();
    active.push(("mtp", mtp_full));

    // visual excluded
    let visual_bytes: u64 = comps.iter().filter(|(c, _)| *c == "visual").map(|(_, s)| s.bytes).sum();

    let total_active: f64 = active.iter().map(|(_, v)| *v).sum();
    const GB10_BW: f64 = 273.0e9;

    println!("\n== single-token decode active read estimate ==");
    for (name, bytes) in &active {
        if *bytes < 1e6 {
            println!("  {:<28} {:>10.1} KB", name, bytes / 1e3);
        } else {
            println!("  {:<28} {:>16.2} MB", name, bytes / 1e6);
        }
    }
    println!("  {:<28} {:>16.2} MB", "TOTAL(active)", total_active / 1e6);
    println!("\nvisual excluded (bytes: {:.2} GB)", visual_bytes as f64 / 1e9);
    println!("\ntheoretical single-token ceiling @ 273 GB/s: {:.1} tok/s", GB10_BW / total_active);
}

// ==============================================================
// gpu-smoke
// ==============================================================

extern "C" {
    fn qwen4_cuda_ok() -> i32;
    fn qwen4_device_info(
        name: *mut u8,
        len: i32,
        free_b: *mut u64,
        total_b: *mut u64,
        major: *mut i32,
        minor: *mut i32,
    );
    fn qwen4_rmsnorm(x: *const f32, w: *const f32, y: *mut f32, n: i32, eps: f32);
    fn qwen4_rmsnorm_time(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: i32,
        eps: f32,
        warmup: i32,
        iters: i32,
    ) -> f32;
    fn qwen4_gemv(
        packed: *const u8,
        scales: *const u8,
        ts: f32,
        x: *const f32,
        y: *mut f32,
        N: i32,
        K: i32,
    );
    fn qwen4_gemv_time(
        packed: *const u8,
        scales: *const u8,
        ts: f32,
        x: *const f32,
        y: *mut f32,
        N: i32,
        K: i32,
        warmup: i32,
        iters: i32,
    ) -> f32;
}

struct Rng(u32);
impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed.max(1))
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 {
        // [0, 1)
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b & 0x78) >> 3;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2f32.powf(-6.0)
    } else {
        // torch float8_e4m3fn (e4m3fn): exp=0x0F is NOT NaN; it's finite:
        // (1 + mant/8) * 2^(15-7) = (1+mant/8)*256. Only 0x7F (s.1111.111) is NaN.
        if exp == 0x0F && mant == 7.0 {
            return f32::NAN;
        }
        sign * (1.0 + mant / 8.0) * 2f32.powf((exp as i32) as f32 - 7.0)
    }
}

fn e2m1_lookup(nib: u8) -> f32 {
    let mag = nib & 7;
    let sign = nib & 8;
    let tab = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = tab[mag as usize];
    if sign != 0 {
        -v
    } else {
        v
    }
}

fn cpu_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0f32;
    for &v in x {
        sum += v * v;
    }
    let mean = sum / n as f32;
    let r = (mean + eps).sqrt().recip();
    x.iter().zip(w.iter()).map(|(&xi, &wi)| xi * r * wi).collect()
}

fn rmsnorm_test() {
    let n = 2048;
    let eps = 1e-6f32;
    let mut rng = Rng::new(0xC0FFEEu32);
    let x: Vec<f32> = (0..n).map(|_| rng.f32() * 2.0).collect();
    let w: Vec<f32> = (0..n).map(|_| 0.5 + rng.f32()).collect();
    let x_raw: Vec<f32> = x.iter().cloned().collect();

    let cpu = cpu_rmsnorm(&x, &w, eps);
    // GPU
    let mut y_gpu = vec![0f32; n];
    unsafe {
        qwen4_rmsnorm(x_raw.as_ptr(), w.as_ptr(), y_gpu.as_mut_ptr(), n as i32, eps);
    }
    let mut err = 0f32;
    for i in 0..n {
        let d = (y_gpu[i] - cpu[i]).abs();
        if d > err {
            err = d;
        }
    }
    // time
    let mut y_t = vec![0f32; n];
    let ms = unsafe {
        qwen4_rmsnorm_time(x_raw.as_ptr(), w.as_ptr(), y_t.as_mut_ptr(), n as i32, eps, 1000, 100)
    };

    println!("\n== RMSNorm (n={}, FP32) ==", n);
    println!("  max_abs_err vs CPU : {:.3e} (target < 1e-4)", err);
    println!("  avg kernel time     : {:.2} us (1000 warmup + 100 iters)", ms * 1000.0);
}

fn gemv_test(K: usize, N: usize, label: &str) {
    let mut rng = Rng::new(0xBADC0FFEu32 ^ (K as u32) ^ ((N as u32) << 16));
    let p_bytes = N * (K / 2);
    let mut packed = vec![0u8; p_bytes];
    for i in 0..p_bytes {
        packed[i] = rng.next() as u8;
    }
    let s_bytes = N * (K / 16);
    let mut scales = vec![0u8; s_bytes];
    for i in 0..s_bytes {
        // 0x20..0x3F: positive small-ish E4M3 values (~0.06..0.8)
        scales[i] = 0x20 + (rng.next() as u8 % 32);
    }
    let x: Vec<f32> = (0..K).map(|_| rng.f32()).collect();
    let ts = 1.234567f32;

    // CPU reference
    let mut y_cpu = vec![0f32; N];
    for n in 0..N {
        let row = &packed[n * (K / 2)..(n + 1) * (K / 2)];
        let srow = &scales[n * (K / 16)..(n + 1) * (K / 16)];
        let mut acc = 0f32;
        for k in 0..K {
            let b = row[k / 2];
            let nib = if k % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
            let val = e2m1_lookup(nib);
            let s = fp8_e4m3_to_f32(srow[k / 16]);
            acc += x[k] * val * s;
        }
        y_cpu[n] = ts * acc;
    }

    // GPU
    let mut y_gpu = vec![0f32; N];
    unsafe {
        qwen4_gemv(packed.as_ptr(), scales.as_ptr(), ts, x.as_ptr(), y_gpu.as_mut_ptr(), N as i32, K as i32);
    }
    let mut err = 0f32;
    for i in 0..N {
        let d = (y_gpu[i] - y_cpu[i]).abs();
        if d > err {
            err = d;
        }
    }

    // timing (1000 warmup + 100 iters)
    let mut y_t = vec![0f32; N];
    let ms = unsafe {
        qwen4_gemv_time(packed.as_ptr(), scales.as_ptr(), ts, x.as_ptr(), y_t.as_mut_ptr(), N as i32, K as i32, 1000, 100)
    };

    // effective bandwidth: active bytes read per call
    let active_bytes = p_bytes as f64 + s_bytes as f64 + (K * 4) as f64 + (N * 4) as f64;
    let gbs = active_bytes / (ms as f64 * 1e-3) / 1e9;
    let eff = gbs / 273.0 * 100.0;

    println!("\n== NVFP4 GEMV {} (K={}, N={}) ==", label, K, N);
    println!("  max_abs_err vs CPU : {:.3e} (target < 1e-3)", err);
    println!("  avg kernel time     : {:.2} us (1000 warmup + 100 iters)", ms * 1000.0);
    println!("  active bytes/call  : {:.2} MB", active_bytes / 1e6);
    println!("  effective bandwidth: {:.2} GB/s ({:.1}% of 273 GB/s)", gbs, eff);
}

fn gpu_smoke() {
    if unsafe { qwen4_cuda_ok() } != 1 {
        println!("CUDA not available: qwen4_cuda_ok() != 1");
        std::process::exit(1);
    }

    let mut name_buf = [0u8; 256];
    let mut free_b = 0u64;
    let mut total_b = 0u64;
    let mut major = 0i32;
    let mut minor = 0i32;
    unsafe {
        qwen4_device_info(name_buf.as_mut_ptr(), 256, &mut free_b, &mut total_b, &mut major, &mut minor);
    }
    let name = String::from_utf8_lossy(&name_buf).trim_matches('\0').to_string();

    println!("== device ==");
    println!("  name        : {}", name);
    println!("  compute cap : {}.{}", major, minor);
    println!("  free VRAM   : {:.2} GiB / {:.2} GiB", free_b as f64 / 2f64.powf(30.0), total_b as f64 / 2f64.powf(30.0));

    rmsnorm_test();
    gemv_test(2048, 512, "gate/up_proj shape");
    gemv_test(512, 2048, "down_proj shape");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        println!("usage: qwen4-rs <inspect <model_dir> | gpu-smoke | bench-kernels | verify-layer0 <model_dir> | parity-layer0-hc-moe <model_dir> <golden_path> | parity-layer0-full <model_dir> <golden_path> | parity-layer1-ple <model_dir> <golden_path> | parity-layer3-qsa <model_dir> <golden_path>>");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "inspect" => {
            if args.len() < 3 {
                eprintln!("inspect requires <model_dir>");
                std::process::exit(2);
            }
            inspect(Path::new(&args[2]));
        }
        "gpu-smoke" => gpu_smoke(),
        "bench-kernels" => bench_kernels(),
        "verify-layer0" => {
            if args.len() < 3 {
                eprintln!("verify-layer0 requires <model_dir>");
                std::process::exit(2);
            }
            verify_layer0(Path::new(&args[2]));
        }
        "parity-stack4" => {
            if args.len() < 4 {
                eprintln!("parity-stack4 requires <model_dir> <golden_path> [--dense bf16|fp8]");
                std::process::exit(2);
            }
            let mut dense = "bf16".to_string();
            for i in 4..args.len() {
                if args[i] == "--dense" && i + 1 < args.len() {
                    dense = args[i + 1].clone();
                    break;
                }
            }
            parity_stack4(Path::new(&args[2]), Path::new(&args[3]), &dense);
        }
        "parity-layer3-qsa" => {
            if args.len() < 4 {
                eprintln!("parity-layer3-qsa requires <model_dir> <golden_path>");
                std::process::exit(2);
            }
            parity_layer3_qsa(Path::new(&args[2]), Path::new(&args[3]));
        }
        "parity-layer1-ple" => {
            if args.len() < 4 {
                eprintln!("parity-layer1-ple requires <model_dir> <golden_path>");
                std::process::exit(2);
            }
            parity_layer1_ple(Path::new(&args[2]), Path::new(&args[3]));
        }
        "parity-layer0-full" => {
            if args.len() < 4 {
                eprintln!("parity-layer0-full requires <model_dir> <golden_path>");
                std::process::exit(2);
            }
            parity_layer0_full(Path::new(&args[2]), Path::new(&args[3]));
        }
        "parity-layer0-hc-moe" => {
            if args.len() < 4 {
                eprintln!("parity-layer0-hc-moe requires <model_dir> <golden_path>");
                std::process::exit(2);
            }
            parity_layer0_hc_moe(Path::new(&args[2]), Path::new(&args[3]));
        }
        "generate" => generate::run(&args),
        "serve" => generate::serve(&args),
        "cascade" => cascade::run_cli(&args),
        "dump-stem" => generate::dump_stem(&args),
        _ => {
            eprintln!("unknown subcommand: {}", args[1]);
            std::process::exit(2);
        }
    }
}

// ============================================================================
// M2-A: optimized kernels + verify-layer0
// ============================================================================

extern "C" {
    fn qwen4_gemv_v2_time(
        packed: *const u8, scales: *const u8, ts: f32, x: *const f32, y: *mut f32,
        N: i32, K: i32, slots: i32, iters: i32, scratch_bytes: u64, do_evict: i32,
    ) -> f32;
    fn qwen4_gemv_top8_time(
        packed: *const u8, scales: *const u8, ts: f32, x: *const f32, y: *mut f32,
        N: i32, K: i32, groups: i32, iters: i32, scratch_bytes: u64, do_evict: i32,
    ) -> f32;
    fn qwen4_bf16_gemv_time(
        w: *const u8, x: *const f32, y: *mut f32,
        N: i32, K: i32, slots: i32, iters: i32, scratch_bytes: u64, do_evict: i32,
    ) -> f32;
    fn qwen4_fp8_gemv_time(
        w: *const u8, x: *const f32, scales: *const f32, y: *mut f32,
        N: i32, K: i32, slots: i32, iters: i32, scratch_bytes: u64, do_evict: i32,
    ) -> f32;
}

const L2_SCRATCH: u64 = 128 << 20; // 128 MiB L2-evict scratch

fn rand_nvfp4_slot(rng: &mut Rng, N: usize, K: usize) -> (Vec<u8>, Vec<u8>) {
    let mut p = vec![0u8; N * (K / 2)];
    let mut s = vec![0u8; N * (K / 16)];
    for b in p.iter_mut() {
        *b = (rng.next() >> 8) as u8;
    }
    for i in 0..s.len() {
        s[i] = 0x20 + (rng.next() as u8 % 32);
    }
    (p, s)
}

fn cpu_ref_nvfp4(packed: &[u8], scales: &[u8], ts: f32, x: &[f32], N: usize, K: usize) -> Vec<f32> {
    let mut y = vec![0f32; N];
    for n in 0..N {
        let row = &packed[n * (K / 2)..(n + 1) * (K / 2)];
        let srow = &scales[n * (K / 16)..(n + 1) * (K / 16)];
        let mut acc = 0f32;
        for k in 0..K {
            let block = k >> 4;
            let e = k & 0xF;
            let bytes = &row[block * 8..(block + 1) * 8];
            let mut u64 = 0u64;
            for (i, b) in bytes.iter().enumerate() {
                u64 |= (*b as u64) << (i * 8);
            }
            let nib = (u64 >> (e * 4)) & 0xF as u64;
            let val = e2m1_lut(nib as u8);
            let s = fp8_e4m3_to_f32(srow[block]);
            acc += x[k] * val * s;
        }
        y[n] = ts * acc;
    }
    y
}

fn e2m1_lut(nib_int: u8) -> f32 {
    let nib = nib_int & 0xF;
    let tab = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut v = tab[(nib & 7) as usize];
    if nib & 8 != 0 {
        v = -v;
    }
    v
}

fn nvfp4_check_and_time(K: usize, N: usize, slots: usize, iters: usize, label: &str) {
    println!("\n== NVFP4 optimized {} (K={}, N={}) ==", label, K, N);
    let mut rng = Rng::new(0xBEE1 ^ (K as u32) ^ ((N as u32) << 16));
    let mut packed_all = Vec::new();
    let mut scales_all = Vec::new();
    for _ in 0..slots {
        let (p, s) = rand_nvfp4_slot(&mut rng, N, K);
        packed_all.extend_from_slice(&p);
        scales_all.extend_from_slice(&s);
    }
    let x: Vec<f32> = (0..K).map(|_| rng.f32()).collect();
    let ts = 1.234567f32;

    // CPU reference (slot 0 only, full formula)
    let slot_p = N * (K / 2);
    let slot_s = N * (K / 16);
    let y_cpu = cpu_ref_nvfp4(&packed_all[..slot_p], &scales_all[..slot_s], ts, &x, N, K);

    // GPU time/correctness (full sweep: slots × iters)
    let mut y_gpu = vec![0f32; N];
    let total_ms = unsafe {
        qwen4_gemv_v2_time(
            packed_all.as_ptr(), scales_all.as_ptr(), ts, x.as_ptr(), y_gpu.as_mut_ptr(),
            N as i32, K as i32, slots as i32, iters as i32, L2_SCRATCH, 1,
        )
    } as f64;

    // For slots>1, y_gpu = last slot's result; we can't check it against slot-0 ref.
    // Instead compare a dedicated 1-slot call.
    let mut y_chk = vec![0f32; N];
    let _ = unsafe {
        qwen4_gemv_v2_time(
            packed_all.as_ptr(), scales_all.as_ptr(), ts, x.as_ptr(), y_chk.as_mut_ptr(),
            N as i32, K as i32, 1, 1, 0, 0,
        )
    } as f64;
    let mut err = 0f32;
    let mut nan_inf = 0usize;
    for i in 0..N {
        let v = y_chk[i];
        if v.is_nan() || v.is_infinite() {
            nan_inf += 1;
        }
        let d = (v - y_cpu[i]).abs();
        if d > err {
            err = d;
        }
    }
    println!("  1-slot: max_abs_err vs CPU = {:.3e} (target < 1e-3), NaN/Inf = {}", err, nan_inf);

    let bytes = slots as f64 * iters as f64 * (N * (K / 2) + N * (K / 16) + K * 4 + N * 4) as f64;
    let us_per_launch = total_ms / (slots * iters) as f64 * 1000.0;
    let eff_bw = bytes / (total_ms * 1e-3) / 1e9;
    println!("  sweep ({} slots x {} iter): total {:.1} ms, avg {:.2} us/launch", slots, iters, total_ms, us_per_launch);
    println!("  active bytes/call: {:.2} MB; effective BW: {:.2} GB/s ({:.1}% of 273 GB/s)",
             bytes / slots as f64 / 1e6, eff_bw, eff_bw / 273.0 * 100.0);
}

fn top8_check_and_time(K: usize, N: usize, groups: usize, iters: usize) {
    println!("\n== NVFP4 top-8 batch (grid.y=8) ==");
    let mut rng = Rng::new(0x7B8A9 ^ (K as u32) << 8 ^ (N as u32));
    let mut packed_all = Vec::new();
    let mut scales_all = Vec::new();
    for _ in 0..groups {
        for _e in 0..8 {
            let (p, s) = rand_nvfp4_slot(&mut rng, N, K);
            packed_all.extend_from_slice(&p);
            scales_all.extend_from_slice(&s);
        }
    }
    let x: Vec<f32> = (0..K).map(|_| rng.f32()).collect();
    let ts = 1.234567f32;

    // CPU ref for group 0
    let slot_p = N * (K / 2);
    let slot_s = N * (K / 16);
    let mut y_cpu = vec![0f32; 8 * N];
    for e in 0..8 {
        let off = e * slot_p;
        let soff = e * slot_s;
        let yc = cpu_ref_nvfp4(
            &packed_all[off..off + slot_p], &scales_all[soff..soff + slot_s], ts, &x, N, K,
        );
        y_cpu[e * N..(e + 1) * N].copy_from_slice(&yc);
    }

    let mut y_chk = vec![0f32; 8 * N];
    let _total = unsafe {
        qwen4_gemv_top8_time(
            packed_all.as_ptr(), scales_all.as_ptr(), ts, x.as_ptr(), y_chk.as_mut_ptr(),
            N as i32, K as i32, 1, 1, 0, 0,
        )
    } as f64;
    let mut err = 0f32;
    let mut nan_inf = 0usize;
    for i in 0..8 * N {
        let v = y_chk[i];
        if v.is_nan() || v.is_infinite() {
            nan_inf += 1;
        }
        let d = (v - y_cpu[i]).abs();
        if d > err {
            err = d;
        }
    }
    println!("  1 group: max_abs_err vs CPU = {:.3e}, NaN/Inf = {}", err, nan_inf);

    // timing: full sweep of groups
    let mut y_t = vec![0f32; 8 * N];
    let total_ms = unsafe {
        qwen4_gemv_top8_time(
            packed_all.as_ptr(), scales_all.as_ptr(), ts, x.as_ptr(), y_t.as_mut_ptr(),
            N as i32, K as i32, groups as i32, iters as i32, L2_SCRATCH, 1,
        )
    } as f64;
    let bytes = groups as f64 * iters as f64 * 8.0 * (N * (K / 2) + N * (K / 16) + K * 4 + N * 4) as f64;
    let us_per_launch = total_ms / (groups * iters) as f64 * 1000.0;
    let eff_bw = bytes / (total_ms * 1e-3) / 1e9;
    println!("  sweep ({} groups x {} iter, 8 experts each): total {:.1} ms, avg {:.2} us/launch", groups, iters, total_ms, us_per_launch);
    println!("  active bytes/launch (8 experts): {:.1} MB; effective BW: {:.2} GB/s ({:.1}% of 273 GB/s)",
             8.0 * (N * (K / 2) + N * (K / 16)) as f64 / 1e6 / iters as f64,
             eff_bw, eff_bw / 273.0 * 100.0);
}

// Dense tests
fn stage_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

fn rand_bf16_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut v = vec![0u8; rows * cols * 2];
    for i in 0..rows * cols {
        let f = rng.f32() * 2.0 - 1.0;
        let bf = stage_bf16(f);
        v[i * 2] = (bf & 0xFF) as u8;
        v[i * 2 + 1] = (bf >> 8) as u8;
    }
    v
}

fn rand_fp8_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut v = vec![0u8; rows * cols];
    for i in 0..rows * cols {
        v[i] = 0x20 + (rng.next() as u8 % 32);
    }
    v
}

fn random_fp8_row_scales(rng: &mut Rng, rows: usize) -> Vec<f32> {
    (0..rows).map(|_| 0.5 + rng.f32()).collect()
}

fn cpu_ref_dense_bf16(w: &[u8], N: usize, K: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; N];
    for n in 0..N {
        let mut acc = 0f32;
        let row = &w[n * 2 * K..(n + 1) * 2 * K];
        for k in 0..K {
            let lo = row[k * 2] as u32;
            let hi = row[k * 2 + 1] as u32;
            let bits = ((hi << 8) | lo) << 16;
            acc += x[k] * f32::from_bits(bits);
        }
        y[n] = acc;
    }
    y
}

fn cpu_ref_dense_fp8(w: &[u8], scales: &[f32], N: usize, K: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; N];
    for n in 0..N {
        let row = &w[n * K..(n + 1) * K];
        let mut acc = 0f32;
        for k in 0..K {
            acc += x[k] * fp8_e4m3_to_f32(row[k]);
        }
        y[n] = acc * scales[n];
    }
    y
}

fn dense_test(name: &str, N: usize, K: usize, slots: usize, iters: usize) {
    println!("\n== Dense {} (N={}, K={}, {} slots) ==", name, N, K, slots);
    let scratch = L2_SCRATCH;
    let seed = 0xDA1u32 ^ (N as u32) ^ (slots as u32);

    // --- correctness pass (1 slot, deterministic RNG stream) ---
    let mut rng = Rng::new(seed);
    let x_check: Vec<f32> = (0..K).map(|_| rng.f32()).collect();
    let w_check = rand_bf16_matrix(&mut rng, N, K);
    let mut y_chk = vec![0f32; N];
    let _ = unsafe {
        qwen4_bf16_gemv_time(w_check.as_ptr(), x_check.as_ptr(), y_chk.as_mut_ptr(), N as i32, K as i32, 1, 1, 0, 0)
    } as f64;
    let y_cpu = cpu_ref_dense_bf16(&w_check, N, K, &x_check);
    let mut err = 0f32;
    let mut nan_inf = 0usize;
    for i in 0..N {
        let v = y_chk[i];
        if v.is_nan() || v.is_infinite() { nan_inf += 1; }
        let d = (v - y_cpu[i]).abs();
        if d > err { err = d; }
    }
    println!("  BF16 1-slot: max_abs_err vs CPU = {:.3e}, NaN/Inf = {}", err, nan_inf);

    // --- timing pass (all slots) ---
    let mut w_all = Vec::new();
    w_all.reserve(slots * N * K * 2);
    let mut rng = Rng::new(seed);
    let _x_seed = rng.f32();
    for _ in 0..slots {
        let w = rand_bf16_matrix(&mut rng, N, K);
        w_all.extend_from_slice(&w);
    }
    let x_seq: Vec<f32> = (0..K).map(|_| 0.5f32).collect();
    let mut y_t = vec![0f32; N];
    let total_ms = unsafe {
        qwen4_bf16_gemv_time(
            w_all.as_ptr(), x_seq.as_ptr(), y_t.as_mut_ptr(),
            N as i32, K as i32, slots as i32, iters as i32, scratch, 1,
        )
    } as f64;
    let bytes = slots as f64 * iters as f64 * (N * K * 2 + K * 4 + N * 4) as f64;
    let us_per_launch = total_ms / (slots * iters) as f64 * 1000.0;
    let eff_bw = bytes / (total_ms * 1e-3) / 1e9;
    println!("  BF16 sweep ({} slots x {} iter): total {:.1} ms, avg {:.2} us/launch", slots, iters, total_ms, us_per_launch);
    println!("    active bytes/call: {:.1} MB; effective BW: {:.2} GB/s ({:.1}% of 273 GB/s)",
             bytes / slots as f64 / 1e6, eff_bw, eff_bw / 273.0 * 100.0);

    // --- FP8 correctness ---
    let mut rng = Rng::new(0xDEE5 ^ (N as u32) ^ (slots as u32));
    let x_check_fp8: Vec<f32> = (0..K).map(|_| rng.f32()).collect();
    let w_check_fp8 = rand_fp8_matrix(&mut rng, N, K);
    let s_check_fp8 = random_fp8_row_scales(&mut rng, N);
    let mut y_chk_fp8 = vec![0f32; N];
    let _ = unsafe {
        qwen4_fp8_gemv_time(
            w_check_fp8.as_ptr(), x_check_fp8.as_ptr(), s_check_fp8.as_ptr(),
            y_chk_fp8.as_mut_ptr(), N as i32, K as i32, 1, 1, 0, 0,
        )
    } as f64;
    let y_cpu_fp8 = cpu_ref_dense_fp8(&w_check_fp8, &s_check_fp8, N, K, &x_check_fp8);
    let mut err_fp8 = 0f32;
    let mut nan_inf_fp8 = 0usize;
    for i in 0..N {
        let v = y_chk_fp8[i];
        if v.is_nan() || v.is_infinite() { nan_inf_fp8 += 1; }
        let d = (v - y_cpu_fp8[i]).abs();
        if d > err_fp8 { err_fp8 = d; }
    }
    println!("  FP8 1-slot: max_abs_err vs CPU = {:.3e}, NaN/Inf = {}", err_fp8, nan_inf_fp8);

    // --- FP8 timing ---
    let mut w_fp8 = Vec::new();
    w_fp8.reserve(slots * N * K);
    let mut scales_fp8 = Vec::new();
    scales_fp8.reserve(slots * N);
    let mut rng = Rng::new(0xDEE5 ^ (N as u32) ^ (slots as u32));
    let _ = rng.f32();
    for _ in 0..slots {
        let w = rand_fp8_matrix(&mut rng, N, K);
        w_fp8.extend_from_slice(&w);
        let s = random_fp8_row_scales(&mut rng, N);
        scales_fp8.extend_from_slice(&s);
    }
    let x_seq_fp8: Vec<f32> = (0..K).map(|_| 0.5f32).collect();
    let mut y_t_fp8 = vec![0f32; N];
    let total_ms_fp8 = unsafe {
        qwen4_fp8_gemv_time(
            w_fp8.as_ptr(), x_seq_fp8.as_ptr(), scales_fp8.as_ptr(), y_t_fp8.as_mut_ptr(),
            N as i32, K as i32, slots as i32, iters as i32, scratch, 1,
        )
    } as f64;
    let bytes_fp8 = slots as f64 * iters as f64 * (N * K + N * 4 + K * 4 + N * 4) as f64;
    let us_per_launch_fp8 = total_ms_fp8 / (slots * iters) as f64 * 1000.0;
    let eff_bw_fp8 = bytes_fp8 / (total_ms_fp8 * 1e-3) / 1e9;
    println!("  FP8 sweep ({} slots x {} iter): total {:.1} ms, avg {:.2} us/launch", slots, iters, total_ms_fp8, us_per_launch_fp8);
    println!("    active bytes/call: {:.1} MB; effective BW: {:.2} GB/s ({:.1}% of 273 GB/s)",
             bytes_fp8 / slots as f64 / 1e6, eff_bw_fp8, eff_bw_fp8 / 273.0 * 100.0);

    let speedup = total_ms / total_ms_fp8;
    println!("  *** BF16 vs FP8: time x{:.2} faster, BW x{:.2}", speedup, eff_bw_fp8 / eff_bw);
}

fn bench_kernels() {
    println!("===================================================");
    println!(" M2-A: kernel optimization  +  BF16 vs FP8  +  layer0 verify");
    println!("===================================================");

    nvfp4_check_and_time(2048, 512, 1, 1, "gate/up");
    nvfp4_check_and_time(512, 2048, 1, 1, "down");

    println!("\n--- NVFP4 DRAM sweep: 128 slots x gate/up shape ---");
    let (_, _) = rand_nvfp4_slot(&mut Rng::new(0x1), 512, 2048); // silence lints
    nvfp4_check_and_time(2048, 512, 128, 1, "gate/up (128-slot DRAM sweep)");

    println!("\n--- NVFP4 top-8 batch sweep (grid.y=8) ---");
    top8_check_and_time(2048, 512, 128, 1);

    println!("\n--- Dense BF16 vs FP8 ---");
    dense_test("lm_head slice", 32768, 2048, 1, 1);
    dense_test("attn/HC bundle", 8192, 2048, 8, 1);
}

// ============================================================================
// verify-layer0
// ============================================================================

fn read_tensor_file_and_offset(
    json: &Json, key: &str, model_dir: &Path,
) -> (std::path::PathBuf, u64, u64) {
    // weight_map: key -> filename
    let map = match json.get("weight_map") {
        Some(m) => m,
        None => return (model_dir.join("unknown"), 0, 0),
    };
    let filename = match map.get(key) {
        Some(f) => match f.str() {
            Some(s) => s.to_string(),
            None => return (model_dir.join("unknown"), 0, 0),
        },
        None => return (model_dir.join("unknown"), 0, 0),
    };
    let file_path = model_dir.join(&filename);
    let header_len;
    let header_json;
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(&file_path).unwrap();
        let mut buf8 = [0u8; 8];
        f.read_exact(&mut buf8).unwrap();
        header_len = u64::from_le_bytes(buf8);
        let mut header_bytes = vec![0u8; header_len as usize];
        f.read_exact(&mut header_bytes).unwrap();
        header_json = std::str::from_utf8(&header_bytes).unwrap().to_string();
        // position at start of data section
        f.seek(SeekFrom::Start(8 + header_len)).unwrap();
    }
    // descriptor for this key in the shard
    let hj = parse_json(&header_json);
    let spec = match hj.get(key) {
        Some(s) => s,
        None => return (file_path, 0, 0),
    };
    let off = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = off[0].num().unwrap() as u64;
    let end = off[1].num().unwrap() as u64;
    (file_path, start, end)
}

fn read_tensor_bytes(json: &Json, key: &str, model_dir: &Path) -> (std::path::PathBuf, Vec<u8>, u64 /*dsize*/) {
    let (file_path, start, end) = read_tensor_file_and_offset(json, key, model_dir);
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&file_path).unwrap();
    // add 8 header bytes + actual header length: we used header_len in the read above but need to redo here
    let mut buf8 = [0u8; 8];
    f.seek(SeekFrom::Start(0)).unwrap();
    f.read_exact(&mut buf8).unwrap();
    let header_len = u64::from_le_bytes(buf8);
    let data_start = 8 + header_len + start;
    let data_len = end - start;
    f.seek(SeekFrom::Start(data_start)).unwrap();
    let mut buf = vec![0u8; data_len as usize];
    f.read_exact(&mut buf).unwrap();
    (file_path, buf, data_len)
}

fn verify_layer0(model_dir: &Path) {
    println!("== verify-layer0 ==");
    let index_path = model_dir.join("model.safetensors.index.json");
    let index_text = std::fs::read_to_string(&index_path).unwrap();
    let index = parse_json(&index_text);

    let tensor_keys = vec![
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2",
        "model.language_model.layers.0.mlp.experts.0.down_proj.input_scale",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    ];

    // also introspect the index for shape/dtype
    let index_obj = match &index { Json::Obj(o) => o, _ => return };
    let _ = index_obj;

    for key in &tensor_keys {
        let shard = match index.get("weight_map").and_then(|m| m.get(*key)).and_then(|s| s.str()) {
            Some(s) => s.to_string(),
            None => {
                println!("  MISSING: {}", key);
                continue;
            }
        };
        let file_path = model_dir.join(&shard);
        let (header_len, header_str) = read_header(&file_path);
        let hj = parse_json(&header_str);
        let spec = match hj.get(*key) {
            Some(s) => s,
            None => {
                println!("  MISSING-IN-SHARD: {} ({})", key, shard);
                continue;
            }
        };
        let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap_or("?");
        let shape: Vec<u64> = spec.get("shape").and_then(|s| s.arr()).map(|a| a.iter().filter_map(|v| v.num()).map(|n| n as u64).collect()).unwrap_or_default();
        let _ = header_len;
        println!("  {}  [{}]  shape={:?}", *key, dtype, shape);
    }

    // 실제 F32 스칼라 값 출력 (weight_scale_2, input_scale for both gate/down)
    println!("\n-- scalar values --");
    for proj in ["gate_proj", "down_proj"] {
        for name in ["weight_scale_2", "input_scale"] {
            let key = format!("model.language_model.layers.0.mlp.experts.0.{}.{}", proj, name);
            let (file_path, buf, _) = read_tensor_bytes(&index, &key, model_dir);
            if buf.len() < 4 {
                println!("  {}.{} MISSING ({})", proj, name, file_path.display());
                continue;
            }
            let val = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]].try_into().unwrap());
            println!("  {}.{} = {:.9e}", proj, name, val);
        }
    }

    // weight_scale shape 확인
    for proj in ["gate_proj", "down_proj"] {
        let key = format!("model.language_model.layers.0.mlp.experts.0.{}.weight_scale", proj);
        let (file_path, buf, _) = read_tensor_bytes(&index, &key, model_dir);
        let (_, header_len) = read_header(&file_path);
        let _ = header_len;
        // shape from the index of this file
        let hj = parse_json(&read_header(&file_path).1);
        let spec = match hj.get(&key) { Some(s) => s, None => { println!("  MISSING scale"); continue; } };
        let shape: Vec<u64> = spec.get("shape").and_then(|s| s.arr()).map(|a| a.iter().filter_map(|v| v.num()).map(|n| n as u64).collect()).unwrap_or_default();
        let first: Vec<f32> = buf.iter().take(8).map(|b| fp8_e4m3_to_f32(*b)).collect();
        println!("  {}.weight_scale: shape={:?} bytes={}, first 8 values {:?}", proj, shape, buf.len(), first);
    }

    // Real NVFP4 GEMV check (gate_proj: K=2048, N=512)
    println!("\n-- real NVFP4 GEMV verification --");
    let (_file, gate_p, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight", model_dir);
    let (_file, gate_s, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", model_dir);
    let (_file, gate_ts, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", model_dir);
    let (_file, gate_in_s, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale", model_dir);
    let ts = f32::from_le_bytes([gate_ts[0], gate_ts[1], gate_ts[2], gate_ts[3]].try_into().unwrap());
    let input_scale = f32::from_le_bytes([gate_in_s[0], gate_in_s[1], gate_in_s[2], gate_in_s[3]].try_into().unwrap());
    let effective_ts = ts * input_scale;

    let K = 2048usize;
    let N = 512usize;
    // 입력 x: deterministic [0,1)
    let mut rng = Rng::new(0xCAFEF00D ^ 7);
    let x: Vec<f32> = (0..K).map(|_| rng.f32()).collect();

    let y_cpu = cpu_ref_nvfp4(&gate_p, &gate_s, effective_ts, &x, N, K);
    let mut y_gpu = vec![0f32; N];
    let _ = unsafe {
        qwen4_gemv_v2_time(
            gate_p.as_ptr(), gate_s.as_ptr(), effective_ts, x.as_ptr(), y_gpu.as_mut_ptr(),
            N as i32, K as i32, 1, 1, 0, 0,
        )
    } as f64;
    let mut err = 0f32;
    let mut nan_inf_gpu = 0usize;
    let mut nan_inf_cpu = 0usize;
    for i in 0..N {
        if y_gpu[i].is_nan() || y_gpu[i].is_infinite() { nan_inf_gpu += 1; }
        if y_cpu[i].is_nan() || y_cpu[i].is_infinite() {
            nan_inf_cpu += 1;
            if nan_inf_cpu <= 10 {
                let row = &gate_p[i * (K / 2)..(i + 1) * (K / 2)];
                let srow = &gate_s[i * (K / 16)..(i + 1) * (K / 16)];
                println!("    CPU NaN row {}: first bytes => {:02x?}, scales => {:02x?}", i, &row[..8], &srow[..8]);
            }
        }
        let d = (y_gpu[i] - y_cpu[i]).abs();
        if d > err { err = d; }
    }
    println!("  gate_proj: max_abs_err = {:.3e}, NaN/Inf gpu={}, cpu={}", err, nan_inf_gpu, nan_inf_cpu);
    println!("  weight_scale_2 = {:.6e}, input_scale = {:.6e}, effective tensor_scale = {:.6e}", ts, input_scale, effective_ts);

    // down_proj (K=512, N=2048)
    let (_file, down_p, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.down_proj.weight", model_dir);
    let (_file, down_s, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale", model_dir);
    let (_file, down_ts, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2", model_dir);
    let (_file, down_in_s, _) = read_tensor_bytes(&index, "model.language_model.layers.0.mlp.experts.0.down_proj.input_scale", model_dir);
    let ts_d = f32::from_le_bytes([down_ts[0], down_ts[1], down_ts[2], down_ts[3]].try_into().unwrap());
    let input_scale_d = f32::from_le_bytes([down_in_s[0], down_in_s[1], down_in_s[2], down_in_s[3]].try_into().unwrap());
    let effective_ts_d = ts_d * input_scale_d;
    let Kd = 512usize;
    let Nd = 2048usize;
    let mut rng = Rng::new(0xCAFEF00D ^ 9);
    let xd: Vec<f32> = (0..Kd).map(|_| rng.f32()).collect();

    let y_cpu_d = cpu_ref_nvfp4(&down_p, &down_s, effective_ts_d, &xd, Nd, Kd);
    let mut y_gpu_d = vec![0f32; Nd];
    let _ = unsafe {
        qwen4_gemv_v2_time(
            down_p.as_ptr(), down_s.as_ptr(), effective_ts_d, xd.as_ptr(), y_gpu_d.as_mut_ptr(),
            Nd as i32, Kd as i32, 1, 1, 0, 0,
        )
    } as f64;
    let mut err_d = 0f32;
    let mut nan_inf_gpu_d = 0usize;
    let mut nan_inf_cpu_d = 0usize;
    for i in 0..Nd {
        if y_gpu_d[i].is_nan() || y_gpu_d[i].is_infinite() { nan_inf_gpu_d += 1; }
        if y_cpu_d[i].is_nan() || y_cpu_d[i].is_infinite() { nan_inf_cpu_d += 1; }
        let d = (y_gpu_d[i] - y_cpu_d[i]).abs();
        if d > err_d { err_d = d; }
    }
    println!("  down_proj: max_abs_err = {:.3e}, NaN/Inf gpu={}, cpu={}", err_d, nan_inf_gpu_d, nan_inf_cpu_d);
    println!("  weight_scale_2 = {:.6e}, input_scale = {:.6e}, effective tensor_scale = {:.6e}", ts_d, input_scale_d, effective_ts_d);
}

fn read_header(file_path: &Path) -> (u64, String) {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(file_path).unwrap();
    f.seek(SeekFrom::Start(0)).unwrap();
    let mut buf8 = [0u8; 8];
    f.read_exact(&mut buf8).unwrap();
    let header_len = u64::from_le_bytes(buf8);
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes).unwrap();
    (header_len, std::str::from_utf8(&header_bytes).unwrap().to_string())
}

// ============================================================================
// M2-B1: Layer 0 HC + MoE parity engine
// ============================================================================

extern "C" {
    fn qwen4_hc_forward_time(
        h: *const f32, norm: *const f32,
        w_down: *const f32, w_inject: *const f32, w_up: *const f32,
        block_in: *mut f32, xn: *mut f32, lowrank: *mut f32, injection: *mut f32,
        H: i32, HC: i32, rank: i32, eps: f32, warmup: i32, iters: i32,
    ) -> f32;
    fn qwen4_hc_combine_forward_time(
        res: *const f32, block_out: *const f32, inj_logits: *const f32,
        norm: *const f32,
        w_down: *const f32, w_inject: *const f32, w_up: *const f32,
        combined: *mut f32, xn: *mut f32, block_in: *mut f32, injection: *mut f32,
        H: i32, HC: i32, rank: i32, eps: f32, warmup: i32, iters: i32,
    ) -> f32;
    fn qwen4_gemv_fp32(w: *const f32, x: *const f32, y: *mut f32, N: i32, K: i32);
    fn qwen4_moe_forward_time(
        x: *const f32,
        gate_w: *const f32,
        shared_gatew: *const f32,
        shared_gate_proj: *const f32,
        shared_up_proj: *const f32,
        shared_down_proj: *const f32,
        packed_gate: *const u8, scales_gate: *const u8, ts_gate: *const f32,
        packed_up: *const u8, scales_up: *const u8, ts_up: *const f32,
        packed_down: *const u8, scales_down: *const u8, ts_down: *const f32,
        weights: *const f32,
        out: *mut f32, experts_out: *mut f32, shared_out: *mut f32,
        H: i32, I: i32, warmup: i32, iters: i32,
    ) -> f32;
}

struct Golden {
    header: Json,
    data: Vec<u8>,
    base_offset: usize,  // 8 + header_len
}

impl Golden {
    fn load(path: &Path) -> Golden {
        let raw = std::fs::read(path).expect("cannot read golden file");
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header_json = std::str::from_utf8(&raw[8..8 + header_len]).unwrap();
        let header = parse_json(header_json);
        Golden { header, data: raw[8 + header_len..].to_vec(), base_offset: 8 + header_len }
    }
    fn get(&self, key: &str) -> (String, Vec<u64>, usize, usize) {
        let spec = self.header.get(key).expect("golden key missing");
        let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
        let shape: Vec<u64> = spec.get("shape").and_then(|s| s.arr()).map(|a| a.iter().filter_map(|v| v.num()).map(|n| n as u64).collect()).unwrap_or_default();
        let off = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
        let start = off[0].num().unwrap() as usize;
        let end = off[1].num().unwrap() as usize;
        (dtype, shape, start, end)
    }
    fn f32(&self, key: &str) -> Vec<f32> {
        let (dtype, _shape, start, end) = self.get(key);
        assert_eq!(dtype, "F32", "dtype mismatch for {}", key);
        self.data[start..end].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn i32(&self, key: &str) -> Vec<i32> {
        let (dtype, _shape, start, end) = self.get(key);
        assert_eq!(dtype, "I32", "dtype mismatch for {}", key);
        self.data[start..end].chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

fn load_checkpoint_tensor_f32(index: &Json, key: &str, model_dir: &Path) -> Vec<f32> {
    let (header_len_dummy, header_str) = {
        // find shard via weight_map
        let shard = match index.get("weight_map").and_then(|m| m.get(key)).and_then(|s| s.str()) {
            Some(s) => s.to_string(),
            None => panic!("missing {}", key),
        };
        let file_path = model_dir.join(&shard);
        read_header(&file_path)
    };
    let hj = parse_json(&header_str);
    let spec = match hj.get(key) { Some(s) => s, None => panic!("missing in shard: {}", key) };
    let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
    let _ = &dtype;
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let end = offs[1].num().unwrap() as u64;
    let file_path = model_dir.join(match index.get("weight_map").and_then(|m| m.get(key)).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing {}", key),
    });
    let header_len = read_header(&file_path).0;
    let mut f = std::fs::File::open(&file_path).unwrap();
    use std::io::{Read, Seek, SeekFrom};
    f.seek(SeekFrom::Start(8 + header_len + start)).unwrap();
    let mut buf = vec![0u8; (end - start) as usize];
    f.read_exact(&mut buf).unwrap();
    match dtype.as_str() {
        "BF16" => {
            let mut out = Vec::with_capacity(buf.len() / 2);
            for c in buf.chunks(2) {
                let lo = c[0] as u32;
                let hi = c[1] as u32;
                out.push(f32::from_bits(((hi << 8) | lo) << 16));
            }
            out
        }
        "F32" => buf.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "I64" => buf.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        _ => panic!("unsupported dtype {} for {}", dtype, key),
    }
}

fn load_tensor_bytes(index: &Json, key: &str, model_dir: &Path) -> (String, Vec<u8>) {
    let shard = match index.get("weight_map").and_then(|m| m.get(key)).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing {}", key),
    };
    let file_path = model_dir.join(&shard);
    let (header_len, header_str) = read_header(&file_path);
    let hj = parse_json(&header_str);
    let spec = hj.get(key).unwrap();
    let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let end = offs[1].num().unwrap() as u64;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&file_path).unwrap();
    f.seek(SeekFrom::Start(8 + header_len + start)).unwrap();
    let mut buf = vec![0u8; (end - start) as usize];
    f.read_exact(&mut buf).unwrap();
    (dtype, buf)
}

fn read_index(model_dir: &Path) -> Json {
    let index_text = std::fs::read_to_string(model_dir.join("model.safetensors.index.json")).unwrap();
    parse_json(&index_text)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0f32; let mut na = 0f32; let mut nb = 0f32;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0f32 || nb == 0.0f32 { return 0.0; }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0f32;
    for i in 0..a.len().min(b.len()) {
        let d = (a[i] - b[i]).abs();
        if d > m { m = d; }
    }
    m
}

fn parity_layer0_hc_moe(model_dir: &Path, golden_path: &Path) {
    println!("== parity-layer0-hc-moe ==");
    let golden = Golden::load(golden_path);
    println!("  golden loaded: {} bytes", golden.data.len());

    let x_embed = golden.f32("x_embed");
    let h0 = golden.f32("h0_attn");
    let attn_hc_block_in_g = golden.f32("attn_hc_block_in");
    let attn_hc_inject_g = golden.f32("attn_hc_inject");
    let moe_in_g = golden.f32("moe_in");
    let router_top8_ids_g = golden.i32("router_top8_ids");
    let router_top8_weights_g = golden.f32("router_top8_weights");
    let experts_out_g = golden.f32("experts_out");
    let shared_out_g = golden.f32("shared_out");
    let moe_total_out_g = golden.f32("moe_total_out");
    let mlp_hc_block_in_g = golden.f32("mlp_hc_block_in");
    let mlp_hc_h_out_g = golden.f32("mlp_hc_h_out");
    let mlp_hc_inject_g = golden.f32("mlp_hc_inject");
    let attn_out_test = golden.f32("attn_out_test");

    let index = read_index(model_dir);

    // Layer 0 weights
    let attn_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", model_dir);
    let attn_w_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", model_dir);
    let attn_w_inject = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", model_dir);
    let attn_w_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", model_dir);

    let mlp_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", model_dir);
    let mlp_w_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", model_dir);
    let mlp_w_inject = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight", model_dir);
    let mlp_w_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", model_dir);

    let gate_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.gate.weight", model_dir);

    let se_gate = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", model_dir);
    let se_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", model_dir);
    let se_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", model_dir);
    let se_gatew = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert_gate.weight", model_dir);

    // checkshapes
    println!("  attn_hc: norm {} / down {} / inject {} / up {}", attn_norm.len(), attn_w_down.len(), attn_w_inject.len(), attn_w_up.len());
    println!("  mlp_hc: norm {} / down {} / inject {} / up {}", mlp_norm.len(), mlp_w_down.len(), mlp_w_inject.len(), mlp_w_up.len());
    println!("  gate_w {}, se_gate {}, se_up {}, se_down {}", gate_w.len(), se_gate.len(), se_up.len(), se_down.len());

    // attn_hc (mix path)
    let h = h0.clone();  // [4*2048]
    let mut block_in = vec![0f32; 2048];
    let mut xn = vec![0f32; 4 * 2048];
    let mut lowrank = vec![0f32; 256];
    let mut injection = vec![0f32; 4];
    let ms_attn_hc = unsafe {
        qwen4_hc_forward_time(
            h.as_ptr(), attn_norm.as_ptr(),
            attn_w_down.as_ptr(), attn_w_inject.as_ptr(), attn_w_up.as_ptr(),
            block_in.as_mut_ptr(), xn.as_mut_ptr(), lowrank.as_mut_ptr(), injection.as_mut_ptr(),
            2048, 4, 256, 1e-6, 100, 100,
        )
    };

    println!("\n-- attn_hc (mix) --");
    println!("  avg latency: {:.2} us", ms_attn_hc * 1000.0);
    println!("  block_in: cosine_sim = {:.6}, max_abs_err = {:.3e}", cosine_sim(&block_in, &attn_hc_block_in_g), max_abs_err(&block_in, &attn_hc_block_in_g));
    println!("  injection: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&injection, &attn_hc_inject_g), max_abs_err(&injection, &attn_hc_inject_g));

    // router
    let moe_in = block_in.clone();
    let mut logits = vec![0f32; 256];
    unsafe { qwen4_gemv_fp32(gate_w.as_ptr(), moe_in.as_ptr(), logits.as_mut_ptr(), 256, 2048); }

    let mut probs: Vec<f32> = Vec::with_capacity(256);
    // softmax
    let max_l = logits.iter().cloned().fold(-f32::INFINITY, f32::max);
    for &l in &logits { probs.push(((l - max_l).exp())); }
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() { *p /= sum; }
    // top-8
    let mut by_prob: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    by_prob.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top8: Vec<(usize, f32)> = by_prob[..8].to_vec();
    let ids: Vec<i32> = top8.iter().map(|(i, _)| *i as i32).collect();
    let weights: Vec<f32> = {
        let mut ws: Vec<f32> = top8.iter().map(|(_, p)| *p).collect();
        let sum: f32 = ws.iter().sum();
        for w in ws.iter_mut() { *w /= sum; }
        ws
    };

    let mut ids_match = 0usize;
    for (i, id) in ids.iter().enumerate() {
        if *id == router_top8_ids_g[i] { ids_match += 1; }
    }
    let mut w_err = 0f32;
    for i in 0..8 {
        let d = (weights[i] - router_top8_weights_g[i]).abs();
        if d > w_err { w_err = d; }
    }
    println!("\n-- MoE router --");
    println!("  top8 IDs match: {}/8  (ids={:?})", ids_match, ids);
    println!("  top8 weights: max_abs_err = {:.3e}", w_err);
    println!("  golden ids:  {:?}", router_top8_ids_g);

    // load 8 experts
    let mut packed_gate = Vec::new();
    let mut scales_gate = Vec::new();
    let mut ts_gate: Vec<f32> = Vec::new();
    let mut packed_up = Vec::new();
    let mut scales_up = Vec::new();
    let mut ts_up: Vec<f32> = Vec::new();
    let mut packed_down = Vec::new();
    let mut scales_down = Vec::new();
    let mut ts_down: Vec<f32> = Vec::new();
    for i in 0..8 {
        let id = ids[i];
        let pk_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight", id);
        let sc_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight_scale", id);
        let ts_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight_scale_2", id);
        let pk_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight", id);
        let sc_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight_scale", id);
        let ts_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight_scale_2", id);
        let pk_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight", id);
        let sc_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight_scale", id);
        let ts_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight_scale_2", id);

        let (_dt, buf_g) = load_tensor_bytes(&index, &pk_g, model_dir);
        let (_dt, buf_sc_g) = load_tensor_bytes(&index, &sc_g, model_dir);
        let (_dt, buf_ts_g) = load_tensor_bytes(&index, &ts_g, model_dir);
        let (_dt, buf_u) = load_tensor_bytes(&index, &pk_u, model_dir);
        let (_dt, buf_sc_u) = load_tensor_bytes(&index, &sc_u, model_dir);
        let (_dt, buf_ts_u) = load_tensor_bytes(&index, &ts_u, model_dir);
        let (_dt, buf_d) = load_tensor_bytes(&index, &pk_d, model_dir);
        let (_dt, buf_sc_d) = load_tensor_bytes(&index, &sc_d, model_dir);
        let (_dt, buf_ts_d) = load_tensor_bytes(&index, &ts_d, model_dir);

        packed_gate.extend_from_slice(&buf_g);
        scales_gate.extend_from_slice(&buf_sc_g);
        ts_gate.push(f32::from_le_bytes(buf_ts_g[..4].try_into().unwrap()));
        packed_up.extend_from_slice(&buf_u);
        scales_up.extend_from_slice(&buf_sc_u);
        ts_up.push(f32::from_le_bytes(buf_ts_u[..4].try_into().unwrap()));
        packed_down.extend_from_slice(&buf_d);
        scales_down.extend_from_slice(&buf_sc_d);
        ts_down.push(f32::from_le_bytes(buf_ts_d[..4].try_into().unwrap()));
    }

    // MoE — GPU
    let mut out = vec![0f32; 2048];
    let mut experts_out_engine = vec![0f32; 2048];
    let mut shared_out_engine = vec![0f32; 2048];
    let ms_moe = unsafe {
        qwen4_moe_forward_time(
            moe_in.as_ptr(), gate_w.as_ptr(),
            se_gatew.as_ptr(), se_gate.as_ptr(), se_up.as_ptr(), se_down.as_ptr(),
            packed_gate.as_ptr(), scales_gate.as_ptr(), ts_gate.as_ptr(),
            packed_up.as_ptr(), scales_up.as_ptr(), ts_up.as_ptr(),
            packed_down.as_ptr(), scales_down.as_ptr(), ts_down.as_ptr(),
            weights.as_ptr(),
            out.as_mut_ptr(), experts_out_engine.as_mut_ptr(), shared_out_engine.as_mut_ptr(),
            2048, 512, 100, 100,
        )
    };

    // compare MoE
    println!("\n-- MoE --");
    println!("  avg latency: {:.2} us", ms_moe * 1000.0);
    println!("  experts_out: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&experts_out_engine, &experts_out_g), max_abs_err(&experts_out_engine, &experts_out_g));
    println!("  shared_out: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&shared_out_engine, &shared_out_g), max_abs_err(&shared_out_engine, &shared_out_g));
    println!("  moe_total_out: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&out, &moe_total_out_g), max_abs_err(&out, &moe_total_out_g));

    // mlp_hc (combine_and_mix)
    let combined_engine = h0.clone();  // start as h0, combine_4stream writes into this
    let mut combined_out = vec![0f32; 4 * 2048];
    let mut xn_m = vec![0f32; 4 * 2048];
    let mut block_in_m = vec![0f32; 2048];
    let mut injection_m = vec![0f32; 4];
    let ms_mlp_hc = unsafe {
        qwen4_hc_combine_forward_time(
            combined_engine.as_ptr(), attn_out_test.as_ptr(), injection.as_ptr(),
            mlp_norm.as_ptr(),
            mlp_w_down.as_ptr(), mlp_w_inject.as_ptr(), mlp_w_up.as_ptr(),
            combined_out.as_mut_ptr(), xn_m.as_mut_ptr(), block_in_m.as_mut_ptr(), injection_m.as_mut_ptr(),
            2048, 4, 256, 1e-6, 100, 100,
        )
    };

    println!("\n-- mlp_hc (combine_and_mix) --");
    println!("  avg latency: {:.2} us", ms_mlp_hc * 1000.0);
    println!("  combined: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&combined_out, &mlp_hc_h_out_g), max_abs_err(&combined_out, &mlp_hc_h_out_g));
    println!("  block_in: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&block_in_m, &mlp_hc_block_in_g), max_abs_err(&block_in_m, &mlp_hc_block_in_g));
    println!("  injection: cos = {:.6}, max_abs_err = {:.3e}", cosine_sim(&injection_m, &mlp_hc_inject_g), max_abs_err(&injection_m, &mlp_hc_inject_g));
}

// ============================================================================
// M2-B2: GDN + full Layer 0 2-token parity
// ============================================================================

extern "C" {
    fn qwen4_gdn_forward_time(
        x: *const f32,
        qkv_w: *const f32, z_w: *const f32, a_w: *const f32, b_w: *const f32,
        A_log: *const f32, dt_bias: *const f32,
        conv_w: *const f32, norm_w: *const f32, out_proj_w: *const f32,
        attn_out: *mut f32,
        conv_state_in: *const f32, conv_state_out: *mut f32,
        temporal_state_in: *const f32, temporal_state_out: *mut f32,
        warmup: i32, iters: i32,
    ) -> f32;
}

fn repeat4(x: &[f32]) -> Vec<f32> {
    let mut h = Vec::with_capacity(4 * x.len());
    for _ in 0..4 { h.extend_from_slice(x); }
    h
}

fn parity_layer0_full(model_dir: &Path, golden_path: &Path) {
    println!("== parity-layer0-full ==");
    let golden = Golden::load(golden_path);
    println!("  golden loaded: {} bytes", golden.data.len());

    let index = read_index(model_dir);

    // load weights
    let attn_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", model_dir);
    let attn_w_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", model_dir);
    let attn_w_inject = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", model_dir);
    let attn_w_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", model_dir);
    let mlp_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", model_dir);
    let mlp_w_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", model_dir);
    let mlp_w_inject = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight", model_dir);
    let mlp_w_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", model_dir);

    let qkv_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", model_dir);
    let z_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.in_proj_z.weight", model_dir);
    let a_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.in_proj_a.weight", model_dir);
    let b_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.in_proj_b.weight", model_dir);
    let A_log = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.A_log", model_dir);
    let dt_bias = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.dt_bias", model_dir);
    let conv1d_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.conv1d.weight", model_dir);
    let norm_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.norm.weight", model_dir);
    let out_proj_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.linear_attn.out_proj.weight", model_dir);

    let gate_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.gate.weight", model_dir);
    let se_gate = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", model_dir);
    let se_up = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", model_dir);
    let se_down = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", model_dir);
    let se_gatew = load_checkpoint_tensor_f32(&index, "model.language_model.layers.0.mlp.shared_expert_gate.weight", model_dir);

    // embeddings
    let embed = load_checkpoint_tensor_f32(&index, "model.language_model.embed_tokens.weight", model_dir);

    let x_embed_t0 = golden.f32("x_embed_t0");
    let x_embed_t1 = golden.f32("x_embed_t1");

    let mut conv_state_now: Vec<f32> = vec![0f32; 8192 * 3];
    let mut temporal_state_now: Vec<f32> = vec![0f32; 32 * 128 * 128];

    let mut last_attn_block_in = vec![0f32; 2048];
    let mut last_attn_injection: Vec<f32> = vec![0f32; 4];
    let mut phase_times_attn_hc = 0f64;
    let mut phase_times_gdn = 0f64;
    let mut phase_times_mlp_hc = 0f64;
    let mut phase_times_moe = 0f64;

    for (step_idx, (x_embed_t, tag)) in [(x_embed_t0.clone(), "t0"), (x_embed_t1.clone(), "t1")].iter().enumerate() {
        println!("\n--- token {} ({}) ---", step_idx, tag);

        let h0 = repeat4(x_embed_t);

        // golden outputs
        let golden_gdn_out = golden.f32(&format!("gdn_out_{}", tag));
        let golden_conv_state = golden.f32(&format!("conv_state_{}", tag));
        let golden_temporal_state = golden.f32(&format!("temporal_state_{}", tag));
        let golden_moe_out = golden.f32(&format!("moe_out_{}", tag));
        let golden_top8_ids = golden.i32(&format!("top8_ids_{}", tag));
        let golden_h_after = golden.f32(&format!("h_after_mlp_hc_{}", tag));
        let golden_attn_block_in = golden.f32(&format!("attn_block_in_{}", tag));
        let golden_mlp_block_in = golden.f32(&format!("mlp_block_in_{}", tag));

        // attn_hc mix
        let mut block_in = vec![0f32; 2048];
        let mut xn = vec![0f32; 4 * 2048];
        let mut lowrank = vec![0f32; 256];
        let mut injection = vec![0f32; 4];
        let ms_attn_hc = unsafe {
            qwen4_hc_forward_time(
                h0.as_ptr(), attn_norm.as_ptr(),
                attn_w_down.as_ptr(), attn_w_inject.as_ptr(), attn_w_up.as_ptr(),
                block_in.as_mut_ptr(), xn.as_mut_ptr(), lowrank.as_mut_ptr(), injection.as_mut_ptr(),
                2048, 4, 256, 1e-6, 100, 100,
            )
        } as f64;
        phase_times_attn_hc += ms_attn_hc;

        // check attn_hc
        println!("  attn_hc: block_in cos = {:.6}, max_abs_err = {:.3e}, latency = {:.2} us",
                 cosine_sim(&block_in, &golden_attn_block_in), max_abs_err(&block_in, &golden_attn_block_in), ms_attn_hc * 1000.0);

        // GDN
        let mut attn_out = vec![0f32; 2048];
        let mut conv_state_out = vec![0f32; 8192 * 3];
        let mut temporal_state_out = vec![0f32; 32 * 128 * 128];
        let ms_gdn = unsafe {
            qwen4_gdn_forward_time(
                block_in.as_ptr(),
                qkv_w.as_ptr(), z_w.as_ptr(), a_w.as_ptr(), b_w.as_ptr(),
                A_log.as_ptr(), dt_bias.as_ptr(),
                conv1d_w.as_ptr(), norm_w.as_ptr(), out_proj_w.as_ptr(),
                attn_out.as_mut_ptr(),
                conv_state_now.as_ptr(), conv_state_out.as_mut_ptr(),
                temporal_state_now.as_ptr(), temporal_state_out.as_mut_ptr(),
                100, 100,
            )
        } as f64;
        phase_times_gdn += ms_gdn;

        // check GDN
        println!("  GDN: attn_out cos = {:.6}, max_abs_err = {:.3e}, latency = {:.2} us",
                 cosine_sim(&attn_out, &golden_gdn_out), max_abs_err(&attn_out, &golden_gdn_out), ms_gdn * 1000.0);
        println!("  conv_state: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&conv_state_out, &golden_conv_state), max_abs_err(&conv_state_out, &golden_conv_state));
        println!("  temporal_state: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&temporal_state_out, &golden_temporal_state), max_abs_err(&temporal_state_out, &golden_temporal_state));

        // mlp_hc (combine_and_mix)
        let mut combined_out = vec![0f32; 4 * 2048];
        let mut xn_m = vec![0f32; 4 * 2048];
        let mut block_in_m = vec![0f32; 2048];
        let mut injection_m = vec![0f32; 4];
        let ms_mlp_hc = unsafe {
            qwen4_hc_combine_forward_time(
                h0.as_ptr(), attn_out.as_ptr(), injection.as_ptr(),
                mlp_norm.as_ptr(),
                mlp_w_down.as_ptr(), mlp_w_inject.as_ptr(), mlp_w_up.as_ptr(),
                combined_out.as_mut_ptr(), xn_m.as_mut_ptr(), block_in_m.as_mut_ptr(), injection_m.as_mut_ptr(),
                2048, 4, 256, 1e-6, 100, 100,
            )
        } as f64;
        phase_times_mlp_hc += ms_mlp_hc;

        println!("  mlp_hc: block_in cos = {:.6}, max_abs_err = {:.3e}, latency = {:.2} us",
                 cosine_sim(&block_in_m, &golden_mlp_block_in), max_abs_err(&block_in_m, &golden_mlp_block_in), ms_mlp_hc * 1000.0);
        println!("  h_after_mlp_hc: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&combined_out, &golden_h_after), max_abs_err(&combined_out, &golden_h_after));

        // MoE
        let moe_in = block_in_m.clone();
        let mut logits = vec![0f32; 256];
        unsafe { qwen4_gemv_fp32(gate_w.as_ptr(), moe_in.as_ptr(), logits.as_mut_ptr(), 256, 2048); }

        let mut probs: Vec<f32> = Vec::with_capacity(256);
        let max_l = logits.iter().cloned().fold(-f32::INFINITY, f32::max);
        for &l in &logits { probs.push((l - max_l).exp()); }
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() { *p /= sum; }
        let mut by_prob: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
        by_prob.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top8: Vec<(usize, f32)> = by_prob[..8].to_vec();
        let ids: Vec<i32> = top8.iter().map(|(i, _)| *i as i32).collect();
        let weights: Vec<f32> = {
            let mut ws: Vec<f32> = top8.iter().map(|(_, p)| *p).collect();
            let sum: f32 = ws.iter().sum();
            for w in ws.iter_mut() { *w /= sum; }
            ws
        };

        let mut ids_match = 0usize;
        for (i, id) in ids.iter().enumerate() {
            if *id == golden_top8_ids[i] { ids_match += 1; }
        }

        // load experts
        let mut packed_gate = Vec::new();
        let mut scales_gate = Vec::new();
        let mut ts_gate: Vec<f32> = Vec::new();
        let mut packed_up = Vec::new();
        let mut scales_up = Vec::new();
        let mut ts_up: Vec<f32> = Vec::new();
        let mut packed_down = Vec::new();
        let mut scales_down = Vec::new();
        let mut ts_down: Vec<f32> = Vec::new();
        for i in 0..8 {
            let id = ids[i];
            let pk_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight", id);
            let sc_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight_scale", id);
            let ts_g = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight_scale_2", id);
            let pk_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight", id);
            let sc_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight_scale", id);
            let ts_u = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight_scale_2", id);
            let pk_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight", id);
            let sc_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight_scale", id);
            let ts_d = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight_scale_2", id);

            let (_dt, buf_g) = load_tensor_bytes(&index, &pk_g, model_dir);
            let (_dt, buf_sc_g) = load_tensor_bytes(&index, &sc_g, model_dir);
            let (_dt, buf_ts_g) = load_tensor_bytes(&index, &ts_g, model_dir);
            let (_dt, buf_u) = load_tensor_bytes(&index, &pk_u, model_dir);
            let (_dt, buf_sc_u) = load_tensor_bytes(&index, &sc_u, model_dir);
            let (_dt, buf_ts_u) = load_tensor_bytes(&index, &ts_u, model_dir);
            let (_dt, buf_d) = load_tensor_bytes(&index, &pk_d, model_dir);
            let (_dt, buf_sc_d) = load_tensor_bytes(&index, &sc_d, model_dir);
            let (_dt, buf_ts_d) = load_tensor_bytes(&index, &ts_d, model_dir);

            packed_gate.extend_from_slice(&buf_g);
            scales_gate.extend_from_slice(&buf_sc_g);
            ts_gate.push(f32::from_le_bytes(buf_ts_g[..4].try_into().unwrap()));
            packed_up.extend_from_slice(&buf_u);
            scales_up.extend_from_slice(&buf_sc_u);
            ts_up.push(f32::from_le_bytes(buf_ts_u[..4].try_into().unwrap()));
            packed_down.extend_from_slice(&buf_d);
            scales_down.extend_from_slice(&buf_sc_d);
            ts_down.push(f32::from_le_bytes(buf_ts_d[..4].try_into().unwrap()));
        }

        let mut out = vec![0f32; 2048];
        let mut experts_out = vec![0f32; 2048];
        let mut shared_out = vec![0f32; 2048];
        let ms_moe = unsafe {
            qwen4_moe_forward_time(
                moe_in.as_ptr(), gate_w.as_ptr(),
                se_gatew.as_ptr(), se_gate.as_ptr(), se_up.as_ptr(), se_down.as_ptr(),
                packed_gate.as_ptr(), scales_gate.as_ptr(), ts_gate.as_ptr(),
                packed_up.as_ptr(), scales_up.as_ptr(), ts_up.as_ptr(),
                packed_down.as_ptr(), scales_down.as_ptr(), ts_down.as_ptr(),
                weights.as_ptr(),
                out.as_mut_ptr(), experts_out.as_mut_ptr(), shared_out.as_mut_ptr(),
                2048, 512, 100, 100,
            )
        } as f64;
        phase_times_moe += ms_moe;

        println!("  MoE: cos = {:.6}, max_abs_err = {:.3e}, latency = {:.2} us",
                 cosine_sim(&out, &golden_moe_out), max_abs_err(&out, &golden_moe_out), ms_moe * 1000.0);
        println!("  top8 IDs match: {}/8  (ids={:?})", ids_match, ids);

        conv_state_now = conv_state_out;
        temporal_state_now = temporal_state_out;
    }

    // summary
    println!("\n== full pipeline timing (2 tokens, avg per token) ==");
    let total_ms = phase_times_attn_hc + phase_times_gdn + phase_times_mlp_hc + phase_times_moe;
    println!("  attn_hc:  {:.2} us/token", phase_times_attn_hc / 2.0 * 1000.0);
    println!("  GDN:      {:.2} us/token", phase_times_gdn / 2.0 * 1000.0);
    println!("  mlp_hc:   {:.2} us/token", phase_times_mlp_hc / 2.0 * 1000.0);
    println!("  MoE:      {:.2} us/token", phase_times_moe / 2.0 * 1000.0);
    println!("  TOTAL:    {:.2} us/token  (~{}x for 30-layer GDN stack: {:.1} ms)", total_ms / 2.0 * 1000.0, 30, (phase_times_gdn / 2.0) * 30.0);
}

// ===============================================================================
// M2-B3: PLE + QSA parity engine
// ===============================================================================

fn lcg_hidden_states(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed & 0xFFFFFFFF;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = ((s >> 8) as f32) / (1u32 << 24) as f32;
        vals.push((v * 2.0 - 1.0) * scale);
    }
    vals
}

fn fp8_e4m3_to_f32_vec(buf: &[u8]) -> Vec<f32> {
    buf.iter().map(|&b| fp8_e4m3_to_f32(b)).collect()
}

fn gold_f32(g: &Golden, key: &str) -> Vec<f32> { g.f32(key) }
fn gold_i32(g: &Golden, key: &str) -> Vec<i32> { g.i32(key) }

fn read_ple_row_rust(shard_idx: usize, row_in_shard: usize, model_dir: &Path) -> Vec<u8> {
    let idx = read_index(model_dir);
    let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{}.weight", shard_idx);
    let shard_path = model_dir.join(match idx.get("weight_map").and_then(|m| m.get(&key)).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing ple shard key {}", key),
    });
    let (header_len, header_str) = read_header(&shard_path);
    let _ = header_len;
    let hj = parse_json(&header_str);
    let spec = match hj.get(&key) {
        Some(s) => s,
        None => panic!("missing in shard {}", key),
    };
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let off0 = offs[0].num().unwrap() as u64;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&shard_path).unwrap();
    let file_hdr_len = read_header(&shard_path).0;
    f.seek(SeekFrom::Start(8 + file_hdr_len + off0 + row_in_shard as u64 * 128)).unwrap();
    let mut buf = vec![0u8; 128];
    f.read_exact(&mut buf).unwrap();
    buf
}

fn compute_ple_ids_rust(token_id: i64, prev_tokens: [i64; 2], multipliers: [i64; 3], sizes: [i64; 16], offsets: [i64; 16], eos: i64) -> Vec<i64> {
    const HEADS: usize = 16;
    let mut ids = Vec::with_capacity(HEADS);
    for h in 0..HEADS {
        let ngram_order = h / 8 + 2;
        let mut term = token_id.wrapping_mul(multipliers[0]);
        let cand1 = prev_tokens[1];
        if ngram_order > 1 {
            term ^= cand1.wrapping_mul(multipliers[1]);
        }
        let crossed = cand1 == eos;
        let mut cand2 = prev_tokens[0];
        if crossed {
            cand2 = eos;
        }
        if ngram_order > 2 {
            term ^= cand2.wrapping_mul(multipliers[2]);
        }
        let size = sizes[h];
        let offset = offsets[h];
        // remainder semantics (torch.remainder)
        let rem = ((term % size) + size) % size;
        ids.push(rem + offset);
    }
    ids
}

fn gemma_rmsnorm_rust(stream: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = stream.len();
    let var: f32 = stream.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv_rms = (var + eps).sqrt().recip();
    stream.iter().zip(w.iter()).map(|(&v, &wi)| v * inv_rms * (1.0 + wi)).collect()
}

fn silu_rust(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_rust(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn ple_gate_rust(key: &[f32], value: &[f32], hidden: &[f32],
                 norm_key_w: &[f32], norm_query_w: &[f32], norm_conv_w: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut gated = vec![0f32; 4 * 2048];
    let mut normed = vec![0f32; 4 * 2048];
    for s in 0..4 {
        let k_s = &key[s * 2048..(s + 1) * 2048];
        let q_s = &hidden[s * 2048..(s + 1) * 2048];
        let nk = norm_key_w[s * 2048..(s + 1) * 2048].to_vec();
        let nq = norm_query_w[s * 2048..(s + 1) * 2048].to_vec();
        let ncw = norm_conv_w[s * 2048..(s + 1) * 2048].to_vec();
        let k_n = gemma_rmsnorm_rust(k_s, &nk, eps);
        let q_n = gemma_rmsnorm_rust(q_s, &nq, eps);
        let dot: f32 = k_n.iter().zip(q_n.iter()).map(|(a, b)| a * b).sum();
        let d = dot / (2048.0f32.sqrt());
        let sign = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
        let magnitude = (d.abs().max(1e-6)).sqrt();
        let g = sigmoid_rust(sign * magnitude);
        let gated_s: Vec<f32> = value.iter().map(|&v| g * v).collect();
        gated[s * 2048..(s + 1) * 2048].copy_from_slice(&gated_s);
        let var: f32 = gated_s.iter().map(|v| v * v).sum::<f32>() / 2048.0;
        let inv_rms = (var + eps).sqrt().recip();
        let normed_s: Vec<f32> = gated_s.iter().zip(ncw.iter()).map(|(&v, &w)| v * inv_rms * (1.0 + w)).collect();
        normed[s * 2048..(s + 1) * 2048].copy_from_slice(&normed_s);
    }
    (gated, normed)
}

fn dilated_conv1d_decode_rust(x_in: &[f32], conv_w: &[f32], state_in: &[f32], dilation: usize, kernel_size: usize, state_len: usize) -> (Vec<f32>, Vec<f32>) {
    let dim = x_in.len();
    let mut out = vec![0f32; dim];
    let mut new_state = vec![0f32; dim * state_len];
    for i in 0..dim {
        let mut acc = 0f32;
        for k in 0..kernel_size {
            let h = dilation * k;
            let tap = if h <= state_len - 1 { state_in[i * state_len + h] } else { x_in[i] };
            acc += conv_w[i * kernel_size + k] * tap;
        }
        out[i] = acc / (1.0 + (-acc).exp());
    }
    for i in 0..dim {
        for j in 0..state_len {
            if j < state_len - 1 {
                new_state[i * state_len + j] = state_in[i * state_len + j + 1];
            } else {
                new_state[i * state_len + j] = x_in[i];
            }
        }
    }
    (out, new_state)
}

fn load_checkpoint_tensor_i64(index: &Json, key: &str, model_dir: &Path) -> Vec<i64> {
    let shard = match index.get("weight_map").and_then(|m| m.get(key)).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing {}", key),
    };
    let file_path = model_dir.join(&shard);
    let (_header_len, header_str) = read_header(&file_path);
    let hj = parse_json(&header_str);
    let spec = hj.get(key).unwrap();
    let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
    assert_eq!(dtype, "I64", "unexpected dtype {} for {}", dtype, key);
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let end = offs[1].num().unwrap() as u64;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&file_path).unwrap();
    let file_hdr_len = read_header(&file_path).0;
    f.seek(SeekFrom::Start(8 + file_hdr_len + start)).unwrap();
    let mut buf = vec![0u8; (end - start) as usize];
    f.read_exact(&mut buf).unwrap();
    buf.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn parity_layer1_ple(model_dir: &Path, golden_path: &Path) {
    println!("== parity-layer1-ple ==");
    let golden = Golden::load(golden_path);

    // load weights from checkpoint
    let index = read_index(model_dir);
    let key_proj_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.key_proj.weight", model_dir);
    let value_proj_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.value_proj.weight", model_dir);
    let norm_key_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.norm_key.weight", model_dir);
    let norm_query_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.norm_query.weight", model_dir);
    let norm_conv_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.norm_conv.weight", model_dir);
    let conv_w = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.conv1d.weight", model_dir);

    // hash buffers from checkpoint
    let mult_flat = load_checkpoint_tensor_i64(&index, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", model_dir);
    let sizes_flat = load_checkpoint_tensor_i64(&index, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", model_dir);
    let offsets_flat = load_checkpoint_tensor_i64(&index, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", model_dir);
    let weight_scale = load_checkpoint_tensor_f32(&index, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", model_dir)[0];

    // convert to i64
    let mut multipliers = [0i64; 3];
    for (i, &x) in mult_flat.iter().take(3).enumerate() { multipliers[i] = x; }
    let mut sizes = [0i64; 16];
    for (i, &x) in sizes_flat.iter().take(16).enumerate() { sizes[i] = x; }
    let mut offsets = [0i64; 16];
    for (i, &x) in offsets_flat.iter().take(16).enumerate() { offsets[i] = x; }

    let raw_sum = sizes.iter().sum::<i64>();
    let org_vocab_size = ((raw_sum + 511) / 512) * 512;
    let shard_size = ((org_vocab_size + 127) / 128) as usize;
    println!("  org_vocab_size={}, shard_size={}", org_vocab_size, shard_size);

    let tokens = [9707i32, 11i32, 995i32];
    let eos: i64 = 248044;
    let mut conv_state_now = vec![0f32; 8192 * 9];
    let mut ple_gate_total_time = 0f64;
    let mut conv_total_time = 0f64;
    let mut gate_projection_total_time = 0f64;
    let mut final_total_time = 0f64;

    for t_idx in 0..3 {
        println!("\n--- token {} ---", t_idx);
        let token_id = tokens[t_idx] as i64;
        let hidden = lcg_hidden_states((1234 + t_idx) as u32, 8192, 0.5);

        // prev tokens — EOS for empty slots
        let eos_i64 = 248044i64;
        let prev_tokens: [i64; 2] = if t_idx == 0 {
            [eos_i64, eos_i64]
        } else if t_idx == 1 {
            [eos_i64, tokens[0] as i64]
        } else {
            [tokens[0] as i64, tokens[1] as i64]
        };

        // ngram ids
        let ids = compute_ple_ids_rust(token_id, prev_tokens, multipliers, sizes, offsets, eos);
        let golden_ids = golden.i32(&format!("ngram_ids_t{}", t_idx));
        let mut ids_match = 0usize;
        for (a, &b) in ids.iter().enumerate() {
            if b as i32 == golden_ids[a] { ids_match += 1; }
        }
        println!("  ngram_ids match: {}/16", ids_match);

        // gather rows (on demand)
        let mut ple_embed = vec![0f32; 2048];
        let mut gather_time = std::time::Instant::now();
        for h in 0..16 {
            let gid = ids[h];
            let shard_idx = (gid / shard_size as i64) as usize;
            let row_in_shard = (gid % shard_size as i64) as usize;
            let raw = read_ple_row_rust(shard_idx, row_in_shard, model_dir);
            let row = fp8_e4m3_to_f32_vec(&raw);
            for (j, &r) in row.iter().enumerate() {
                ple_embed[h * 128 + j] = r * weight_scale;
            }
        }
        let _gather_ms = gather_time.elapsed().as_secs_f64() * 1000.0;

        // kv_proj (key, value) via CUDA
        let mut key = vec![0f32; 8192];
        let mut value = vec![0f32; 2048];
        let kv_t0 = std::time::Instant::now();
        unsafe {
            qwen4_gemv_fp32(key_proj_w.as_ptr(), ple_embed.as_ptr(), key.as_mut_ptr(), 8192, 2048);
            qwen4_gemv_fp32(value_proj_w.as_ptr(), ple_embed.as_ptr(), value.as_mut_ptr(), 2048, 2048);
        }
        let kv_ms = kv_t0.elapsed().as_secs_f64() * 1000.0;
        gate_projection_total_time += kv_ms;

        // ple_gate (Rust)
        let gate_t0 = std::time::Instant::now();
        let (gated, conv_input) = ple_gate_rust(&key, &value, &hidden, &norm_key_w, &norm_query_w, &norm_conv_w, 1e-6);
        let gate_ms = gate_t0.elapsed().as_secs_f64() * 1000.0;
        ple_gate_total_time += gate_ms;

        // dilated conv
        let conv_t0 = std::time::Instant::now();
        let (conv_output, new_conv_state) = dilated_conv1d_decode_rust(&conv_input, &conv_w, &conv_state_now, 3, 4, 9);
        let conv_ms = conv_t0.elapsed().as_secs_f64() * 1000.0;
        conv_total_time += conv_ms;

        // final
        let final_t0 = std::time::Instant::now();
        let mut ple_out = Vec::with_capacity(8192);
        for i in 0..8192 {
            ple_out.push(hidden[i] + gated[i] + conv_output[i]);
        }
        let final_ms = final_t0.elapsed().as_secs_f64() * 1000.0;
        final_total_time += final_ms;

        // compare
        let golden_embed = golden.f32(&format!("ple_embed_t{}", t_idx));
        let golden_ple_out = golden.f32(&format!("ple_out_t{}", t_idx));
        let golden_conv_state = golden.f32(&format!("conv_state_t{}", t_idx));
        let golden_hidden = golden.f32(&format!("hidden_t{}", t_idx));

        println!("  ple_embed: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&ple_embed, &golden_embed), max_abs_err(&ple_embed, &golden_embed));
        println!("  ple_out:   cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&ple_out, &golden_ple_out), max_abs_err(&ple_out, &golden_ple_out));
        println!("  conv_state: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&new_conv_state, &golden_conv_state), max_abs_err(&new_conv_state, &golden_conv_state));

        conv_state_now = new_conv_state;
    }

    println!("\n  averages (3 tokens):");
    println!("    kv_proj (CUDA):     {:.2} us/token", gate_projection_total_time / 3.0 * 1000.0);
    println!("    ple_gate (Rust):    {:.2} us/token", ple_gate_total_time / 3.0 * 1000.0);
    println!("    dilated conv (Rust):{:.2} us/token", conv_total_time / 3.0 * 1000.0);
    println!("    final combine (Rust):{:.2} us/token", final_total_time / 3.0 * 1000.0);
}

// ===============================================================================
// M2-B3: QSA parity engine (Layer 3)
// ===============================================================================

fn gemma_rmsnorm_qsa_rust(stream: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = stream.len();
    let var: f32 = stream.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv_rms = (var + eps).sqrt().recip();
    stream.iter().zip(w.iter()).map(|(&v, &wi)| v * inv_rms * (1.0 + wi)).collect()
}

fn build_cos_sin_cache_rust(max_pos: usize, rotary_dim: usize, theta: f32) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut cache = vec![0f32; max_pos * rotary_dim];
    for pos in 0..max_pos {
        for i in 0..half {
            let freq = 1.0f32 / (theta.powf((i as f32) / (half as f32)));
            let angle = (pos as f32) * freq;
            cache[pos * rotary_dim + i] = angle.cos();
            cache[pos * rotary_dim + half + i] = angle.sin();
        }
    }
    cache
}

fn rope_neox_rust(x: &[f32], position: usize, cos_sin_cache: &[f32], rotary_dim: usize) -> Vec<f32> {
    let half = rotary_dim / 2;
    let cos = &cos_sin_cache[position * rotary_dim..position * rotary_dim + half];
    let sin = &cos_sin_cache[position * rotary_dim + half..position * rotary_dim + rotary_dim];
    let mut out = x.to_vec();
    for i in 0..half {
        let rot1 = x[i];
        let rot2 = x[half + i];
        out[i] = rot1 * cos[i] - rot2 * sin[i];
        out[half + i] = rot2 * cos[i] + rot1 * sin[i];
    }
    out
}

fn qsa_forward_rust(hidden: &[f32], W: &QsaWeights, cos_sin_cache: &[f32], position: usize,
                    kv_cache_k: &mut Vec<Vec<f32>>, kv_cache_v: &mut Vec<Vec<f32>>) -> QsaOutput {
    // projections
    let mut qkv_flat = vec![0f32; 8192];
    unsafe { qwen4_gemv_fp32(W.q_proj.as_ptr(), hidden.as_ptr(), qkv_flat.as_mut_ptr(), 8192, 2048); }
    let mut k_raw = vec![0f32; 512];
    unsafe { qwen4_gemv_fp32(W.k_proj.as_ptr(), hidden.as_ptr(), k_raw.as_mut_ptr(), 512, 2048); }
    let mut v_raw = vec![0f32; 512];
    unsafe { qwen4_gemv_fp32(W.v_proj.as_ptr(), hidden.as_ptr(), v_raw.as_mut_ptr(), 512, 2048); }

    // split
    let mut q_full = vec![0f32; 16 * 256];
    let mut gate_full = vec![0f32; 16 * 256];
    for h in 0..16 {
        for i in 0..256 {
            q_full[h * 256 + i] = qkv_flat[h * 512 + i];
            gate_full[h * 256 + i] = qkv_flat[h * 512 + 256 + i];
        }
    }

    // q/k RMSNorm + RoPE
    let mut q_after = vec![0f32; 16 * 256];
    let mut k_after = vec![0f32; 2 * 256];
    for h in 0..16 {
        let q_h = &q_full[h * 256..(h + 1) * 256];
        let n = gemma_rmsnorm_qsa_rust(q_h, &W.q_norm, 1e-6);
        let r = rope_neox_rust(&n, position, cos_sin_cache, 64);
        q_after[h * 256..(h + 1) * 256].copy_from_slice(&r);
    }
    for h in 0..2 {
        let k_h = &k_raw[h * 256..(h + 1) * 256];
        let n = gemma_rmsnorm_qsa_rust(k_h, &W.k_norm, 1e-6);
        let r = rope_neox_rust(&n, position, cos_sin_cache, 64);
        k_after[h * 256..(h + 1) * 256].copy_from_slice(&r);
    }

    // store in cache
    kv_cache_k.push(k_after.clone());
    kv_cache_v.push(v_raw.clone());

    // attention over the (growing) cache
    let seq_len = kv_cache_k.len();
    let mut attn_out_heads = vec![0f32; 16 * 256];
    for h in 0..16 {
        let kv_head = h / 8;
        let q_h = &q_after[h * 256..(h + 1) * 256];
        let mut scores = vec![0f32; seq_len];
        for j in 0..seq_len {
            let k_row = &kv_cache_k[j];
            let mut dot = 0f32;
            for c in 0..256 {
                dot += k_row[kv_head * 256 + c] * q_h[c];
            }
            scores[j] = dot * (256.0f32.powf(-0.5));
        }
        // softmax
        let max_s = scores.iter().cloned().fold(-f32::INFINITY, f32::max);
        for s in scores.iter_mut() { *s = (*s - max_s).exp(); }
        let sum: f32 = scores.iter().sum();
        for s in scores.iter_mut() { *s /= sum; }
        for j in 0..seq_len {
            let v_row = &kv_cache_v[j];
            let w = scores[j];
            for c in 0..256 {
                attn_out_heads[h * 256 + c] += w * v_row[kv_head * 256 + c];
            }
        }
    }

    // gate + o_proj
    let mut out_gated = vec![0f32; 16 * 256];
    for i in 0..16 * 256 {
        out_gated[i] = attn_out_heads[i] * sigmoid_rust(gate_full[i]);
    }
    let mut attn_out = vec![0f32; 2048];
    unsafe { qwen4_gemv_fp32(W.o_proj.as_ptr(), out_gated.as_ptr(), attn_out.as_mut_ptr(), 2048, 4096); }

    QsaOutput {
        attn_out,
        q_after_norm_rope: q_after,
        k_after_norm_rope: k_after,
        q_full,
        gate_full,
    }
}

struct QsaWeights {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_proj: Vec<f32>,
}

struct QsaOutput {
    attn_out: Vec<f32>,
    q_after_norm_rope: Vec<f32>,
    k_after_norm_rope: Vec<f32>,
    q_full: Vec<f32>,
    gate_full: Vec<f32>,
}

fn parity_layer3_qsa(model_dir: &Path, golden_path: &Path) {
    println!("== parity-layer3-qsa ==");
    let golden = Golden::load(golden_path);
    let index = read_index(model_dir);

    let q_proj = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.q_proj.weight", model_dir);
    let k_proj = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.k_proj.weight", model_dir);
    let v_proj = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.v_proj.weight", model_dir);
    let q_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.q_norm.weight", model_dir);
    let k_norm = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.k_norm.weight", model_dir);
    let o_proj = load_checkpoint_tensor_f32(&index, "model.language_model.layers.3.self_attn.o_proj.weight", model_dir);
    let W = QsaWeights { q_proj, k_proj, v_proj, q_norm, k_norm, o_proj };

    let cos_sin = build_cos_sin_cache_rust(100, 64, 10000000.0);

    let mut kv_cache_k: Vec<Vec<f32>> = Vec::new();
    let mut kv_cache_v: Vec<Vec<f32>> = Vec::new();

    let golden_k_cache = golden.f32("k_cache_final");
    let golden_v_cache = golden.f32("v_cache_final");

    let mut attn_out_rs_total = 0f64;
    let mut cache_k_out = vec![0f32; 3 * 512];
    let mut cache_v_out = vec![0f32; 3 * 512];

    for t in 0..3 {
        println!("\n--- token {} ---", t);
        let hidden = lcg_hidden_states((1234 + t) as u32, 2048, 0.5);

        let t_start = std::time::Instant::now();
        let out = qsa_forward_rust(&hidden, &W, &cos_sin, t, &mut kv_cache_k, &mut kv_cache_v);
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        attn_out_rs_total += elapsed_ms;

        let golden_attn_out = golden.f32(&format!("attn_out_t{}", t));
        let golden_q = golden.f32(&format!("q_after_norm_rope_t{}", t));
        let golden_k = golden.f32(&format!("k_after_norm_rope_t{}", t));

        println!("  attn_out: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&out.attn_out, &golden_attn_out), max_abs_err(&out.attn_out, &golden_attn_out));
        println!("  q_after_norm_rope: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&out.q_after_norm_rope, &golden_q), max_abs_err(&out.q_after_norm_rope, &golden_q));
        println!("  k_after_norm_rope: cos = {:.6}, max_abs_err = {:.3e}",
                 cosine_sim(&out.k_after_norm_rope, &golden_k), max_abs_err(&out.k_after_norm_rope, &golden_k));
    }

    // final KV cache comparison
    let mut cache_k_flat = Vec::new();
    let mut cache_v_flat = Vec::new();
    for k in &kv_cache_k { cache_k_flat.extend_from_slice(k); }
    for v in &kv_cache_v { cache_v_flat.extend_from_slice(v); }
    let mut cache_k_out_b = vec![0f32; 3 * 512];
    let mut cache_v_out_b = vec![0f32; 3 * 512];
    cache_k_out_b.copy_from_slice(&cache_k_flat);
    cache_v_out_b.copy_from_slice(&cache_v_flat);
    let golden_k_flat = golden_k_cache.clone();
    let golden_v_flat = golden_v_cache.clone();
    println!("\n  k_cache_final:   cos = {:.6}, max_abs_err = {:.3e}",
             cosine_sim(&cache_k_out_b, &golden_k_flat), max_abs_err(&cache_k_out_b, &golden_k_flat));
    println!("  v_cache_final:   cos = {:.6}, max_abs_err = {:.3e}",
             cosine_sim(&cache_v_out_b, &golden_v_flat), max_abs_err(&cache_v_out_b, &golden_v_flat));

    let avg_latency = attn_out_rs_total / 3.0 * 1000.0;
    println!("\n  per-token latency (Rust): {:.2} us", avg_latency);
}

// ===============================================================================
// M3-A: 4-layer full-stack parity + speed measurement
// ===============================================================================

fn load_checkpoint_tensor_bf16_bytes(index: &Json, key: &str, model_dir: &Path) -> Vec<u8> {
    let shard = match index.get("weight_map").and_then(|m| m.get(key)).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing {}", key),
    };
    let file_path = model_dir.join(&shard);
    let (header_len, header_str) = read_header(&file_path);
    let hj = parse_json(&header_str);
    let spec = match hj.get(key) { Some(s) => s, None => panic!("missing in shard: {}", key) };
    let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
    assert_eq!(dtype, "BF16", "expected BF16 for {}, got {}", key, dtype);
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let end = offs[1].num().unwrap() as u64;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&file_path).unwrap();
    f.seek(SeekFrom::Start(8 + header_len + start)).unwrap();
    let mut buf = vec![0u8; (end - start) as usize];
    f.read_exact(&mut buf).unwrap();
    buf
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    if x.is_nan() { return 0x7fc0; }
    if x.is_infinite() { return if x > 0.0 { 0x7f80 } else { 0xff80 }; }
    let bits = x.to_bits();
    (bits >> 16) as u16
}

fn f32_to_bf16_packed(weights: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; weights.len() * 2];
    for (i, &v) in weights.iter().enumerate() {
        let bits = f32_to_bf16_bits(v);
        out[i * 2] = (bits & 0xff) as u8;
        out[i * 2 + 1] = ((bits >> 8) & 0xff) as u8;
    }
    out
}

fn f32_to_fp8_e4m3(x: f32) -> u8 {
    if x.is_nan() { return 0x7f; }
    if x.is_infinite() { return if x > 0.0 { 0x7e } else { 0xff }; }
    if x == 0.0 { return 0x00; }
    let sign = if x < 0.0 { 0x80u8 } else { 0x00u8 };
    let a = x.abs();
    if a >= 448.0 { return sign | 0x7e; }
    if a < 2.0f32.powi(-6) {
        let mantissa = (a / 2.0f32.powi(-9)).round() as u8 & 0x07;
        return sign | mantissa;
    }
    let exp = (a.log2().floor() as i32) + 7;
    let significand = a / 2.0f32.powi(exp - 7);
    let mut mantissa = ((significand - 1.0) * 8.0).round() as u8;
    let mut exp_out = exp & 0x0f;
    if mantissa == 8 {
        mantissa = 0;
        exp_out = exp_out + 1;
        if (exp_out as u8 & 0x0f) >= 16 {
            return sign | 0x7e;
        }
    }
    sign | ((exp_out as u8) << 3) | mantissa
}

fn f32_to_fp8_per_row(weights: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut packed = vec![0u8; rows * cols];
    let mut scales = vec![0f32; rows];
    for r in 0..rows {
        let base = r * cols;
        let mut max_abs = 0f32;
        for c in 0..cols {
            let v = weights[base + c].abs();
            if v > max_abs { max_abs = v; }
        }
        let scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
        scales[r] = scale;
        for c in 0..cols {
            let s = weights[base + c] / scale;
            packed[base + c] = f32_to_fp8_e4m3(s);
        }
    }
    (packed, scales)
}

fn dense_bf16_gemv(w_bf16: &[u8], x: &[f32], out: &mut [f32], N: usize, K: usize) {
    unsafe {
        qwen4_bf16_gemv_time(w_bf16.as_ptr(), x.as_ptr(), out.as_mut_ptr(), N as i32, K as i32, 1, 1, 0, 0);
    }
}

fn dense_fp8_gemv(w_fp8: &[u8], scales: &[f32], x: &[f32], out: &mut [f32], N: usize, K: usize) {
    unsafe {
        qwen4_fp8_gemv_time(w_fp8.as_ptr(), x.as_ptr(), scales.as_ptr(), out.as_mut_ptr(), N as i32, K as i32, 1, 1, 0, 0);
    }
}

fn dense_gemv(w: &DenseWeights, dense: &str, x: &[f32], out: &mut [f32]) {
    if dense == "f32" {
        // debug fallback
        let _ = w;
        panic!("f32 mode not implemented for dense_gemv");
    } else if dense == "fp8" {
        dense_fp8_gemv(&w.fp8_packed, &w.fp8_scales, x, out, w.N, w.K);
    } else {
        dense_bf16_gemv(&w.bf16_packed, x, out, w.N, w.K);
    }
}

struct DenseWeights {
    name: String,
    N: usize,
    K: usize,
    bf16_packed: Vec<u8>,
    fp8_packed: Vec<u8>,
    fp8_scales: Vec<f32>,
    f32: Option<Vec<f32>>,
}

impl DenseWeights {
    fn from_bf16_bytes(name: &str, bytes: &[u8], N: usize, K: usize) -> DenseWeights {
        let mut f32_vec = Vec::with_capacity(N * K);
        for c in bytes.chunks(2) {
            let lo = c[0] as u32;
            let hi = c[1] as u32;
            f32_vec.push(f32::from_bits(((hi << 8) | lo) << 16));
        }
        let bf16_packed = f32_to_bf16_packed(&f32_vec);
        let (fp8_packed, fp8_scales) = f32_to_fp8_per_row(&f32_vec, N, K);
        DenseWeights { name: name.to_string(), N, K, bf16_packed, fp8_packed, fp8_scales, f32: Some(f32_vec) }
    }
    fn f32(&self) -> &[f32] {
        self.f32.as_deref().unwrap_or_else(|| panic!("F32 not retained for {}", self.name))
    }
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_w_down: DenseWeights,
    attn_w_inject: DenseWeights,
    attn_w_up: DenseWeights,
    mlp_norm: Vec<f32>,
    mlp_w_down: DenseWeights,
    mlp_w_inject: DenseWeights,
    mlp_w_up: DenseWeights,
    gate_w: DenseWeights,
    se_gate: DenseWeights,
    se_up: DenseWeights,
    se_down: DenseWeights,
    se_gatew: Vec<f32>,
}

impl LayerWeights {
    fn load(index: &Json, i: usize, model_dir: &Path) -> LayerWeights {
        let l = format!("model.language_model.layers.{}.", i);
        LayerWeights {
            attn_norm: load_checkpoint_tensor_f32(index, &format!("{}attn_hyper_connection.hc_norm.weight", l), model_dir),
            attn_w_down: DenseWeights::from_bf16_bytes("attn_w_down", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}attn_hyper_connection.input_mix_weight_down.weight", l), model_dir), 256, 8192),
            attn_w_inject: DenseWeights::from_bf16_bytes("attn_w_inject", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}attn_hyper_connection.block_inject_weight.weight", l), model_dir), 4, 8192),
            attn_w_up: DenseWeights::from_bf16_bytes("attn_w_up", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}attn_hyper_connection.input_mix_weight_up.weight", l), model_dir), 8192, 256),
            mlp_norm: load_checkpoint_tensor_f32(index, &format!("{}mlp_hyper_connection.hc_norm.weight", l), model_dir),
            mlp_w_down: DenseWeights::from_bf16_bytes("mlp_w_down", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp_hyper_connection.input_mix_weight_down.weight", l), model_dir), 256, 8192),
            mlp_w_inject: DenseWeights::from_bf16_bytes("mlp_w_inject", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp_hyper_connection.block_inject_weight.weight", l), model_dir), 4, 8192),
            mlp_w_up: DenseWeights::from_bf16_bytes("mlp_w_up", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp_hyper_connection.input_mix_weight_up.weight", l), model_dir), 8192, 256),
            gate_w: DenseWeights::from_bf16_bytes("gate_w", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp.gate.weight", l), model_dir), 256, 2048),
            se_gate: DenseWeights::from_bf16_bytes("se_gate", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp.shared_expert.gate_proj.weight", l), model_dir), 512, 2048),
            se_up: DenseWeights::from_bf16_bytes("se_up", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp.shared_expert.up_proj.weight", l), model_dir), 512, 2048),
            se_down: DenseWeights::from_bf16_bytes("se_down", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}mlp.shared_expert.down_proj.weight", l), model_dir), 2048, 512),
            se_gatew: load_checkpoint_tensor_f32(index, &format!("{}mlp.shared_expert_gate.weight", l), model_dir),
        }
    }
}

struct GdnWeights {
    qkv_w: Vec<f32>,
    z_w: Vec<f32>,
    a_w: Vec<f32>,
    b_w: Vec<f32>,
    A_log: Vec<f32>,
    dt_bias: Vec<f32>,
    conv1d_w: Vec<f32>,
    norm_w: Vec<f32>,
    out_proj_w: Vec<f32>,
    out_proj_bf16: Vec<u8>,
}

impl GdnWeights {
    fn load(index: &Json, i: usize, model_dir: &Path) -> GdnWeights {
        let l = format!("model.language_model.layers.{}.linear_attn.", i);
        let out_proj_w = load_checkpoint_tensor_f32(index, &format!("{}out_proj.weight", l), model_dir);
        GdnWeights {
            qkv_w: load_checkpoint_tensor_f32(index, &format!("{}in_proj_qkv.weight", l), model_dir),
            z_w: load_checkpoint_tensor_f32(index, &format!("{}in_proj_z.weight", l), model_dir),
            a_w: load_checkpoint_tensor_f32(index, &format!("{}in_proj_a.weight", l), model_dir),
            b_w: load_checkpoint_tensor_f32(index, &format!("{}in_proj_b.weight", l), model_dir),
            A_log: load_checkpoint_tensor_f32(index, &format!("{}A_log", l), model_dir),
            dt_bias: load_checkpoint_tensor_f32(index, &format!("{}dt_bias", l), model_dir),
            conv1d_w: load_checkpoint_tensor_f32(index, &format!("{}conv1d.weight", l), model_dir),
            norm_w: load_checkpoint_tensor_f32(index, &format!("{}norm.weight", l), model_dir),
            out_proj_w: out_proj_w.clone(),
            out_proj_bf16: f32_to_bf16_packed(&out_proj_w),
        }
    }
}

struct QsaWeightsLayer {
    q_proj: DenseWeights,
    k_proj: DenseWeights,
    v_proj: DenseWeights,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_proj: DenseWeights,
}

impl QsaWeightsLayer {
    fn load(index: &Json, i: usize, model_dir: &Path) -> QsaWeightsLayer {
        let l = format!("model.language_model.layers.{}.self_attn.", i);
        QsaWeightsLayer {
            q_proj: DenseWeights::from_bf16_bytes("q_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}q_proj.weight", l), model_dir), 8192, 2048),
            k_proj: DenseWeights::from_bf16_bytes("k_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}k_proj.weight", l), model_dir), 512, 2048),
            v_proj: DenseWeights::from_bf16_bytes("v_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}v_proj.weight", l), model_dir), 512, 2048),
            q_norm: load_checkpoint_tensor_f32(index, &format!("{}q_norm.weight", l), model_dir),
            k_norm: load_checkpoint_tensor_f32(index, &format!("{}k_norm.weight", l), model_dir),
            o_proj: DenseWeights::from_bf16_bytes("o_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}o_proj.weight", l), model_dir), 2048, 4096),
        }
    }
}

struct PleWeights {
    key_proj: DenseWeights,
    value_proj: DenseWeights,
    norm_key_w: Vec<f32>,
    norm_query_w: Vec<f32>,
    norm_conv_w: Vec<f32>,
    conv_w: Vec<f32>,
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
    weight_scale: f32,
    shard_size: usize,
}

impl PleWeights {
    fn load(index: &Json, i: usize, model_dir: &Path) -> PleWeights {
        let l = format!("model.language_model.layers.{}.ple.", i);
        let key_proj = DenseWeights::from_bf16_bytes("key_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}key_proj.weight", l), model_dir), 8192, 2048);
        let value_proj = DenseWeights::from_bf16_bytes("value_proj", &load_checkpoint_tensor_bf16_bytes(index, &format!("{}value_proj.weight", l), model_dir), 2048, 2048);
        let norm_key_w = load_checkpoint_tensor_f32(index, &format!("{}norm_key.weight", l), model_dir);
        let norm_query_w = load_checkpoint_tensor_f32(index, &format!("{}norm_query.weight", l), model_dir);
        let norm_conv_w = load_checkpoint_tensor_f32(index, &format!("{}norm_conv.weight", l), model_dir);
        let conv_w = load_checkpoint_tensor_f32(index, &format!("{}conv1d.weight", l), model_dir);
        let mult_flat = load_checkpoint_tensor_i64(index, &format!("{}ple_embedding.layer_multipliers", l), model_dir);
        let sizes_flat = load_checkpoint_tensor_i64(index, &format!("{}ple_embedding.ngram_heads_vocab_sizes", l), model_dir);
        let offsets_flat = load_checkpoint_tensor_i64(index, &format!("{}ple_embedding.ngram_heads_offsets", l), model_dir);
        let weight_scale = load_checkpoint_tensor_f32(index, &format!("{}ple_embedding.ngram_embedding.weight_scale", l), model_dir)[0];
        let mut multipliers = [0i64; 3];
        for (i, &x) in mult_flat.iter().take(3).enumerate() { multipliers[i] = x; }
        let mut sizes = [0i64; 16];
        for (i, &x) in sizes_flat.iter().take(16).enumerate() { sizes[i] = x; }
        let mut offsets = [0i64; 16];
        for (i, &x) in offsets_flat.iter().take(16).enumerate() { offsets[i] = x; }
        let raw_sum: i64 = sizes.iter().sum();
        let org_vocab_size = ((raw_sum + 511) / 512) * 512;
        let shard_size = ((org_vocab_size + 127) / 128) as usize;
        PleWeights { key_proj, value_proj, norm_key_w, norm_query_w, norm_conv_w, conv_w, multipliers, sizes, offsets, weight_scale, shard_size }
    }
}

struct FinalMixerWeights {
    norm: Vec<f32>,
    w_down: DenseWeights,
    w_up: DenseWeights,
}

impl FinalMixerWeights {
    fn load(index: &Json, model_dir: &Path) -> FinalMixerWeights {
        FinalMixerWeights {
            norm: load_checkpoint_tensor_f32(index, "model.language_model.hyper_connection_mixer.hc_norm.weight", model_dir),
            w_down: DenseWeights::from_bf16_bytes("final_w_down", &load_checkpoint_tensor_bf16_bytes(index, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", model_dir), 256, 8192),
            w_up: DenseWeights::from_bf16_bytes("final_w_up", &load_checkpoint_tensor_bf16_bytes(index, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", model_dir), 8192, 256),
        }
    }
}

fn load_embed_row(index: &Json, model_dir: &Path, token_id: i64) -> Vec<f32> {
    let shard = match index.get("weight_map").and_then(|m| m.get("model.language_model.embed_tokens.weight")).and_then(|s| s.str()) {
        Some(s) => s.to_string(),
        None => panic!("missing embed_tokens"),
    };
    let file_path = model_dir.join(&shard);
    let (header_len, header_str) = read_header(&file_path);
    let hj = parse_json(&header_str);
    let spec = hj.get("model.language_model.embed_tokens.weight").unwrap();
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let dtype = spec.get("dtype").and_then(|d| d.str()).unwrap().to_string();
    assert_eq!(dtype, "BF16");
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&file_path).unwrap();
    let row_bytes = 2048 * 2;
    f.seek(SeekFrom::Start(8 + header_len + start + token_id as u64 * row_bytes)).unwrap();
    let mut buf = vec![0u8; row_bytes as usize];
    f.read_exact(&mut buf).unwrap();
    let mut out = Vec::with_capacity(2048);
    for c in buf.chunks(2) {
        let lo = c[0] as u32;
        let hi = c[1] as u32;
        out.push(f32::from_bits(((hi << 8) | lo) << 16));
    }
    out
}

// ─── HC helpers ────────────────────────────────────────────────────────────────

fn grouped_gemma_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for s in 0..4 {
        let stream = &x[s * 2048..(s + 1) * 2048];
        let var: f32 = stream.iter().map(|v| v * v).sum::<f32>() / 2048.0;
        let inv_rms = (var + eps).sqrt().recip();
        for j in 0..2048 {
            out[s * 2048 + j] = stream[j] * inv_rms * (1.0 + w[s * 2048 + j]);
        }
    }
    out
}

fn hc_gate_mix(xn: &[f32], gate: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; 2048];
    for s in 0..4 {
        for j in 0..2048 {
            out[j] += sigmoid_rust(gate[s * 2048 + j]) * xn[s * 2048 + j];
        }
    }
    for v in out.iter_mut() { *v /= 4.0; }
    out
}

fn hc_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| silu_rust(v / 4.0)).collect()
}

fn hc_combine(residual: &[f32], block_output: &[f32], injection: Option<&[f32]>) -> Vec<f32> {
    let mut out = residual.to_vec();
    match injection {
        Some(inj) => {
            let inj_g = injection_sigmoid(inj);
            // inj_g[s] = 2.0 * sigmoid(inj[s]/4)
            for s in 0..4 {
                for j in 0..2048 {
                    out[s * 2048 + j] += block_output[j] * inj_g[s];
                }
            }
        }
        None => {
            for s in 0..4 {
                for j in 0..2048 {
                    out[s * 2048 + j] += block_output[j];
                }
            }
        }
    }
    out
}

fn injection_sigmoid(inj: &[f32]) -> Vec<f32> {
    inj.iter().map(|&v| 2.0 * sigmoid_rust(v / 4.0)).collect()
}

fn attn_hc_mix(h0: &[f32], w: &LayerWeights, dense: &str, xn: &mut Vec<f32>, block_in: &mut Vec<f32>, injection: &mut Vec<f32>) {
    // grouped norm
    let xn_out = grouped_gemma_rmsnorm(h0, &w.attn_norm, 1e-6);
    xn.copy_from_slice(&xn_out);
    // down + inject
    let mut lowrank = vec![0f32; 256];
    dense_gemv(&w.attn_w_down, dense, &xn_out, &mut lowrank);
    let lowrank = hc_silu(&lowrank);
    // injection
    let mut injection_new = vec![0f32; 4];
    dense_gemv(&w.attn_w_inject, dense, &xn_out, &mut injection_new);
    injection.copy_from_slice(&injection_new);
    // up + gate_mix
    let mut gate = vec![0f32; 8192];
    dense_gemv(&w.attn_w_up, dense, &lowrank, &mut gate);
    let bi = hc_gate_mix(&xn_out, &gate);
    block_in.copy_from_slice(&bi);
}

fn mlp_hc_combine_and_mix(h_prev: &[f32], block_output: &[f32], injection: &[f32], w: &LayerWeights, dense: &str, combined: &mut Vec<f32>, xn: &mut Vec<f32>, block_in: &mut Vec<f32>, injection_new: &mut Vec<f32>) {
    let combined_out = hc_combine(h_prev, block_output, Some(injection));
    combined.copy_from_slice(&combined_out);
    let xn_out = grouped_gemma_rmsnorm(&combined_out, &w.mlp_norm, 1e-6);
    xn.copy_from_slice(&xn_out);
    let mut lowrank = vec![0f32; 256];
    dense_gemv(&w.mlp_w_down, dense, &xn_out, &mut lowrank);
    let lowrank = hc_silu(&lowrank);
    let mut injection_new_out = vec![0f32; 4];
    dense_gemv(&w.mlp_w_inject, dense, &xn_out, &mut injection_new_out);
    injection_new.copy_from_slice(&injection_new_out);
    let mut gate = vec![0f32; 8192];
    dense_gemv(&w.mlp_w_up, dense, &lowrank, &mut gate);
    let bi = hc_gate_mix(&xn_out, &gate);
    block_in.copy_from_slice(&bi);
}

fn final_mixer_combine_and_mix(h_prev: &[f32], block_output: &[f32], injection: &[f32], w: &FinalMixerWeights, dense: &str, combined: &mut Vec<f32>, sample_hidden: &mut Vec<f32>) {
    let combined_out = hc_combine(h_prev, block_output, Some(injection));
    combined.copy_from_slice(&combined_out);
    let xn = grouped_gemma_rmsnorm(&combined_out, &w.norm, 1e-6);
    let mut lowrank = vec![0f32; 256];
    dense_gemv(&w.w_down, dense, &xn, &mut lowrank);
    let lowrank = hc_silu(&lowrank);
    let mut gate = vec![0f32; 8192];
    dense_gemv(&w.w_up, dense, &lowrank, &mut gate);
    let bi = hc_gate_mix(&xn, &gate);
    sample_hidden.copy_from_slice(&bi);
}

// ─── MoE (reuses existing M2-B2 flow) ─────────────────────────────────────────

fn moe_forward_stack4(
    index: &Json, model_dir: &Path, layer_idx: usize, o_block_input: &[f32], w: &LayerWeights,
    top8_ids_new: &mut Vec<i32>, top8_weights_new: &mut Vec<f32>,
    out_buf: &mut Vec<f32>, experts_out_buf: &mut Vec<f32>, shared_out_buf: &mut Vec<f32>,
    dense: &str,
) -> f64 {
    // router
    let mut logits = vec![0f32; 256];
    dense_gemv(&w.gate_w, dense, o_block_input, &mut logits);
    let max_l = logits.iter().cloned().fold(-f32::INFINITY, f32::max);
    for l in logits.iter_mut() { *l = (*l - max_l).exp(); }
    let sum: f32 = logits.iter().sum();
    for p in logits.iter_mut() { *p /= sum; }
    let probs = logits.clone();
    let mut by_prob: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    by_prob.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top8: Vec<(usize, f32)> = by_prob[..8].to_vec();
    let ids: Vec<i32> = top8.iter().map(|(i, _)| *i as i32).collect();
    let mut weights: Vec<f32> = top8.iter().map(|(_, p)| *p).collect();
    let sum: f32 = weights.iter().sum();
    for w_ in weights.iter_mut() { *w_ /= sum; }
    top8_ids_new.clear();
    top8_ids_new.extend(ids.iter().cloned());
    top8_weights_new.clear();
    top8_weights_new.extend(weights.iter().cloned());

    // load experts
    let mut packed_gate = Vec::new();
    let mut scales_gate = Vec::new();
    let mut ts_gate: Vec<f32> = Vec::new();
    let mut packed_up = Vec::new();
    let mut scales_up = Vec::new();
    let mut ts_up: Vec<f32> = Vec::new();
    let mut packed_down = Vec::new();
    let mut scales_down = Vec::new();
    let mut ts_down: Vec<f32> = Vec::new();
    for i in 0..8 {
        let id = ids[i];
        let pk_g = format!("model.language_model.layers.{}.mlp.experts.{}.gate_proj.weight", layer_idx, id);
        let sc_g = format!("model.language_model.layers.{}.mlp.experts.{}.gate_proj.weight_scale", layer_idx, id);
        let ts_g = format!("model.language_model.layers.{}.mlp.experts.{}.gate_proj.weight_scale_2", layer_idx, id);
        let pk_u = format!("model.language_model.layers.{}.mlp.experts.{}.up_proj.weight", layer_idx, id);
        let sc_u = format!("model.language_model.layers.{}.mlp.experts.{}.up_proj.weight_scale", layer_idx, id);
        let ts_u = format!("model.language_model.layers.{}.mlp.experts.{}.up_proj.weight_scale_2", layer_idx, id);
        let pk_d = format!("model.language_model.layers.{}.mlp.experts.{}.down_proj.weight", layer_idx, id);
        let sc_d = format!("model.language_model.layers.{}.mlp.experts.{}.down_proj.weight_scale", layer_idx, id);
        let ts_d = format!("model.language_model.layers.{}.mlp.experts.{}.down_proj.weight_scale_2", layer_idx, id);
        let (_dt, buf_g) = load_tensor_bytes(index, &pk_g, model_dir);
        let (_dt, buf_sc_g) = load_tensor_bytes(index, &sc_g, model_dir);
        let (_dt, buf_ts_g) = load_tensor_bytes(index, &ts_g, model_dir);
        let (_dt, buf_u) = load_tensor_bytes(index, &pk_u, model_dir);
        let (_dt, buf_sc_u) = load_tensor_bytes(index, &sc_u, model_dir);
        let (_dt, buf_ts_u) = load_tensor_bytes(index, &ts_u, model_dir);
        let (_dt, buf_d) = load_tensor_bytes(index, &pk_d, model_dir);
        let (_dt, buf_sc_d) = load_tensor_bytes(index, &sc_d, model_dir);
        let (_dt, buf_ts_d) = load_tensor_bytes(index, &ts_d, model_dir);
        packed_gate.extend_from_slice(&buf_g);
        scales_gate.extend_from_slice(&buf_sc_g);
        ts_gate.push(f32::from_le_bytes(buf_ts_g[..4].try_into().unwrap()));
        packed_up.extend_from_slice(&buf_u);
        scales_up.extend_from_slice(&buf_sc_u);
        ts_up.push(f32::from_le_bytes(buf_ts_u[..4].try_into().unwrap()));
        packed_down.extend_from_slice(&buf_d);
        scales_down.extend_from_slice(&buf_sc_d);
        ts_down.push(f32::from_le_bytes(buf_ts_d[..4].try_into().unwrap()));
    }

    // shared expert gate fusion is handled inside qwen4_moe_forward_time
    let se_gatew_f32: Vec<f32> = w.se_gatew.clone();

    let mut out = vec![0f32; 2048];
    let mut experts_out = vec![0f32; 2048];
    let mut shared_out = vec![0f32; 2048];

    // use the proven qwen4_moe_forward_time kernel
    let _ms = unsafe {
        qwen4_moe_forward_time(
            o_block_input.as_ptr(), w.gate_w.f32().as_ptr(),
            se_gatew_f32.as_ptr(), w.se_gate.f32().as_ptr(), w.se_up.f32().as_ptr(), w.se_down.f32().as_ptr(),
            packed_gate.as_ptr(), scales_gate.as_ptr(), ts_gate.as_ptr(),
            packed_up.as_ptr(), scales_up.as_ptr(), ts_up.as_ptr(),
            packed_down.as_ptr(), scales_down.as_ptr(), ts_down.as_ptr(),
            weights.as_ptr(),
            out.as_mut_ptr(), experts_out.as_mut_ptr(), shared_out.as_mut_ptr(),
            2048, 512, 100, 100,
        )
    } as f64;

    out_buf.copy_from_slice(&out);
    experts_out_buf.copy_from_slice(&experts_out);
    shared_out_buf.copy_from_slice(&shared_out);
    _ms
}

// ─── GDN/PLE/QSA helpers (mostly reused from M2-B2/B3) ─────────────────────────

fn gdn_forward_stack4(attn_block_in: &[f32], w: &GdnWeights, conv_state: &[f32], temporal_state: &[f32], out: &mut [f32], new_conv_state: &mut [f32], new_temporal_state: &mut [f32]) -> f32 {
    unsafe {
        qwen4_gdn_forward_time(
            attn_block_in.as_ptr(),
            w.qkv_w.as_ptr(), w.z_w.as_ptr(), w.a_w.as_ptr(), w.b_w.as_ptr(),
            w.A_log.as_ptr(), w.dt_bias.as_ptr(),
            w.conv1d_w.as_ptr(), w.norm_w.as_ptr(), w.out_proj_w.as_ptr(),
            out.as_mut_ptr(),
            conv_state.as_ptr(), new_conv_state.as_mut_ptr(),
            temporal_state.as_ptr(), new_temporal_state.as_mut_ptr(),
            100, 100,
        ) as f32
    }
}

fn read_ple_row_stack4(shard_idx: usize, row_in_shard: usize, model_dir: &Path) -> Vec<u8> {
    let index = read_index(model_dir);
    let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{}.weight", shard_idx);
    let fname = index.get("weight_map").and_then(|m| m.get(&key)).and_then(|s| s.str()).unwrap().to_string();
    let shard = model_dir.join(&fname);
    let (header_len, header_str) = read_header(&shard);
    let hj = parse_json(&header_str);
    let spec = hj.get(&key).unwrap();
    let offs = spec.get("data_offsets").and_then(|o| o.arr()).unwrap();
    let start = offs[0].num().unwrap() as u64;
    let row_off = start + row_in_shard as u64 * 128;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(&shard).unwrap();
    f.seek(SeekFrom::Start(8 + header_len + row_off)).unwrap();
    let mut buf = vec![0u8; 128];
    f.read_exact(&mut buf).unwrap();
    buf
}

fn ple_forward_stack4(
    h_mat: &[f32], token_id: i64, prev_tokens: &[i64],
    weights: &PleWeights, model_dir: &Path, conv_state: &mut Vec<f32>, dense: &str,
    out_ple_embed: &mut Vec<f32>, out_ple_out: &mut Vec<f32>, out_conv_state: &mut Vec<f32>,
    out_gated: &mut Vec<f32>, out_normed: &mut Vec<f32>, out_conv_output: &mut Vec<f32>,
) -> Vec<i64> {
    // ngram ids
    let prev_arr = [prev_tokens[0], prev_tokens[1]];
    let ids = compute_ple_ids_rust(token_id, prev_arr, weights.multipliers, weights.sizes, weights.offsets, 248044);
    // gather rows ON-DEMAND (128 bytes each)
    let mut ple_embed = vec![0f32; 2048];
    for h in 0..16 {
        let gid = ids[h];
        let shard_idx = (gid / weights.shard_size as i64) as usize;
        let row_in_shard = (gid % weights.shard_size as i64) as usize;
        let raw = read_ple_row_stack4(shard_idx, row_in_shard, model_dir);
        let row_f32: Vec<f32> = raw.iter().map(|&b| fp8_e4m3_to_f32(b)).collect();
        for j in 0..128 {
            ple_embed[h * 128 + j] = row_f32[j] * weights.weight_scale;
        }
    }
    out_ple_embed.copy_from_slice(&ple_embed);

    // kv_proj
    let mut key = vec![0f32; 8192];
    dense_gemv(&weights.key_proj, dense, &ple_embed, &mut key);
    let mut value = vec![0f32; 2048];
    dense_gemv(&weights.value_proj, dense, &ple_embed, &mut value);

    // ple_gate
    let mut gated = vec![0f32; 8192];
    let mut normed = vec![0f32; 8192];
    let eps = 1e-6;
    for s in 0..4 {
        let k_s = &key[s * 2048..(s + 1) * 2048];
        let q_s = &h_mat[s * 2048..(s + 1) * 2048];
        let nk_s = &weights.norm_key_w[s * 2048..(s + 1) * 2048];
        let nq_s = &weights.norm_query_w[s * 2048..(s + 1) * 2048];
        let ncw_s = &weights.norm_conv_w[s * 2048..(s + 1) * 2048];
        // k_n
        let k_var: f32 = k_s.iter().map(|v| v * v).sum::<f32>() / 2048.0;
        let k_inv = (k_var + eps).sqrt().recip();
        let mut k_n = vec![0f32; 2048];
        let mut dot = 0f32;
        for j in 0..2048 {
            let v = k_s[j] * k_inv * (1.0 + nk_s[j]);
            k_n[j] = v;
        }
        let q_var: f32 = q_s.iter().map(|v| v * v).sum::<f32>() / 2048.0;
        let q_inv = (q_var + eps).sqrt().recip();
        for j in 0..2048 {
            let q_n = q_s[j] * q_inv * (1.0 + nq_s[j]);
            dot += k_n[j] * q_n;
        }
        let d = dot / 2048.0f32.sqrt();
        let sign: f32 = if d >= 0.0 { 1.0 } else { -1.0 };
        let magnitude = d.abs().max(1e-6_f32).sqrt();
        let g = sigmoid_rust(sign * magnitude);
        let mut gated_s = vec![0f32; 2048];
        for j in 0..2048 { gated_s[j] = g * value[j]; }
        gated[s * 2048..(s + 1) * 2048].copy_from_slice(&gated_s);
        // norm_conv
        let var: f32 = gated_s.iter().map(|v| v * v).sum::<f32>() / 2048.0;
        let inv_rms = (var + eps).sqrt().recip();
        for j in 0..2048 {
            normed[s * 2048 + j] = gated_s[j] * inv_rms * (1.0 + ncw_s[j]);
        }
    }

    // dilated conv1d (decode, dilation=3, kernel=4, state_len=9)
    let mut conv_output = vec![0f32; 8192];
    let mut new_state = vec![0f32; 8192 * 9];
    for j in 0..8192 {
        let mut acc = 0f32;
        for k in 0..4 {
            let h = 3 * k;
            let tap = if h <= 8 { conv_state[j * 9 + h] } else { normed[j] };
            acc += weights.conv_w[j * 4 + k] * tap;
        }
        let out = silu_rust(acc);
        conv_output[j] = out;
        // new state
        for i in 0..8 {
            new_state[j * 9 + i] = conv_state[j * 9 + i + 1];
        }
        new_state[j * 9 + 8] = normed[j];
    }

    // ple_out = hidden + gated + conv_output
    let mut ple_out = vec![0f32; 8192];
    for j in 0..8192 {
        ple_out[j] = h_mat[j] + gated[j] + conv_output[j];
    }

    conv_state.copy_from_slice(&new_state);
    out_conv_state.copy_from_slice(&new_state);
    out_ple_out.copy_from_slice(&ple_out);
    out_gated.copy_from_slice(&gated);
    out_normed.copy_from_slice(&normed);
    out_conv_output.copy_from_slice(&conv_output);

    ids
}

// ─── QSA (reuse from M2-B3) ────────────────────────────────────────────────────

struct QsaState {
    kv_cache_k: Vec<Vec<f32>>,
    kv_cache_v: Vec<Vec<f32>>,
    cos_sin: Vec<f32>,
}

impl QsaState {
    fn new() -> QsaState {
        let mut cos_sin = vec![0f32; 100 * 64];
        let theta = 10000000.0f32;
        let half = 32;
        for pos in 0..100 {
            for i in 0..half {
                let freq = 1.0f32 / (theta.powf((i as f32) / (half as f32)));
                let angle = (pos as f32) * freq;
                cos_sin[pos * 64 + i] = angle.cos();
                cos_sin[pos * 64 + half + i] = angle.sin();
            }
        }
        QsaState { kv_cache_k: Vec::new(), kv_cache_v: Vec::new(), cos_sin }
    }

    fn step(&mut self, x: &[f32], weights: &QsaWeightsLayer, position: usize, eps: f32, dense: &str) -> Vec<f32> {
        // allocations
        let mut q_flat = vec![0f32; 8192];
        dense_gemv(&weights.q_proj, dense, x, &mut q_flat);
        let mut k_raw = vec![0f32; 512];
        dense_gemv(&weights.k_proj, dense, x, &mut k_raw);
        let mut v_raw = vec![0f32; 512];
        dense_gemv(&weights.v_proj, dense, x, &mut v_raw);

        // split per-head interleaved
        let mut q_heads = vec![0f32; 16 * 256];
        let mut gate_heads = vec![0f32; 16 * 256];
        for h in 0..16 {
            q_heads[h * 256..(h + 1) * 256].copy_from_slice(&q_flat[h * 512..h * 512 + 256]);
            gate_heads[h * 256..(h + 1) * 256].copy_from_slice(&q_flat[h * 512 + 256..h * 512 + 512]);
        }

        // q_norm + RoPE
        let mut q_after = vec![0f32; 16 * 256];
        for h in 0..16 {
            let q_h = &q_heads[h * 256..(h + 1) * 256];
            let var: f32 = q_h.iter().map(|v| v * v).sum::<f32>() / 256.0;
            let inv_rms = (var + eps).sqrt().recip();
            let mut n = vec![0f32; 256];
            for j in 0..256 { n[j] = q_h[j] * inv_rms * (1.0 + weights.q_norm[j]); }
            // rope
            let half = 32;
            let cos = &self.cos_sin[position * 64..position * 64 + 32];
            let sin = &self.cos_sin[position * 64 + 32..position * 64 + 64];
            let mut q_head = n.clone();
            for i in 0..half {
                let r1 = n[i];
                let r2 = n[half + i];
                q_head[i] = r1 * cos[i] - r2 * sin[i];
                q_head[half + i] = r2 * cos[i] + r1 * sin[i];
            }
            q_after[h * 256..(h + 1) * 256].copy_from_slice(&q_head);
        }

        // k_norm + RoPE
        let mut k_after = vec![0f32; 2 * 256];
        for h in 0..2 {
            let k_h = &k_raw[h * 256..(h + 1) * 256];
            let var: f32 = k_h.iter().map(|v| v * v).sum::<f32>() / 256.0;
            let inv_rms = (var + eps).sqrt().recip();
            let mut n = vec![0f32; 256];
            for j in 0..256 { n[j] = k_h[j] * inv_rms * (1.0 + weights.k_norm[j]); }
            let half = 32;
            let cos = &self.cos_sin[position * 64..position * 64 + 32];
            let sin = &self.cos_sin[position * 64 + 32..position * 64 + 64];
            let mut k_head = n.clone();
            for i in 0..half {
                let r1 = n[i];
                let r2 = n[half + i];
                k_head[i] = r1 * cos[i] - r2 * sin[i];
                k_head[half + i] = r2 * cos[i] + r1 * sin[i];
            }
            k_after[h * 256..(h + 1) * 256].copy_from_slice(&k_head);
        }

        // store in cache
        self.kv_cache_k.push(k_after.clone());
        self.kv_cache_v.push(v_raw.clone());

        // attention over cache
        let seq_len = self.kv_cache_k.len();
        let mut attn_out_heads = vec![0f32; 16 * 256];
        for h in 0..16 {
            let kv_head = h / 8;
            let q_h = &q_after[h * 256..(h + 1) * 256];
            let mut scores = vec![0f32; seq_len];
            for j in 0..seq_len {
                let k_row = &self.kv_cache_k[j];
                let mut dot = 0f32;
                for c in 0..256 {
                    dot += k_row[kv_head * 256 + c] * q_h[c];
                }
                scores[j] = dot * (256.0f32.powf(-0.5));
            }
            let max_s = scores.iter().cloned().fold(-f32::INFINITY, f32::max);
            for s in scores.iter_mut() { *s = (*s - max_s).exp(); }
            let sum: f32 = scores.iter().sum();
            for s in scores.iter_mut() { *s /= sum; }
            for j in 0..seq_len {
                let v_row = &self.kv_cache_v[j];
                let w = scores[j];
                for c in 0..256 {
                    attn_out_heads[h * 256 + c] += w * v_row[kv_head * 256 + c];
                }
            }
        }

        // gate + o_proj
        let mut out_gated = vec![0f32; 16 * 256];
        for i in 0..16 * 256 {
            out_gated[i] = attn_out_heads[i] * sigmoid_rust(gate_heads[i]);
        }
        let mut attn_out = vec![0f32; 2048];
        dense_gemv(&weights.o_proj, dense, &out_gated, &mut attn_out);
        attn_out
    }
}

// ─── main orchestrator ─────────────────────────────────────────────────────────

fn parity_stack4(model_dir: &Path, golden_path: &Path, dense: &str) {
    println!("== parity-stack4 ==");
    println!("  dense mode: {}", dense);
    let golden = Golden::load(golden_path);
    let index = read_index(model_dir);

    // load weights
    let W0 = LayerWeights::load(&index, 0, model_dir);
    let W1 = LayerWeights::load(&index, 1, model_dir);
    let W2 = LayerWeights::load(&index, 2, model_dir);
    let W3 = LayerWeights::load(&index, 3, model_dir);
    let GDN0 = GdnWeights::load(&index, 0, model_dir);
    let GDN1 = GdnWeights::load(&index, 1, model_dir);
    let GDN2 = GdnWeights::load(&index, 2, model_dir);
    let QSA3 = QsaWeightsLayer::load(&index, 3, model_dir);
    let PLE1 = PleWeights::load(&index, 1, model_dir);
    let FINAL = FinalMixerWeights::load(&index, model_dir);

    let tokens = [9707i64, 11i64, 995i64];
    let mut conv_state0: Vec<f32> = vec![0f32; 8192 * 3];
    let mut temporal_state0: Vec<f32> = vec![0f32; 32 * 128 * 128];
    let mut conv_state1: Vec<f32> = vec![0f32; 8192 * 3];
    let mut temporal_state1: Vec<f32> = vec![0f32; 32 * 128 * 128];
    let mut conv_state2: Vec<f32> = vec![0f32; 8192 * 3];
    let mut temporal_state2: Vec<f32> = vec![0f32; 32 * 128 * 128];
    let mut ple_conv_state: Vec<f32> = vec![0f32; 8192 * 9];
    let mut qsa_state = QsaState::new();

    let embeds: Vec<Vec<f32>> = tokens.iter().map(|&t| load_embed_row(&index, model_dir, t)).collect();

    // timing accumulators
    let mut per_layer_ms = [0f64; 4];  // 0..3
    let mut final_ms_token = 0f64;

    for t_idx in 0..3 {
        let tag = format!("t{}", t_idx);
        println!("\n=========== token {} ({}) ===========", t_idx, tag);
        println!("  (golden x_embed: {})", tokens[t_idx]);

        let embed_t = &embeds[t_idx];
        let h_initial = {
            let mut v = Vec::with_capacity(8192);
            for _ in 0..4 { v.extend_from_slice(embed_t); }
            v
        };

        // === Layer 0 (GDN) ===
        let t_layer0_start = std::time::Instant::now();
        let mut xn = vec![0f32; 8192];
        let mut block_in = vec![0f32; 2048];
        let mut injection = vec![0f32; 4];
        attn_hc_mix(&h_initial, &W0, dense, &mut xn, &mut block_in, &mut injection);
        let golden_attn_block_in0 = golden.f32(&format!("layer0_attn_block_in_{}", tag));
        println!("  L0 attn_hc: block_in cos = {:.6}, err = {:.3e}", cosine_sim(&block_in, &golden_attn_block_in0), max_abs_err(&block_in, &golden_attn_block_in0));

        let mut attn_out0 = vec![0f32; 2048];
        let conv_state0_in = conv_state0.clone();
        let temporal_state0_in = temporal_state0.clone();
        let mut conv_state0_out = vec![0f32; 8192 * 3];
        let mut temporal_state0_out = vec![0f32; 32 * 128 * 128];
        let _gdn0_ms = gdn_forward_stack4(&block_in, &GDN0, &conv_state0_in, &temporal_state0_in, &mut attn_out0, &mut conv_state0_out, &mut temporal_state0_out);
        conv_state0 = conv_state0_out;
        temporal_state0 = temporal_state0_out;
        let golden_gdn0 = golden.f32(&format!("layer0_gdn_out_{}", tag));
        println!("  L0 GDN: out cos = {:.6}, err = {:.3e}", cosine_sim(&attn_out0, &golden_gdn0), max_abs_err(&attn_out0, &golden_gdn0));

        let mut combined0 = vec![0f32; 8192];
        let mut xn_m0 = vec![0f32; 8192];
        let mut block_in_m0 = vec![0f32; 2048];
        let mut injection_m0 = vec![0f32; 4];
        mlp_hc_combine_and_mix(&h_initial, &attn_out0, &injection, &W0, dense, &mut combined0, &mut xn_m0, &mut block_in_m0, &mut injection_m0);
        let golden_h0 = golden.f32(&format!("layer0_h_after_{}", tag));
        println!("  L0 mlp_hc: h_after cos = {:.6}, err = {:.3e}", cosine_sim(&combined0, &golden_h0), max_abs_err(&combined0, &golden_h0));
        let golden_mlp_block_in0 = golden.f32(&format!("layer0_mlp_block_in_{}", tag));
        println!("  L0 mlp_hc: block_in cos = {:.6}, err = {:.3e}", cosine_sim(&block_in_m0, &golden_mlp_block_in0), max_abs_err(&block_in_m0, &golden_mlp_block_in0));

        let mut top8_ids_0 = Vec::new();
        let mut top8_weights_0 = Vec::new();
        let mut out0 = vec![0f32; 2048];
        let mut experts_out0 = vec![0f32; 2048];
        let mut shared_out0 = vec![0f32; 2048];
        let _moe0_ms = moe_forward_stack4(&index, model_dir, 0, &block_in_m0, &W0, &mut top8_ids_0, &mut top8_weights_0, &mut out0, &mut experts_out0, &mut shared_out0, dense);
        let golden_top8_0 = golden.i32(&format!("layer0_top8_ids_{}", tag));
        let mut ids_match0 = 0;
        for (i, &id) in golden_top8_0.iter().enumerate() {
            if id == top8_ids_0[i] { ids_match0 += 1; }
        }
        let golden_moe_out0 = golden.f32(&format!("layer0_mlp_out_{}", tag));
        println!("  L0 MoE: out cos = {:.6}, err = {:.3e}, top8 match: {}/8",
                 cosine_sim(&out0, &golden_moe_out0), max_abs_err(&out0, &golden_moe_out0), ids_match0);
        let gdn0_ms = _gdn0_ms as f64;
        let layer0_ms = gdn0_ms + _moe0_ms;
        per_layer_ms[0] += layer0_ms;
        let h = combined0.clone();
        let prev_block_output = out0.clone();
        let prev_injection = injection_m0.clone();

        // === Layer 1 (GDN + PLE) ===
        let t_layer1_start = std::time::Instant::now();
        let h_mat = hc_combine(&h, &prev_block_output, Some(&prev_injection));
        let prev_tokens: Vec<i64> = if t_idx == 0 {
            vec![248044, 248044]
        } else if t_idx == 1 {
            vec![248044, tokens[0]]
        } else {
            vec![tokens[0], tokens[1]]
        };
        let mut ple_embed = vec![0f32; 2048];
        let mut conv_state_out = vec![0f32; 8192 * 9];
        let mut ple_out_out = vec![0f32; 8192];
        let mut gated_ple = vec![0f32; 8192];
        let mut normed_ple = vec![0f32; 8192];
        let mut conv_output_ple = vec![0f32; 8192];
        let ple_ids = ple_forward_stack4(
            &h_mat, tokens[t_idx], &prev_tokens, &PLE1, model_dir, &mut ple_conv_state, dense,
            &mut ple_embed, &mut ple_out_out, &mut conv_state_out,
            &mut gated_ple, &mut normed_ple, &mut conv_output_ple,
        );
        println!("  L1 PLE: ple_embed first3 = [{:.3}, {:.3}, {:.3}]", ple_embed[0], ple_embed[1], ple_embed[2]);
        println!("  L1 PLE: ngram_ids first3 = [{}, {}, {}]", ple_ids[0], ple_ids[1], ple_ids[2]);

        let golden_ple_embed = golden.header.get(&format!("layer1_ple_embed_{}", tag))
            .map(|_| golden.f32(&format!("layer1_ple_embed_{}", tag)))
            .unwrap_or_else(|| Vec::new());
        if golden_ple_embed.len() == 2048 {
            println!("  L1 PLE: ple_embed cos = {:.6}, err = {:.3e}", cosine_sim(&ple_embed, &golden_ple_embed), max_abs_err(&ple_embed, &golden_ple_embed));
        }
        let golden_gated = golden.header.get(&format!("layer1_ple_gated_{}", tag))
            .map(|_| golden.f32(&format!("layer1_ple_gated_{}", tag)))
            .unwrap_or_else(|| Vec::new());
        if golden_gated.len() == 8192 {
            println!("  L1 PLE: gated cos = {:.6}, err = {:.3e}", cosine_sim(&gated_ple, &golden_gated), max_abs_err(&gated_ple, &golden_gated));
        }
        let golden_conv_input = golden.header.get(&format!("layer1_conv_input_{}", tag))
            .map(|_| golden.f32(&format!("layer1_conv_input_{}", tag)))
            .unwrap_or_else(|| Vec::new());
        if golden_conv_input.len() == 8192 {
            println!("  L1 PLE: conv_input cos = {:.6}, err = {:.3e}", cosine_sim(&normed_ple, &golden_conv_input), max_abs_err(&normed_ple, &golden_conv_input));
        }
        let golden_conv_output = golden.header.get(&format!("layer1_conv_output_{}", tag))
            .map(|_| golden.f32(&format!("layer1_conv_output_{}", tag)))
            .unwrap_or_else(|| Vec::new());
        if golden_conv_output.len() == 8192 {
            println!("  L1 PLE: conv_output cos = {:.6}, err = {:.3e}", cosine_sim(&conv_output_ple, &golden_conv_output), max_abs_err(&conv_output_ple, &golden_conv_output));
        }
        let golden_ple_out = golden.header.get(&format!("layer1_ple_out_{}", tag))
            .map(|_| golden.f32(&format!("layer1_ple_out_{}", tag)))
            .unwrap_or_else(|| Vec::new());
        if golden_ple_out.len() == 8192 {
            println!("  L1 PLE: ple_out cos = {:.6}, err = {:.3e}", cosine_sim(&ple_out_out, &golden_ple_out), max_abs_err(&ple_out_out, &golden_ple_out));
        }
        let h_ple = ple_out_out.clone();

        let mut xn1 = vec![0f32; 8192];
        let mut block_in1 = vec![0f32; 2048];
        let mut injection1 = vec![0f32; 4];
        attn_hc_mix(&h_ple, &W1, dense, &mut xn1, &mut block_in1, &mut injection1);
        let golden_attn_block_in1 = golden.f32(&format!("layer1_attn_block_in_{}", tag));
        println!("  L1 attn_hc: block_in cos = {:.6}, err = {:.3e}", cosine_sim(&block_in1, &golden_attn_block_in1), max_abs_err(&block_in1, &golden_attn_block_in1));

        let mut attn_out1 = vec![0f32; 2048];
        let conv_state1_in = conv_state1.clone();
        let temporal_state1_in = temporal_state1.clone();
        let mut conv_state1_out = vec![0f32; 8192 * 3];
        let mut temporal_state1_out = vec![0f32; 32 * 128 * 128];
        let _gdn1_ms = gdn_forward_stack4(&block_in1, &GDN1, &conv_state1_in, &temporal_state1_in, &mut attn_out1, &mut conv_state1_out, &mut temporal_state1_out);
        conv_state1 = conv_state1_out;
        temporal_state1 = temporal_state1_out;
        let golden_gdn1 = golden.f32(&format!("layer1_gdn_out_{}", tag));
        println!("  L1 GDN: out cos = {:.6}, err = {:.3e}", cosine_sim(&attn_out1, &golden_gdn1), max_abs_err(&attn_out1, &golden_gdn1));

        let mut combined1 = vec![0f32; 8192];
        let mut xn_m1 = vec![0f32; 8192];
        let mut block_in_m1 = vec![0f32; 2048];
        let mut injection_m1 = vec![0f32; 4];
        mlp_hc_combine_and_mix(&h_ple, &attn_out1, &injection1, &W1, dense, &mut combined1, &mut xn_m1, &mut block_in_m1, &mut injection_m1);
        let golden_h1 = golden.f32(&format!("layer1_h_after_{}", tag));
        println!("  L1 mlp_hc: h_after cos = {:.6}, err = {:.3e}", cosine_sim(&combined1, &golden_h1), max_abs_err(&combined1, &golden_h1));

        let mut top8_ids_1 = Vec::new();
        let mut top8_weights_1 = Vec::new();
        let mut out1 = vec![0f32; 2048];
        let mut experts_out1 = vec![0f32; 2048];
        let mut shared_out1 = vec![0f32; 2048];
        let _moe1_ms = moe_forward_stack4(&index, model_dir, 1, &block_in_m1, &W1, &mut top8_ids_1, &mut top8_weights_1, &mut out1, &mut experts_out1, &mut shared_out1, dense);
        let golden_top8_1 = golden.i32(&format!("layer1_top8_ids_{}", tag));
        let mut ids_match1 = 0;
        for (i, &id) in golden_top8_1.iter().enumerate() {
            if id == top8_ids_1[i] { ids_match1 += 1; }
        }
        let golden_moe_out1 = golden.f32(&format!("layer1_mlp_out_{}", tag));
        println!("  L1 MoE: out cos = {:.6}, err = {:.3e}, top8 match: {}/8",
                 cosine_sim(&out1, &golden_moe_out1), max_abs_err(&out1, &golden_moe_out1), ids_match1);
        let layer1_ms = _gdn1_ms as f64 + _moe1_ms;
        per_layer_ms[1] += layer1_ms;
        let h = combined1;
        let prev_block_output = out1.clone();
        let prev_injection = injection_m1.clone();

        // === Layer 2 (GDN) ===
        let t_layer2_start = std::time::Instant::now();
        let h_mat_l2 = hc_combine(&h, &prev_block_output, Some(&prev_injection));
        let xn_l2 = grouped_gemma_rmsnorm(&h_mat_l2, &W2.attn_norm, 1e-6);
        let mut lowrank_l2 = vec![0f32; 256];
        dense_gemv(&W2.attn_w_down, dense, &xn_l2, &mut lowrank_l2);
        let lowrank_l2 = hc_silu(&lowrank_l2);
        let mut injection_l2 = vec![0f32; 4];
        dense_gemv(&W2.attn_w_inject, dense, &xn_l2, &mut injection_l2);
        let mut gate_l2 = vec![0f32; 8192];
        dense_gemv(&W2.attn_w_up, dense, &lowrank_l2, &mut gate_l2);
        let block_in_l2 = hc_gate_mix(&xn_l2, &gate_l2);
        let golden_attn_block_in2 = golden.f32(&format!("layer2_attn_block_in_{}", tag));
        println!("  L2 attn_hc: block_in cos = {:.6}, err = {:.3e}", cosine_sim(&block_in_l2, &golden_attn_block_in2), max_abs_err(&block_in_l2, &golden_attn_block_in2));

        let mut attn_out2 = vec![0f32; 2048];
        let conv_state2_in = conv_state2.clone();
        let temporal_state2_in = temporal_state2.clone();
        let mut conv_state2_out = vec![0f32; 8192 * 3];
        let mut temporal_state2_out = vec![0f32; 32 * 128 * 128];
        let _gdn2_ms = gdn_forward_stack4(&block_in_l2, &GDN2, &conv_state2_in, &temporal_state2_in, &mut attn_out2, &mut conv_state2_out, &mut temporal_state2_out);
        conv_state2 = conv_state2_out;
        temporal_state2 = temporal_state2_out;
        let golden_gdn2 = golden.f32(&format!("layer2_gdn_out_{}", tag));
        println!("  L2 GDN: out cos = {:.6}, err = {:.3e}", cosine_sim(&attn_out2, &golden_gdn2), max_abs_err(&attn_out2, &golden_gdn2));

        let mut combined2 = vec![0f32; 8192];
        let mut xn_m2 = vec![0f32; 8192];
        let mut block_in_m2 = vec![0f32; 2048];
        let mut injection_m2 = vec![0f32; 4];
        mlp_hc_combine_and_mix(&h_mat_l2, &attn_out2, &injection_l2, &W2, dense, &mut combined2, &mut xn_m2, &mut block_in_m2, &mut injection_m2);
        let golden_h2 = golden.f32(&format!("layer2_h_after_{}", tag));
        println!("  L2 mlp_hc: h_after cos = {:.6}, err = {:.3e}", cosine_sim(&combined2, &golden_h2), max_abs_err(&combined2, &golden_h2));

        let mut top8_ids_2 = Vec::new();
        let mut top8_weights_2 = Vec::new();
        let mut out2 = vec![0f32; 2048];
        let mut experts_out2 = vec![0f32; 2048];
        let mut shared_out2 = vec![0f32; 2048];
        let _moe2_ms = moe_forward_stack4(&index, model_dir, 2, &block_in_m2, &W2, &mut top8_ids_2, &mut top8_weights_2, &mut out2, &mut experts_out2, &mut shared_out2, dense);
        let golden_top8_2 = golden.i32(&format!("layer2_top8_ids_{}", tag));
        let mut ids_match2 = 0;
        for (i, &id) in golden_top8_2.iter().enumerate() {
            if id == top8_ids_2[i] { ids_match2 += 1; }
        }
        let golden_moe_out2 = golden.f32(&format!("layer2_mlp_out_{}", tag));
        println!("  L2 MoE: out cos = {:.6}, err = {:.3e}, top8 match: {}/8",
                 cosine_sim(&out2, &golden_moe_out2), max_abs_err(&out2, &golden_moe_out2), ids_match2);
        let layer2_ms = _gdn2_ms as f64 + _moe2_ms;
        per_layer_ms[2] += layer2_ms;
        let h = combined2;
        let prev_block_output = out2.clone();
        let prev_injection = injection_m2.clone();

        // === Layer 3 (QSA) ===
        let t_layer3_start = std::time::Instant::now();
        let h_mat_l3 = hc_combine(&h, &prev_block_output, Some(&prev_injection));
        let xn_l3 = grouped_gemma_rmsnorm(&h_mat_l3, &W3.attn_norm, 1e-6);
        let mut lowrank_l3 = vec![0f32; 256];
        dense_gemv(&W3.attn_w_down, dense, &xn_l3, &mut lowrank_l3);
        let lowrank_l3 = hc_silu(&lowrank_l3);
        let mut injection_l3 = vec![0f32; 4];
        dense_gemv(&W3.attn_w_inject, dense, &xn_l3, &mut injection_l3);
        let mut gate_l3 = vec![0f32; 8192];
        dense_gemv(&W3.attn_w_up, dense, &lowrank_l3, &mut gate_l3);
        let block_in_l3 = hc_gate_mix(&xn_l3, &gate_l3);
        let golden_attn_block_in3 = golden.f32(&format!("layer3_attn_block_in_{}", tag));
        println!("  L3 attn_hc: block_in cos = {:.6}, err = {:.3e}", cosine_sim(&block_in_l3, &golden_attn_block_in3), max_abs_err(&block_in_l3, &golden_attn_block_in3));

        let attn_qsa_start = std::time::Instant::now();
        let attn_out3 = qsa_state.step(&block_in_l3, &QSA3, t_idx, 1e-6, dense);
        let _qsa_elapsed = attn_qsa_start.elapsed().as_secs_f64() * 1000.0;
        let golden_attn3 = golden.f32(&format!("layer3_attn_out_{}", tag));
        println!("  L3 QSA: attn_out cos = {:.6}, err = {:.3e}", cosine_sim(&attn_out3, &golden_attn3), max_abs_err(&attn_out3, &golden_attn3));

        let mut combined3 = vec![0f32; 8192];
        let mut xn_m3 = vec![0f32; 8192];
        let mut block_in_m3 = vec![0f32; 2048];
        let mut injection_m3 = vec![0f32; 4];
        mlp_hc_combine_and_mix(&h_mat_l3, &attn_out3, &injection_l3, &W3, dense, &mut combined3, &mut xn_m3, &mut block_in_m3, &mut injection_m3);
        let golden_h3 = golden.f32(&format!("layer3_h_after_{}", tag));
        println!("  L3 mlp_hc: h_after cos = {:.6}, err = {:.3e}", cosine_sim(&combined3, &golden_h3), max_abs_err(&combined3, &golden_h3));

        let mut top8_ids_3 = Vec::new();
        let mut top8_weights_3 = Vec::new();
        let mut out3 = vec![0f32; 2048];
        let mut experts_out3 = vec![0f32; 2048];
        let mut shared_out3 = vec![0f32; 2048];
        let _moe3_ms = moe_forward_stack4(&index, model_dir, 3, &block_in_m3, &W3, &mut top8_ids_3, &mut top8_weights_3, &mut out3, &mut experts_out3, &mut shared_out3, dense);
        let golden_top8_3 = golden.i32(&format!("layer3_top8_ids_{}", tag));
        let mut ids_match3 = 0;
        for (i, &id) in golden_top8_3.iter().enumerate() {
            if id == top8_ids_3[i] { ids_match3 += 1; }
        }
        let golden_moe_out3 = golden.f32(&format!("layer3_mlp_out_{}", tag));
        println!("  L3 MoE: out cos = {:.6}, err = {:.3e}, top8 match: {}/8",
                 cosine_sim(&out3, &golden_moe_out3), max_abs_err(&out3, &golden_moe_out3), ids_match3);
        let layer3_ms = _moe3_ms;
        per_layer_ms[3] += layer3_ms;

        // === final mixer ===
        let t_final_start = std::time::Instant::now();
        let mut combined_final = vec![0f32; 8192];
        let mut sample_hidden_out = vec![0f32; 2048];
        final_mixer_combine_and_mix(&combined3, &out3, &injection_m3, &FINAL, dense, &mut combined_final, &mut sample_hidden_out);
        let golden_sample = golden.f32(&format!("sample_hidden_states_{}", tag));
        let golden_multi = golden.f32(&format!("multi_hidden_{}", tag));
        println!("  FINAL: sample_hidden_states cos = {:.6}, err = {:.3e}", cosine_sim(&sample_hidden_out, &golden_sample), max_abs_err(&sample_hidden_out, &golden_sample));
        println!("  FINAL: multi_hidden cos = {:.6}, err = {:.3e}", cosine_sim(&combined_final, &golden_multi), max_abs_err(&combined_final, &golden_multi));
        let final_ms_iter = t_final_start.elapsed().as_secs_f64() * 1000.0;
        final_ms_token += final_ms_iter;
        // per_token latency (Rust wall)
        let per_token_ms = layer0_ms + layer1_ms + layer2_ms + layer3_ms + final_ms_iter;
        println!("  per-token latency (kernel event sum): {:.2} ms", per_token_ms);
        // reset states per token (conv_state should not reset — RNG and timing measure each token identically)
        // note: GDN state carries across tokens (decode) — keep as-is for the golden
    }

    // summary
    println!("\n== stack4 summary ==");
    println!("  L0: {:.2} ms/token", per_layer_ms[0] / 3.0);
    println!("  L1: {:.2} ms/token", per_layer_ms[1] / 3.0);
    println!("  L2: {:.2} ms/token", per_layer_ms[2] / 3.0);
    println!("  L3: {:.2} ms/token", per_layer_ms[3] / 3.0);
    println!("  final mixer (Rust wall): {:.3} ms (cumulative)", final_ms_token / 3.0);
    let total_per_layer = per_layer_ms[0] + per_layer_ms[1] + per_layer_ms[2] + per_layer_ms[3];
    println!("  4-layer total: {:.2} ms/token ({:.1} us)", total_per_layer / 3.0, total_per_layer / 3.0 * 1000.0);
    println!("  40-layer projection (BF16-dense, ignoring state): ~{:.1} ms/token → ~{:.1} tok/s",
             total_per_layer / 3.0 * 10.0, 1000.0 / (total_per_layer / 3.0 * 10.0));
}

