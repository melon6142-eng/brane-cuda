// Pure Rust std-only zero-copy safetensors reader & Qwen4-35B-A3B weight layout
// for AMD Strix Halo (gfx1151) UnifiedBuf<T>.

#![allow(dead_code)]

use super::UnifiedBuf;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub file: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64, // absolute byte offset inside `file`
    pub byte_len: usize,
}

/// Minimal zero-dependency safetensors shard header reader.
pub fn scan_safetensors_dir(dir: &Path) -> Result<HashMap<String, TensorMeta>, String> {
    let mut map = HashMap::new();
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    for path in files {
        let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| format!("header len: {e}"))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr = vec![0u8; hdr_len];
        f.read_exact(&mut hdr).map_err(|e| format!("header body: {e}"))?;
        let text = std::str::from_utf8(&hdr).map_err(|e| format!("utf8: {e}"))?;
        parse_st_header(text, &path, 8 + hdr_len as u64, &mut map);
    }
    Ok(map)
}

fn parse_st_header(text: &str, file: &Path, base_off: u64, out: &mut HashMap<String, TensorMeta>) {
    // Fast linear scanner for top-level `"name": { "dtype": ..., "shape": [...], "data_offsets": [a, b] }`
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' {
            if let Some((key, next_i)) = read_json_str(b, i) {
                i = next_i;
                while i < b.len() && (b[i] == b' ' || b[i] == b':' || b[i] == b'\n' || b[i] == b'\r' || b[i] == b'\t') {
                    i += 1;
                }
                if i < b.len() && b[i] == b'{' {
                    if let Some(end_obj) = find_matching_brace(b, i) {
                        if key != "__metadata__" {
                            let obj = &text[i..=end_obj];
                            if let Some(meta) = parse_tensor_obj(obj, file, base_off) {
                                out.insert(key, meta);
                            }
                        }
                        i = end_obj + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
}

fn read_json_str(b: &[u8], start: usize) -> Option<(String, usize)> {
    let mut i = start + 1;
    let mut s = String::new();
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            s.push(b[i + 1] as char);
            i += 2;
        } else if b[i] == b'"' {
            return Some((s, i + 1));
        } else {
            s.push(b[i] as char);
            i += 1;
        }
    }
    None
}

fn find_matching_brace(b: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut i = start;
    while i < b.len() {
        if b[i] == b'"' && (i == 0 || b[i - 1] != b'\\') {
            in_str = !in_str;
        } else if !in_str {
            if b[i] == b'{' { depth += 1; }
            else if b[i] == b'}' {
                depth -= 1;
                if depth == 0 { return Some(i); }
            }
        }
        i += 1;
    }
    None
}

fn parse_tensor_obj(obj: &str, file: &Path, base_off: u64) -> Option<TensorMeta> {
    let dtype = extract_str_field(obj, "\"dtype\"")?;
    let offs = extract_u64_pair(obj, "\"data_offsets\"")?;
    let shape = extract_usize_arr(obj, "\"shape\"").unwrap_or_default();
    Some(TensorMeta {
        file: file.to_path_buf(),
        dtype,
        shape,
        data_offset: base_off + offs.0,
        byte_len: (offs.1 - offs.0) as usize,
    })
}

fn extract_str_field(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)? + key.len();
    let rest = &s.as_bytes()[pos..];
    let q = rest.iter().position(|&c| c == b'"')?;
    let (val, _) = read_json_str(rest, q)?;
    Some(val)
}

fn extract_u64_pair(s: &str, key: &str) -> Option<(u64, u64)> {
    let pos = s.find(key)? + key.len();
    let rest = &s[pos..];
    let lb = rest.find('[')? + 1;
    let rb = rest[lb..].find(']')?;
    let parts: Vec<u64> = rest[lb..lb + rb]
        .split(',')
        .filter_map(|p| p.trim().parse::<u64>().ok())
        .collect();
    if parts.len() == 2 { Some((parts[0], parts[1])) } else { None }
}

fn extract_usize_arr(s: &str, key: &str) -> Option<Vec<usize>> {
    let pos = s.find(key)? + key.len();
    let rest = &s[pos..];
    let lb = rest.find('[')? + 1;
    let rb = rest[lb..].find(']')?;
    let parts: Vec<usize> = rest[lb..lb + rb]
        .split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect();
    Some(parts)
}

/// Zero-copy direct read from safetensors shard straight into UnifiedBuf<u8> (233.4 GB/s GPU memory!).
pub fn load_tensor_unified(meta: &TensorMeta) -> Result<UnifiedBuf<u8>, String> {
    let mut buf = UnifiedBuf::<u8>::alloc(meta.byte_len);
    let mut f = File::open(&meta.file).map_err(|e| format!("open {}: {e}", meta.file.display()))?;
    f.seek(SeekFrom::Start(meta.data_offset)).map_err(|e| format!("seek: {e}"))?;
    f.read_exact(buf.as_mut_slice()).map_err(|e| format!("read_exact: {e}"))?;
    Ok(buf)
}

/// Instant zero-copy loader for our 64-byte aligned `.q4h` pack format.
/// Reads the entire payload straight into one single `UnifiedBuf<u8>` (233.4 GB/s GPU memory!)
/// and returns a map of tensor name -> (dtype, shape, byte_offset_inside_buf, byte_len).
pub struct Q4hPack {
    pub data: UnifiedBuf<u8>,
    pub index: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

impl Q4hPack {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut prefix = [0u8; 64];
        f.read_exact(&mut prefix).map_err(|e| format!("prefix: {e}"))?;
        if &prefix[0..8] != b"Q4H1GFX\0" {
            return Err("invalid .q4h magic".into());
        }
        let hdr_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap()) as usize;
        let hdr_padded = u64::from_le_bytes(prefix[16..24].try_into().unwrap()) as usize;
        let mut hdr = vec![0u8; hdr_padded];
        f.read_exact(&mut hdr).map_err(|e| format!("hdr: {e}"))?;
        let text = std::str::from_utf8(&hdr[..hdr_len]).map_err(|e| format!("utf8: {e}"))?;

        let file_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let payload_len = file_len - 64 - hdr_padded;
        let mut data = UnifiedBuf::<u8>::alloc(payload_len);
        f.read_exact(data.as_mut_slice()).map_err(|e| format!("payload: {e}"))?;

        let mut index = HashMap::new();
        let b = text.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'"' {
                if let Some((key, next_i)) = read_json_str(b, i) {
                    i = next_i;
                    while i < b.len() && (b[i] == b' ' || b[i] == b':') { i += 1; }
                    if i < b.len() && b[i] == b'{' {
                        if let Some(end_obj) = find_matching_brace(b, i) {
                            let obj = &text[i..=end_obj];
                            if let (Some(dtype), Some(off), Some(len)) = (
                                extract_str_field(obj, "\"dtype\""),
                                extract_usize_field(obj, "\"off\""),
                                extract_usize_field(obj, "\"len\""),
                            ) {
                                let shape = extract_usize_arr(obj, "\"shape\"").unwrap_or_default();
                                index.insert(key, (dtype, shape, off, len));
                            }
                            i = end_obj + 1;
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }
        Ok(Self { data, index })
    }

    #[inline]
    pub fn ptr(&self, name: &str) -> Option<*mut std::ffi::c_void> {
        let &(_, _, off, _) = self.index.get(name)?;
        Some(unsafe { (self.data.as_ptr() as *mut u8).add(off) as *mut std::ffi::c_void })
    }

    #[inline]
    pub fn read_f32(&self, name: &str) -> Option<f32> {
        let &(_, _, off, len) = self.index.get(name)?;
        if len < 4 { return None; }
        let s = &self.data.as_slice()[off..off + 4];
        Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

fn extract_usize_field(s: &str, key: &str) -> Option<usize> {
    let pos = s.find(key)? + key.len();
    let rest = &s[pos..];
    let colon = rest.find(':')? + 1;
    let num_str: String = rest[colon..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    num_str.parse::<usize>().ok()
}

/// Discrete-GPU VRAM loader (for AMD R9700 gfx1201 / dedicated GDDR6 GPUs):
/// streams the `.q4h` payload into host RAM and uploads straight to `GpuBuf<u8>` (`hipMalloc`),
/// unlocking full 531+ GB/s on-card GDDR6 bandwidth (vs PCIe host memory).
pub struct Q4hVramPack {
    pub data: super::GpuBuf<u8>,
    pub host_copy: Vec<u8>, // kept for tiny f32 scalar reads (tensor_scale) & embed lookup
    pub index: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

impl Q4hVramPack {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut prefix = [0u8; 64];
        f.read_exact(&mut prefix).map_err(|e| format!("prefix: {e}"))?;
        if &prefix[0..8] != b"Q4H1GFX\0" {
            return Err("invalid .q4h magic".into());
        }
        let hdr_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap()) as usize;
        let hdr_padded = u64::from_le_bytes(prefix[16..24].try_into().unwrap()) as usize;
        let mut hdr = vec![0u8; hdr_padded];
        f.read_exact(&mut hdr).map_err(|e| format!("hdr: {e}"))?;
        let text = std::str::from_utf8(&hdr[..hdr_len]).map_err(|e| format!("utf8: {e}"))?;

        let file_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let payload_len = file_len - 64 - hdr_padded;
        let mut host_copy = vec![0u8; payload_len];
        f.read_exact(&mut host_copy).map_err(|e| format!("payload: {e}"))?;

        let data = super::GpuBuf::<u8>::from_slice(&host_copy);
        let mut index = HashMap::new();
        let b = text.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'"' {
                if let Some((key, next_i)) = read_json_str(b, i) {
                    i = next_i;
                    while i < b.len() && (b[i] == b' ' || b[i] == b':') { i += 1; }
                    if i < b.len() && b[i] == b'{' {
                        if let Some(end_obj) = find_matching_brace(b, i) {
                            let obj = &text[i..=end_obj];
                            if let (Some(dtype), Some(off), Some(len)) = (
                                extract_str_field(obj, "\"dtype\""),
                                extract_usize_field(obj, "\"off\""),
                                extract_usize_field(obj, "\"len\""),
                            ) {
                                let shape = extract_usize_arr(obj, "\"shape\"").unwrap_or_default();
                                index.insert(key, (dtype, shape, off, len));
                            }
                            i = end_obj + 1;
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }
        Ok(Self { data, host_copy, index })
    }
}
