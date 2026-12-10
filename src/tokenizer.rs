// Qwen4 tiktoken tokenizer. Pure Rust `std` only.
// Loads `tiktoken.model` (base64 token bytes + rank) and the special-token ids
// from the Qwen4 tokenizer config. No external crates.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

const MODEL_PATH: &str = "/home/tt/models/Qwen4-35B-A3B-NVFP4/tiktoken.model";
const EXPECTED_PATH: &str = "/home/tt/src/qwen4-rs-prep/tok_expected.tsv";
const BASE: u32 = 248044;
const VOCAB: u32 = 248320;

pub struct Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    specials: Vec<(String, u32)>,
}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut max_id = 0u32;
        for (line_no, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let (b64, rank_s) = line
                .split_once(' ')
                .ok_or_else(|| format!("bad line {}", line_no + 1))?;
            let bytes = b64_decode(b64).map_err(|e| format!("line {}: {e}", line_no + 1))?;
            let rank: u32 = rank_s
                .trim()
                .parse()
                .map_err(|_| format!("bad rank on line {}", line_no + 1))?;
            max_id = max_id.max(rank);
            ranks.insert(bytes, rank);
        }
        let mut id_to_bytes = vec![Vec::new(); (max_id as usize) + 1];
        for (bytes, id) in &ranks {
            id_to_bytes[*id as usize] = bytes.clone();
        }
        let specials = special_tokens();
        Ok(Self {
            ranks,
            id_to_bytes,
            specials,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        for part in split_specials(text, &self.specials) {
            match part {
                Part::Special(id) => ids.push(id),
                Part::Text(piece) => {
                    if piece.is_empty() {
                        continue;
                    }
                    for (start, end) in pretokens(piece)? {
                        let bytes = piece[start..end].as_bytes();
                        ids.extend(bpe(&self.ranks, bytes)?);
                    }
                }
            }
        }
        Ok(ids)
    }

    /// Encode text as plain data without recognizing special/control tokens (allow_special=False).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        if text.is_empty() {
            return Ok(ids);
        }
        for (start, end) in pretokens(text)? {
            let bytes = text[start..end].as_bytes();
            ids.extend(bpe(&self.ranks, bytes)?);
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut pending = Vec::new();
        let mut out = String::new();
        for id in ids {
            if *id >= BASE {
                flush_bytes(&mut pending, &mut out);
                out.push_str(&special_name(*id));
                continue;
            }
            if (*id as usize) < self.id_to_bytes.len() {
                pending.extend_from_slice(&self.id_to_bytes[*id as usize]);
            }
        }
        flush_bytes(&mut pending, &mut out);
        out
    }

    /// UTF-8 safe single-token incremental decode; incomplete multi-byte tails stay buffered.
    pub fn decode_step(&self, id: u32, pending: &mut Vec<u8>) -> String {
        let mut out = String::new();
        if id >= BASE {
            flush_bytes(pending, &mut out);
            out.push_str(&special_name(id));
            return out;
        }
        if (id as usize) < self.id_to_bytes.len() {
            pending.extend_from_slice(&self.id_to_bytes[id as usize]);
            loop {
                if pending.is_empty() {
                    break;
                }
                match std::str::from_utf8(pending) {
                    Ok(valid) => {
                        out.push_str(valid);
                        pending.clear();
                        break;
                    }
                    Err(err) => {
                        let valid = err.valid_up_to();
                        if valid > 0 {
                            out.push_str(std::str::from_utf8(&pending[..valid]).unwrap());
                            pending.drain(..valid);
                        }
                        if let Some(len) = err.error_len() {
                            if pending.len() >= len {
                                pending.drain(..len);
                                out.push('\u{FFFD}');
                                continue;
                            }
                        }
                        break;
                    }
                }
            }
        }
        out
    }

    /// UTF-8 safe incremental decode. Incomplete trailing bytes stay buffered.
    pub fn decode_stream(&self, ids: &[u32]) -> String {
        let mut pending = Vec::new();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&self.decode_step(id, &mut pending));
        }
        flush_bytes(&mut pending, &mut out);
        out
    }
}

enum Part<'a> {
    Text(&'a str),
    Special(u32),
}

fn split_specials<'a>(text: &'a str, specials: &[(String, u32)]) -> Vec<Part<'a>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut text_start = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some((len, id)) = match_special(&text[i..], specials) {
                if i > text_start {
                    out.push(Part::Text(&text[text_start..i]));
                }
                out.push(Part::Special(id));
                i += len;
                text_start = i;
                continue;
            }
        }
        i += 1;
    }
    if text_start < text.len() {
        out.push(Part::Text(&text[text_start..]));
    }
    out
}

fn match_special(rest: &str, specials: &[(String, u32)]) -> Option<(usize, u32)> {
    let mut best: Option<(usize, u32)> = None;
    for (token, id) in specials {
        if rest.starts_with(token.as_str()) && best.map(|(n, _)| token.len() > n).unwrap_or(true)
        {
            best = Some((token.len(), *id));
        }
    }
    best
}

fn pretokens(text: &str) -> Result<Vec<(usize, usize)>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let n = match_at(text, i);
        if n == 0 {
            return Err(format!("pretoken stuck at {i}"));
        }
        out.push((i, i + n));
        i += n;
    }
    let rebuilt: String = out.iter().map(|(a, b)| &text[*a..*b]).collect();
    if rebuilt != text {
        return Err("pretoken coverage gap".into());
    }
    Ok(out)
}

fn match_at(text: &str, i: usize) -> usize {
    let rest = &text[i..];
    if let Some(n) = contraction(rest) {
        return n;
    }
    if let Some(n) = letters(rest) {
        return n;
    }
    if let Some(n) = one_number(rest) {
        return n;
    }
    if let Some(n) = punct(rest) {
        return n;
    }
    if let Some(n) = newline_run(rest) {
        return n;
    }
    if let Some(n) = trailing_space(rest) {
        return n;
    }
    if let Some(n) = space_run(rest) {
        return n;
    }
    rest.chars().next().map(|c| c.len_utf8()).unwrap_or(0)
}

fn contraction(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.first().copied() != Some(b'\'') {
        return None;
    }
    const CANDS: [&[u8]; 7] = [b"'s", b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"];
    for cand in CANDS {
        if bytes.len() >= cand.len()
            && bytes[..cand.len()].eq_ignore_ascii_case(cand)
            && rest.is_char_boundary(cand.len())
        {
            return Some(cand.len());
        }
    }
    None
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
            | '\u{3099}'
            | '\u{309A}'
    )
}

fn is_num(c: char) -> bool {
    c.is_numeric()
}

fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_mark(c) && !is_num(c)
}

fn letters(rest: &str) -> Option<usize> {
    let mut chars = rest.chars();
    let first = chars.next()?;
    if is_letter(first) || is_mark(first) {
        let mut n = first.len_utf8();
        for c in chars {
            if is_letter(c) || is_mark(c) {
                n += c.len_utf8();
            } else {
                break;
            }
        }
        return Some(n);
    }
    if first == '\r' || first == '\n' || is_num(first) {
        return None;
    }
    let mut n = 0;
    for c in chars {
        if is_letter(c) || is_mark(c) {
            n += c.len_utf8();
        } else {
            break;
        }
    }
    if n == 0 {
        None
    } else {
        Some(first.len_utf8() + n)
    }
}

fn one_number(rest: &str) -> Option<usize> {
    let c = rest.chars().next()?;
    if is_num(c) {
        Some(c.len_utf8())
    } else {
        None
    }
}

fn punct(rest: &str) -> Option<usize> {
    let mut chars = rest.chars();
    let first = chars.next()?;
    let mut n = 0;
    let mut iter = chars;
    if first == ' ' {
        let second = iter.next()?;
        if !is_punct(second) {
            return None;
        }
        n = first.len_utf8() + second.len_utf8();
    } else if is_punct(first) {
        n = first.len_utf8();
    } else {
        return None;
    }
    let mut in_nl = false;
    for c in iter {
        if !in_nl && is_punct(c) {
            n += c.len_utf8();
        } else if c == '\n' || c == '\r' {
            in_nl = true;
            n += c.len_utf8();
        } else {
            break;
        }
    }
    Some(n)
}

fn newline_run(rest: &str) -> Option<usize> {
    let mut saw_nl = false;
    let mut last_nl_end = 0;
    let mut n = 0;
    for c in rest.chars() {
        if !c.is_whitespace() {
            break;
        }
        n += c.len_utf8();
        if c == '\n' || c == '\r' {
            saw_nl = true;
            last_nl_end = n;
        }
    }
    if saw_nl {
        Some(last_nl_end)
    } else {
        None
    }
}

fn trailing_space(rest: &str) -> Option<usize> {
    // Implements the official `\s+(?!\S)` branch exactly: a whitespace run that
    // is NOT immediately followed by a non-whitespace char. Greedy `\s+` with a
    // negative-lookahead fails unless it only consumes the whitespace up to the
    // final whitespace char; equivalently, emit `ws_len - last_ws_len` bytes
    // (leaving the final whitespace char for letter/punct/number branches), or
    // the whole run when it is the entire rest.
    let mut ws_len = 0usize;
    let mut last_ws_len = 0usize;
    for c in rest.chars() {
        if !c.is_whitespace() {
            break;
        }
        ws_len += c.len_utf8();
        last_ws_len = c.len_utf8();
    }
    if ws_len == 0 {
        return None;
    }
    if ws_len == rest.len() {
        return Some(ws_len);
    }
    if ws_len > last_ws_len {
        return Some(ws_len - last_ws_len);
    }
    None
}

fn space_run(rest: &str) -> Option<usize> {
    let mut n = 0;
    for c in rest.chars() {
        if c.is_whitespace() {
            n += c.len_utf8();
        } else {
            break;
        }
    }
    if n == 0 {
        None
    } else {
        Some(n)
    }
}

fn bpe(ranks: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Result<Vec<u32>, String> {
    if piece.is_empty() {
        return Ok(Vec::new());
    }
    let mut parts: Vec<usize> = (0..=piece.len()).collect();
    loop {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..parts.len().saturating_sub(2) {
            let start = parts[i];
            let end = parts[i + 2];
            if let Some(rank) = ranks.get(&piece[start..end]) {
                if best.map(|(r, _)| *rank < r).unwrap_or(true) {
                    best = Some((*rank, i));
                }
            }
        }
        let Some((_, idx)) = best else { break };
        parts.remove(idx + 1);
    }
    let mut ids = Vec::with_capacity(parts.len().saturating_sub(1));
    for i in 0..parts.len().saturating_sub(1) {
        let slice = &piece[parts[i]..parts[i + 1]];
        let id = ranks
            .get(slice)
            .copied()
            .ok_or_else(|| format!("missing bpe piece {slice:?}"))?;
        ids.push(id);
    }
    Ok(ids)
}

fn flush_bytes(pending: &mut Vec<u8>, out: &mut String) {
    if pending.is_empty() {
        return;
    }
    out.push_str(&String::from_utf8_lossy(pending));
    pending.clear();
}

fn special_name(id: u32) -> String {
    for (name, sid) in special_tokens() {
        if sid == id {
            return name;
        }
    }
    if (BASE..VOCAB).contains(&id) {
        format!("<|reserved_token_{id}|>")
    } else {
        "\u{FFFD}".into()
    }
}

fn special_tokens() -> Vec<(String, u32)> {
    const RAW: &[(&str, u32)] = &[
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
        ("<|object_ref_start|>", 248047),
        ("<|object_ref_end|>", 248048),
        ("<|box_start|>", 248049),
        ("<|box_end|>", 248050),
        ("<|quad_start|>", 248051),
        ("<|quad_end|>", 248052),
        ("<|vision_start|>", 248053),
        ("<|vision_end|>", 248054),
        ("<|vision_pad|>", 248055),
        ("<|image_pad|>", 248056),
        ("<|video_pad|>", 248057),
        ("<tool_call>", 248058),
        ("</tool_call>", 248059),
        ("<|fim_prefix|>", 248060),
        ("<|fim_middle|>", 248061),
        ("<|fim_suffix|>", 248062),
        ("<|fim_pad|>", 248063),
        ("<|repo_name|>", 248064),
        ("<|file_sep|>", 248065),
        ("<tool_response>", 248066),
        ("</tool_response>", 248067),
        ("<think>", 248068),
        ("</think>", 248069),
        ("<|audio_start|>", 248070),
        ("<|audio_end|>", 248071),
        ("<tts_pad>", 248072),
        ("<tts_text_bos>", 248073),
        ("<tts_text_eod>", 248074),
        ("<tts_text_bos_single>", 248075),
        ("<|audio_pad|>", 248076),
    ];
    RAW.iter().map(|(s, id)| ((*s).to_string(), *id)).collect()
}

fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Result<u8, String> {
        Ok(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("bad b64 {}", c as char)),
        })
    }
    let bytes = input.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'=' {
            break;
        }
        let a = val(bytes[i])?;
        let b = if i + 1 < bytes.len() && bytes[i + 1] != b'=' {
            val(bytes[i + 1])?
        } else {
            0
        };
        let c = if i + 2 < bytes.len() && bytes[i + 2] != b'=' {
            val(bytes[i + 2])?
        } else {
            0
        };
        let d = if i + 3 < bytes.len() && bytes[i + 3] != b'=' {
            val(bytes[i + 3])?
        } else {
            0
        };
        out.push((a << 2) | (b >> 4));
        if i + 2 < bytes.len() && bytes[i + 2] != b'=' {
            out.push((b << 4) | (c >> 2));
        }
        if i + 3 < bytes.len() && bytes[i + 3] != b'=' {
            out.push((c << 6) | d);
        }
        i += 4;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        let mp = std::env::var("QWEN4_MODEL_DIR")
            .map(|d| format!("{d}/tiktoken.model"))
            .unwrap_or_else(|_| {
                if Path::new(MODEL_PATH).exists() {
                    MODEL_PATH.to_string()
                } else {
                    format!("{}/models/Qwen4-35B-A3B-NVFP4/tiktoken.model", std::env::var("HOME").unwrap_or_default())
                }
            });
        Tokenizer::load(mp).expect("load tiktoken")
    }

    #[test]
    fn decode_matches_autotokenizer_and_encode_is_measured() {
        let tok = tok();
        let raw = fs::read_to_string(if Path::new(EXPECTED_PATH).exists() { EXPECTED_PATH } else { "tests/tok_expected.tsv" }).expect("expected tsv from AutoTokenizer");
        let mut encode_ok = 0usize;
        let mut encode_n = 0usize;
        let mut mismatches = Vec::new();
        for line in raw.lines() {
            let mut cols = line.split('\t');
            let text = String::from_utf8(b64_decode(cols.next().unwrap()).unwrap()).unwrap();
            let ids: Vec<u32> = cols
                .next()
                .unwrap()
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect();
            let decoded = String::from_utf8(b64_decode(cols.next().unwrap()).unwrap()).unwrap();
            let got_dec = tok.decode(&ids);
            assert_eq!(got_dec, decoded, "decode mismatch for {text:?}");
            let streamed = tok.decode_stream(&ids);
            assert_eq!(streamed, decoded, "stream decode mismatch for {text:?}");
            encode_n += 1;
            match tok.encode(&text) {
                Ok(got) if got == ids => encode_ok += 1,
                Ok(got) => mismatches.push(format!(
                    "encode differ {text:?}\n expected {ids:?}\n got      {got:?}"
                )),
                Err(err) => mismatches.push(format!("encode error {text:?}: {err}")),
            }
        }
        assert_eq!(encode_n, 5, "expected 5 sentences");
        if encode_ok != encode_n {
            panic!(
                "encode match {encode_ok}/{encode_n}\n{}",
                mismatches.join("\n")
            );
        }
    }

    #[test]
    fn trailing_space_backtracks_exactly_one_ws_char() {
        // Official Qwen4 regex branch order in match_at:
        //   contraction | letters | one_number | punct | newline_run | trailing_space | space_run
        // `trailing_space` implements `\s+(?!\S)` exactly: for a whitespace run
        // followed by a non-whitespace char, it must consume the run minus the
        // final whitespace char (so the next branch sees `\s?word`/`\s?punct`).
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("    def foo", vec!["   ", " def", " foo"]),
            ("  If", vec![" ", " If"]),
            ("  \"Object", vec![" ", " \"", "Object"]),
            (" 123", vec![" ", "1", "2", "3"]),
            ("  123", vec![" ", " ", "1", "2", "3"]),
            ("   ", vec!["   "]),
            ("   \tfoo", vec!["   ", "\tfoo"]),
            ("  \n  foo", vec!["  \n", " ", " foo"]),
        ];
        for (input, expected) in cases {
            let spans = pretokens(input).expect("pretokens");
            let got: Vec<&str> = spans.iter().map(|(a, b)| &input[*a..*b]).collect();
            assert_eq!(got, expected, "input {input:?}");
        }
    }

    #[test]
    fn trailing_space_full_run_to_eof_stays_one_token() {
        // A whitespace-only rest (EOF) is one trailing run, not an empty one.
        let spans = pretokens("   ").unwrap();
        let got: Vec<&str> = spans.iter().map(|(a, b)| &"   "[*a..*b]).collect();
        assert_eq!(got, vec!["   "]);
    }

    #[test]
    fn multiline_whitespace_run_is_left_to_newline_run_branch() {
        // `newline_run` (\s*[\r\n]+) runs before `trailing_space` (\s+(?!\S)):
        // a "blank-line then space-run" pattern captures up to the first
        // newline-run boundary, never lets trailing_space see those chars.
        let spans = pretokens("  \n  foo").unwrap();
        let got: Vec<&str> = spans.iter().map(|(a, b)| &"  \n  foo"[*a..*b]).collect();
        assert_eq!(got, vec!["  \n", " ", " foo"]);
    }
}
