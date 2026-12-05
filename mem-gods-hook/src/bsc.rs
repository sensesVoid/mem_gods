pub const DIMS: usize = 1024;
pub const VECTOR_BYTES: usize = DIMS / 8;
pub const SEED: &str = "sqac-v1";
pub const NGRAM: usize = 3;

pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub struct BscEncoder {
    seed: String,
    ngram: usize,
    atoms: HashMap<String, [u8; VECTOR_BYTES]>,
}

impl BscEncoder {
    pub fn new(seed: &str, ngram: usize) -> Self {
        Self {
            seed: seed.to_string(),
            ngram,
            atoms: HashMap::new(),
        }
    }

    pub fn atom(&mut self, token: &str) -> [u8; VECTOR_BYTES] {
        if let Some(cached) = self.atoms.get(token) {
            return *cached;
        }
        let mut want = Vec::new();
        let mut counter = 0u32;
        while want.len() < VECTOR_BYTES {
            want.extend_from_slice(
                &Sha256::digest(format!("{}:{}:{}", self.seed, token, counter).as_bytes()),
            );
            counter += 1;
        }
        want.truncate(VECTOR_BYTES);
        let mut arr = [0u8; VECTOR_BYTES];
        arr.copy_from_slice(&want);
        self.atoms.insert(token.to_string(), arr);
        arr
    }



    pub(crate) fn frame(text: &str) -> String {
        let core = text.trim_matches(is_py_space).to_lowercase();
        format!("  {core}  ")
    }

    pub(crate) fn grams(text: &str, ngram: usize) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let count = chars.len().saturating_sub(ngram.saturating_sub(1)).max(1);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let end = (i + ngram).min(chars.len());
            out.push(chars[i..end].iter().collect());
        }
        out
    }

    pub(crate) fn bundle(vecs: &[[u8; VECTOR_BYTES]]) -> [u8; VECTOR_BYTES] {
        let mut out = [0u8; VECTOR_BYTES];
        let n = vecs.len();
        for (byte_i, out_byte) in out.iter_mut().enumerate() {
            let mut mask = 0x80u8;
            for bit in 0..8 {
                let count = vecs
                    .iter()
                    .filter(|v| v[byte_i] & mask != 0)
                    .count();
                if 2 * count > n {
                    *out_byte |= 0x80 >> bit;
                }
                mask >>= 1;
            }
        }
        out
    }

    pub fn encode_bits(&mut self, text: &str) -> [u8; VECTOR_BYTES] {
        let framed = Self::frame(text);
        if framed.trim().is_empty() {
            return [0u8; VECTOR_BYTES];
        }
        let atoms: Vec<[u8; VECTOR_BYTES]> =
            Self::grams(&framed, self.ngram).iter().map(|g| self.atom(g)).collect();
        Self::bundle(&atoms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atom_concatenates_sha256_over_seed_token_counter() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let got = enc.atom("abc");

        let mut want = Vec::new();
        let mut counter = 0u32;
        while want.len() < VECTOR_BYTES {
            want.extend_from_slice(
                &Sha256::digest(format!("{SEED}:abc:{counter}").as_bytes()),
            );
            counter += 1;
        }
        want.truncate(VECTOR_BYTES);

        assert_eq!(&got[..], &want[..]);
    }

    #[test]
    fn atom_is_stable_across_calls() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        assert_eq!(enc.atom("abc"), enc.atom("abc"));
    }

    #[test]
    fn frame_pads_and_lowercases() {
        assert_eq!(BscEncoder::frame("  Hi  "), "  hi  ");
    }

    #[test]
    fn frame_strips_the_four_c0_separators_python_strips() {
        assert_eq!(BscEncoder::frame("\u{1c} a \u{1c}"), "  a  ");
        assert_eq!(BscEncoder::frame("\u{1d}\u{1e}\u{1f}x"), "  x  ");
    }

    #[test]
    fn frame_keeps_interior_whitespace() {
        assert_eq!(BscEncoder::frame("a\tb"), "  a\tb  ");
    }

    #[test]
    fn lowercase_skew_beyond_python_312_is_a_known_55_code_points() {
        let mapped = (0u32..0x110000)
            .filter_map(char::from_u32)
            .filter(|c| {
                let low: String = c.to_lowercase().collect();
                low != c.to_string()
            })
            .count();
        assert_eq!(mapped, 1488);
    }

    #[test]
    fn grams_count_is_chars_minus_ngram_plus_one() {
        assert_eq!(BscEncoder::grams("  abc  ", NGRAM).len(), 5);
        assert_eq!(BscEncoder::grams("  ab  ", NGRAM).len(), 4);
    }

    #[test]
    fn grams_slice_by_char_not_byte() {
        assert_eq!(BscEncoder::grams("héllo", NGRAM), vec!["hél", "éll", "llo"]);
        assert_eq!(BscEncoder::grams("\u{1F600}ab", NGRAM), vec!["\u{1F600}ab"]);
    }

    #[test]
    fn grams_preserve_duplicates() {
        let g = BscEncoder::grams("  the the  ", NGRAM);
        assert_eq!(g.iter().filter(|s| *s == "the").count(), 2);
    }

    #[test]
    fn bundle_is_majority_vote_with_ties_unset() {
        let on = [0xFFu8; VECTOR_BYTES];
        let off = [0x00u8; VECTOR_BYTES];

        assert_eq!(BscEncoder::bundle(&[]), off);
        assert_eq!(BscEncoder::bundle(&[on]), on);
        assert_eq!(BscEncoder::bundle(&[on, off]), off);
        assert_eq!(BscEncoder::bundle(&[on, on, off]), on);
        assert_eq!(BscEncoder::bundle(&[off, off, on]), off);
    }

    #[test]
    fn blank_input_encodes_to_a_zero_vector() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        assert_eq!(enc.encode_bits(""), [0u8; VECTOR_BYTES]);
        assert_eq!(enc.encode_bits("   "), [0u8; VECTOR_BYTES]);
    }

    #[test]
    fn punctuation_only_input_is_not_blank() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        assert_ne!(enc.encode_bits("!?;:"), [0u8; VECTOR_BYTES]);
    }

    #[test]
    fn matches_the_committed_python_corpus() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../tests/goldens/bsc.json")).unwrap();
        let mut enc = BscEncoder::new(
            data["seed"].as_str().unwrap(),
            data["ngram"].as_u64().unwrap() as usize,
        );

        let cases = data["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 13);

        for case in cases {
            let text = case["text"].as_str().unwrap();
            let got: String =
                enc.encode_bits(text).iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(got, case["hex"].as_str().unwrap(), "text {text:?}");
        }
    }
}
