use std::io::{self, Read};

use mem_gods_hook::bsc::{BscEncoder, NGRAM, SEED};

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).expect("stdin utf-8");
    let mut enc = BscEncoder::new(SEED, NGRAM);
    let hex: String = enc
        .encode_bits(&text)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("{hex}");
}
