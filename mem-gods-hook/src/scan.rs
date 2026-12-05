use crate::bsc::VECTOR_BYTES;
use std::fs;
use std::path::Path;

pub struct VectorStore {
    bytes: Vec<u8>,
}

impl VectorStore {
    pub fn new(scope_dir: &Path) -> Self {
        let path = scope_dir.join("vectors.bin");
        let bytes = fs::read(path).unwrap_or_default();
        Self { bytes }
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / VECTOR_BYTES
    }

    pub fn scan(&self, query: &[u8; VECTOR_BYTES], limit: usize) -> Vec<(i64, u32)> {
        if limit == 0 || self.bytes.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(i64, u32)> = Vec::new();
        for i in 0..self.len() {
            let start = i * VECTOR_BYTES;
            let end = start + VECTOR_BYTES;
            let record = &self.bytes[start..end];
            let dist: u32 = record
                .iter()
                .zip(query.iter())
                .map(|(a, b)| (a ^ b).count_ones())
                .sum();
            out.push(((i as i64) + 1, dist));
        }
        out.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        out.truncate(limit);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn store(records: &[[u8; VECTOR_BYTES]]) -> (tempfile::TempDir, VectorStore) {
        let dir = tempfile::tempdir().unwrap();
        let mut buf = Vec::new();
        for r in records {
            buf.extend_from_slice(r);
        }
        fs::write(dir.path().join("vectors.bin"), buf).unwrap();
        let vs = VectorStore::new(dir.path());
        (dir, vs)
    }

    #[test]
    fn scan_ranks_exact_record_first() {
        let a = [0x00u8; VECTOR_BYTES];
        let mut b = [0x00u8; VECTOR_BYTES];
        b[0] = 0xFF;
        let (_dir, vs) = store(&[a, b]);
        assert_eq!(vs.len(), 2);
        assert_eq!(vs.scan(&b, 10), vec![(2, 0), (1, 8)]);
    }

    #[test]
    fn scan_breaks_distance_ties_by_id() {
        let a = [0x00u8; VECTOR_BYTES];
        let (_dir, vs) = store(&[a, a, a]);
        assert_eq!(vs.scan(&a, 10), vec![(1, 0), (2, 0), (3, 0)]);
    }

    #[test]
    fn scan_honours_the_limit() {
        let a = [0x00u8; VECTOR_BYTES];
        let (_dir, vs) = store(&[a, a, a]);
        assert_eq!(vs.scan(&a, 2).len(), 2);
    }
}
