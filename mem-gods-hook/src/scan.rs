use crate::bsc::VECTOR_BYTES;
use std::collections::BinaryHeap;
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

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rank only the given 1-based fact ids (the current beliefs), by Hamming
    /// distance to `query`. Cost is O(len(ids)), not O(total records), so
    /// superseded vectors never crowd out live ones or slow the scan.
    pub fn scan_ids(
        &self,
        query: &[u8; VECTOR_BYTES],
        ids: &[i64],
        limit: usize,
    ) -> Vec<(i64, u32)> {
        if limit == 0 || ids.is_empty() || self.bytes.is_empty() {
            return Vec::new();
        }
        let mut q = [0u64; VECTOR_BYTES / 8];
        unsafe {
            for (j, slot) in q.iter_mut().enumerate() {
                *slot = (query.as_ptr().add(j * 8) as *const u64).read_unaligned();
            }
        }
        let n = self.bytes.len() / VECTOR_BYTES;
        let mut heap: BinaryHeap<(u32, i64)> = BinaryHeap::with_capacity(limit.min(ids.len()));
        for &id in ids {
            if id < 1 || (id as usize) > n {
                continue;
            }
            let start = (id as usize - 1) * VECTOR_BYTES;
            let rec = &self.bytes[start..start + VECTOR_BYTES];
            let mut dist = 0u32;
            unsafe {
                for (j, &wq) in q.iter().enumerate() {
                    let v = (rec.as_ptr().add(j * 8) as *const u64).read_unaligned();
                    dist += (v ^ wq).count_ones();
                }
            }
            if heap.len() < limit {
                heap.push((dist, id));
            } else if let Some(top) = heap.peek() {
                if dist < top.0 || (dist == top.0 && id < top.1) {
                    heap.pop();
                    heap.push((dist, id));
                }
            }
        }
        let mut out: Vec<(i64, u32)> = heap.into_iter().map(|(d, id)| (id, d)).collect();
        out.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        out
    }

    pub fn scan(&self, query: &[u8; VECTOR_BYTES], limit: usize) -> Vec<(i64, u32)> {
        if limit == 0 || self.bytes.is_empty() {
            return Vec::new();
        }
        // Interpret each 128-byte vector as 16 native u64 words so the
        // Hamming distance is 16 XOR + popcount instead of 128 byte ops.
        let mut q = [0u64; VECTOR_BYTES / 8];
        unsafe {
            for (j, slot) in q.iter_mut().enumerate() {
                *slot = (query.as_ptr().add(j * 8) as *const u64).read_unaligned();
            }
        }
        let n = self.bytes.len() / VECTOR_BYTES;
        // Top-K via a max-heap keyed by (distance, id): keeps the worst
        // candidate on top so a better one evicts it, avoiding a full sort
        // of all N records.
        let mut heap: BinaryHeap<(u32, i64)> = BinaryHeap::with_capacity(limit.min(n));
        for i in 0..n {
            let start = i * VECTOR_BYTES;
            let rec = &self.bytes[start..start + VECTOR_BYTES];
            let mut dist = 0u32;
            unsafe {
                for (j, &wq) in q.iter().enumerate() {
                    let v = (rec.as_ptr().add(j * 8) as *const u64).read_unaligned();
                    dist += (v ^ wq).count_ones();
                }
            }
            let id = (i as i64) + 1;
            if heap.len() < limit {
                heap.push((dist, id));
            } else if let Some(top) = heap.peek() {
                if dist < top.0 || (dist == top.0 && id < top.1) {
                    heap.pop();
                    heap.push((dist, id));
                }
            }
        }
        let mut out: Vec<(i64, u32)> = heap.into_iter().map(|(d, id)| (id, d)).collect();
        out.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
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

    #[test]
    fn scan_ids_ranks_only_the_given_ids() {
        let a = [0x00u8; VECTOR_BYTES];
        let mut b = [0x00u8; VECTOR_BYTES];
        b[0] = 0xFF;
        let mut c = [0x00u8; VECTOR_BYTES];
        c[0] = 0x0F;
        let (_dir, vs) = store(&[a, b, c]);
        // id 2 is the worst match; asking only for {1,3} must never return it.
        assert_eq!(vs.scan_ids(&a, &[1, 3], 10), vec![(1, 0), (3, 4)]);
        assert_eq!(vs.scan_ids(&a, &[2], 10), vec![(2, 8)]);
    }

    #[test]
    fn scan_ids_skips_out_of_range_ids() {
        let a = [0x00u8; VECTOR_BYTES];
        let (_dir, vs) = store(&[a]);
        assert_eq!(vs.scan_ids(&a, &[1, 99], 10), vec![(1, 0)]);
    }
}
