use crate::bsc::VECTOR_BYTES;

/// Rank `(id, 128-byte blob)` pairs by Hamming distance to `query`.
///
/// Used when vectors live in SQLite (`fact.vec`): the caller already holds only
/// the live rows, so there is no full-file read.
pub fn scan_blobs(
    query: &[u8; VECTOR_BYTES],
    items: &[(i64, Vec<u8>)],
    limit: usize,
) -> Vec<(i64, u32)> {
    if limit == 0 || items.is_empty() {
        return Vec::new();
    }
    let mut q = [0u64; VECTOR_BYTES / 8];
    unsafe {
        for (j, slot) in q.iter_mut().enumerate() {
            *slot = (query.as_ptr().add(j * 8) as *const u64).read_unaligned();
        }
    }
    let mut heap: std::collections::BinaryHeap<(u32, i64)> =
        std::collections::BinaryHeap::with_capacity(limit.min(items.len()));
    for (id, blob) in items {
        if blob.len() != VECTOR_BYTES {
            continue;
        }
        let mut dist = 0u32;
        unsafe {
            for (j, &wq) in q.iter().enumerate() {
                let v = (blob.as_ptr().add(j * 8) as *const u64).read_unaligned();
                dist += (v ^ wq).count_ones();
            }
        }
        let id = *id;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsc::VECTOR_BYTES;

    #[test]
    fn scan_blobs_matches_expected() {
        let a = [0x00u8; VECTOR_BYTES];
        let mut b = [0x00u8; VECTOR_BYTES];
        b[0] = 0xFF;
        let items = vec![(1i64, a.to_vec()), (2, b.to_vec())];
        let out = scan_blobs(&b, &items, 10);
        assert_eq!(out[0].0, 2);
    }
}
