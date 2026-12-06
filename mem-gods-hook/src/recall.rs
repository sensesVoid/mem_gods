use crate::bsc::{BscEncoder, NGRAM, SEED};
use crate::scan::VectorStore;
use rusqlite::Connection;

pub const TIER_BUDGETS_T0: usize = 200;
pub const TIER_BUDGETS_T1: usize = 800;
pub const RERANK_LIMIT: usize = 256;
pub const SECTION_ORDER: [&str; 6] = [
    "identity",
    "instruction",
    "preference",
    "goal",
    "decision",
    "note",
];

#[derive(Clone, Debug)]
pub struct Hit {
    pub kind: &'static str,
    pub id: i64,
    pub text: String,
    pub score: f64,
    pub tokens: usize,
}

pub fn estimate_tokens(text: &str) -> usize {
    (text.chars().count() / 4).max(1)
}

fn section_rank(section: &str) -> usize {
    SECTION_ORDER
        .iter()
        .position(|s| *s == section)
        .unwrap_or(SECTION_ORDER.len())
}

pub fn fill(hits: Vec<Hit>, budget: usize) -> Vec<Hit> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for hit in hits {
        if used + hit.tokens <= budget {
            used += hit.tokens;
            out.push(hit);
        }
    }
    out
}

pub fn t0(conn: &Connection, scope: &str, budget: usize) -> rusqlite::Result<Vec<Hit>> {
    let mut stmt = conn.prepare("SELECT section, key, body FROM agent_state WHERE scope=?")?;
    let rows = stmt.query_map([scope], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, Option<String>>(2)?,
        ))
    })?;
    let mut collected: Vec<(String, Option<String>, Option<String>)> = Vec::new();
    for row in rows {
        collected.push(row?);
    }
    collected.sort_by(|a, b| {
        section_rank(&a.0).cmp(&section_rank(&b.0)).then(
            a.1.clone()
                .unwrap_or_default()
                .cmp(&b.1.clone().unwrap_or_default()),
        )
    });

    let mut hits = Vec::new();
    for (index, (_section, _key, body)) in collected.iter().enumerate() {
        let text = body.clone().unwrap_or_default();
        hits.push(Hit {
            kind: "agent",
            id: index as i64,
            text: text.clone(),
            score: 1.0,
            tokens: estimate_tokens(&text),
        });
    }
    Ok(fill(hits, budget))
}

pub fn t1(
    conn: &Connection,
    vectors: &VectorStore,
    query: &str,
    budget: usize,
) -> Result<Vec<Hit>, Box<dyn std::error::Error>> {
    let mut hits: Vec<Hit> = Vec::new();

    if !vectors.is_empty() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let qvec = enc.encode_bits(query);
        // Scan only current beliefs (tx_to IS NULL). This is exact — the same
        // Hamming distances as scanning everything — but costs O(live) instead
        // of O(total), so superseded facts neither slow nor crowd out results.
        let live_ids: Vec<i64> = {
            let mut stmt = conn.prepare("SELECT id FROM fact WHERE tx_to IS NULL")?;
            let rows = stmt.query_map([], |row| row.get::<_, i64>(0))?;
            rows.collect::<Result<Vec<i64>, _>>()?
        };
        let scan_res = vectors.scan_ids(&qvec, &live_ids, RERANK_LIMIT);
        let distances: std::collections::HashMap<i64, u32> = scan_res.into_iter().collect();
        // Only the top candidates from the scan need their statement text;
        // fetching all 50K rows was the bottleneck (~90 ms). Query by id.
        let top_ids: Vec<i64> = distances.keys().copied().collect();
        if !top_ids.is_empty() {
            let placeholders = top_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!(
                "SELECT id, statement FROM fact WHERE tx_to IS NULL AND id IN ({})",
                placeholders
            );
            let mut stmt = conn.prepare(&sql)?;
            let params: Vec<&dyn rusqlite::ToSql> =
                top_ids.iter().map(|x| x as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(params.as_slice(), |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (fact_id, statement) = row?;
                if let Some(distance) = distances.get(&fact_id) {
                    hits.push(Hit {
                        kind: "fact",
                        id: fact_id,
                        text: statement.clone(),
                        score: 1.0 - (*distance as f64) / (crate::bsc::DIMS as f64),
                        tokens: estimate_tokens(&statement),
                    });
                }
            }
        }
    }

    let lowered = query.to_lowercase();
    let mut stmt =
        conn.prepare("SELECT id, name, body, trigger_keys FROM skill WHERE retired_at IS NULL")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            row.get::<_, Option<String>>(3)?,
        ))
    })?;
    for row in rows {
        let (skill_id, name, body, trigger_keys) = row?;
        let keys: Vec<String> =
            serde_json::from_str(trigger_keys.as_deref().unwrap_or("[]")).unwrap_or_default();
        let matched: Vec<String> = keys
            .into_iter()
            .filter(|k| lowered.contains(&k.to_lowercase()))
            .collect();
        if !matched.is_empty() {
            let text = body.unwrap_or(name);
            hits.push(Hit {
                kind: "skill",
                id: skill_id,
                text: text.clone(),
                score: 1.0,
                tokens: estimate_tokens(&text),
            });
        }
    }

    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    Ok(fill(hits, budget))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn tokens_are_a_quarter_of_the_characters_with_a_floor_of_one() {
        assert_eq!(estimate_tokens(""), 1);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 1);
        assert_eq!(estimate_tokens(&"a".repeat(400)), 100);
        assert_eq!(estimate_tokens("héllo"), 1);
    }

    #[test]
    fn fill_skips_an_item_that_would_overflow_and_keeps_later_ones() {
        let hit = |id, tokens| Hit {
            kind: "fact",
            id,
            text: String::new(),
            score: 0.0,
            tokens,
        };
        let kept = fill(vec![hit(1, 60), hit(2, 60), hit(3, 10)], 100);
        assert_eq!(kept.iter().map(|h| h.id).collect::<Vec<_>>(), vec![1, 3]);
    }

    fn seeded_conn() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE fact (id INTEGER PRIMARY KEY, statement TEXT NOT NULL, tx_to INTEGER);
             CREATE VIEW fact_current AS SELECT * FROM fact WHERE tx_to IS NULL;
             CREATE TABLE skill (id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                                 body TEXT NOT NULL, trigger_keys TEXT NOT NULL, retired_at INTEGER);
             CREATE TABLE agent_state (scope TEXT, section TEXT, key TEXT, body TEXT,
                                       updated_at INTEGER);",
        ).unwrap();
        conn
    }

    #[test]
    fn t1_ranks_a_matching_skill_above_facts() {
        let conn = seeded_conn();
        conn.execute(
            "INSERT INTO skill (id, name, body, trigger_keys) VALUES (1, 'deploy', 'Run make deploy.', '[\"deploy\"]')",
            [],
        ).unwrap();
        conn.execute(
            "INSERT INTO fact (id, statement) VALUES (1, 'deploy target is staging')",
            [],
        )
        .unwrap();

        let dir = tempdir().unwrap();
        let mut enc = BscEncoder::new(SEED, NGRAM);
        std::fs::write(
            dir.path().join("vectors.bin"),
            enc.encode_bits("deploy target is staging"),
        )
        .unwrap();

        let hits = t1(&conn, &VectorStore::new(dir.path()), "deploy", 800).unwrap();
        assert_eq!(hits[0].kind, "skill");
        assert_eq!(hits[0].text, "Run make deploy.");
        assert_eq!(hits[0].score, 1.0);
    }

    #[test]
    fn t1_skips_a_current_fact_with_no_vector() {
        let conn = seeded_conn();
        conn.execute(
            "INSERT INTO fact (id, statement) VALUES (1, 'never embedded')",
            [],
        )
        .unwrap();

        let dir = tempdir().unwrap();
        let hits = t1(&conn, &VectorStore::new(dir.path()), "anything", 800).unwrap();
        assert!(
            hits.is_empty(),
            "an unembedded fact must be skipped, not scored at distance 0"
        );
    }
}
