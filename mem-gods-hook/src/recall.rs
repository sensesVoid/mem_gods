use crate::bsc::{BscEncoder, DIMS, NGRAM, SEED, VECTOR_BYTES};
use crate::scan::{scan_blobs, VectorStore};
use rusqlite::Connection;
use std::collections::HashMap;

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

    // Prefer vectors stored in the row (fact.vec): O(live) I/O, no full-file
    // read. Fall back to vectors.bin when the column is absent or the live
    // rows predate the column.
    let mut enc = BscEncoder::new(SEED, NGRAM);
    let qvec = enc.encode_bits(query);

    let mut fact_hits: Vec<Hit> = Vec::new();
    let mut handled = false;
    if let Ok(mut stmt) = conn.prepare("SELECT id, statement, vec FROM fact_current") {
        let rows: Vec<(i64, String, Option<Vec<u8>>)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<Vec<u8>>>(2)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        if rows.is_empty() {
            handled = true;
        } else if rows.iter().all(|r| {
            r.2.as_ref()
                .map(|v| v.len() == VECTOR_BYTES)
                .unwrap_or(false)
        }) {
            let items: Vec<(i64, Vec<u8>)> =
                rows.iter().map(|r| (r.0, r.2.clone().unwrap())).collect();
            let distances: HashMap<i64, u32> = scan_blobs(&qvec, &items, RERANK_LIMIT)
                .into_iter()
                .collect();
            for (fact_id, statement, _) in &rows {
                if let Some(distance) = distances.get(fact_id) {
                    fact_hits.push(Hit {
                        kind: "fact",
                        id: *fact_id,
                        text: statement.clone(),
                        score: 1.0 - (*distance as f64) / (DIMS as f64),
                        tokens: estimate_tokens(statement),
                    });
                }
            }
            handled = true;
        }
    }

    if !handled && !vectors.is_empty() {
        // Fallback: scan vectors.bin for the live ids, then fetch the top texts.
        let live_ids: Vec<i64> = {
            let mut stmt = conn.prepare("SELECT id FROM fact WHERE tx_to IS NULL")?;
            let rows = stmt.query_map([], |row| row.get::<_, i64>(0))?;
            rows.collect::<Result<Vec<i64>, _>>()?
        };
        let distances: HashMap<i64, u32> = vectors
            .scan_ids(&qvec, &live_ids, RERANK_LIMIT)
            .into_iter()
            .collect();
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
                    fact_hits.push(Hit {
                        kind: "fact",
                        id: fact_id,
                        text: statement.clone(),
                        score: 1.0 - (*distance as f64) / (DIMS as f64),
                        tokens: estimate_tokens(&statement),
                    });
                }
            }
        }
    }
    hits.extend(fact_hits);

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
    fn t1_reads_vectors_from_the_row_without_a_sidecar() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE fact (id INTEGER PRIMARY KEY, statement TEXT NOT NULL,
                                tx_to INTEGER, vec BLOB);
             CREATE VIEW fact_current AS SELECT * FROM fact WHERE tx_to IS NULL;
             CREATE TABLE skill (id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                                 body TEXT NOT NULL, trigger_keys TEXT NOT NULL, retired_at INTEGER);
             CREATE TABLE agent_state (scope TEXT, section TEXT, key TEXT, body TEXT,
                                       updated_at INTEGER);",
        )
        .unwrap();
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let statement = "deploy target is staging";
        conn.execute(
            "INSERT INTO fact (id, statement, vec) VALUES (1, ?, ?)",
            rusqlite::params![statement, enc.encode_bits(statement)],
        )
        .unwrap();

        let dir = tempdir().unwrap();
        let hits = t1(&conn, &VectorStore::new(dir.path()), "deploy target", 800).unwrap();
        assert_eq!(
            hits.iter().find(|h| h.kind == "fact").map(|h| h.id),
            Some(1),
            "a row-stored vector must be scanned without vectors.bin"
        );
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
