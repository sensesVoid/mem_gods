use crate::bsc::{BscEncoder, DIMS, NGRAM, SEED, VECTOR_BYTES};
use crate::scan::{scan_blobs, VectorStore};
use rusqlite::Connection;
use std::collections::HashMap;

pub const TIER_BUDGETS_T0: usize = 200;
pub const TIER_BUDGETS_T1: usize = 800;
pub const RERANK_LIMIT: usize = 256;
// Must stay in step with mem_gods/recall.py: the two read paths are supposed to
// deliver the same packet.
pub const SKILL_BODY_TOKENS: usize = 200;
pub const SKILL_ID_TOKENS: usize = 400;
pub const SKILL_LIMIT: usize = 1;
pub const SKILL_ID_LIMIT: usize = 2;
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

fn words_of(text: &str) -> std::collections::HashSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

/// Every word of the key must appear, so ``release`` does not fire on
/// ``released`` and a multi-word key is more specific than a single word.
fn phrase_in(key: &str, words: &std::collections::HashSet<String>) -> bool {
    let mut any = false;
    for part in key.split(|c: char| !c.is_ascii_alphanumeric()) {
        if part.chars().count() < 3 {
            continue;
        }
        any = true;
        if !words.contains(&part.to_ascii_lowercase()) {
            return false;
        }
    }
    any
}

/// Skill ids the turn named outright (``skill 12``, ``skills #12``, ``skill#12``).
fn skill_refs(query: &str) -> Vec<i64> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '#'))
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    let mut out: Vec<i64> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i].trim_start_matches('#');
        if token == "skill" || token == "skills" {
            if let Some(next) = tokens.get(i + 1) {
                if let Ok(id) = next.trim_start_matches('#').parse::<i64>() {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                    i += 1;
                }
            }
        } else if let Some(rest) = token.strip_prefix("skill#") {
            if let Ok(id) = rest.parse::<i64>() {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        i += 1;
    }
    out
}

/// Cut on a line boundary so a partial step never reads as a whole one.
fn clip(text: &str, max_tokens: usize) -> String {
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let limit = (max_tokens * 4).min(chars.len());
    let window = &chars[..limit];
    let newline = window.iter().rposition(|c| *c == '\n');
    let cut = match newline {
        Some(i) if i >= limit / 2 => i,
        _ => match window.iter().rposition(|c| *c == ' ') {
            Some(i) if i > 0 => i,
            _ => window.len(),
        },
    };
    let mut out: String = chars[..cut].iter().collect();
    let trimmed = out.trim_end().chars().count();
    out = out.chars().take(trimmed).collect();
    out.push_str("\n[truncated]");
    out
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

    // Skills are demand-injected: a turn that names an id gets that body, and
    // otherwise at most one skill whose name or trigger matches as whole
    // words. Nothing ever sends a catalog of skills.
    let words = words_of(query);
    let requested: Vec<i64> = skill_refs(query).into_iter().take(SKILL_ID_LIMIT).collect();
    for skill_id in &requested {
        let body: Option<String> = conn
            .query_row(
                "SELECT body FROM skill WHERE id=? AND retired_at IS NULL",
                [skill_id],
                |row| row.get(0),
            )
            .ok();
        if let Some(body) = body {
            let text = clip(&body, SKILL_ID_TOKENS);
            hits.push(Hit {
                kind: "skill",
                id: *skill_id,
                text: text.clone(),
                score: 1.05,
                tokens: estimate_tokens(&text),
            });
        }
    }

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
    let mut candidates: Vec<(usize, i64, String)> = Vec::new();
    for row in rows {
        let (skill_id, name, body, trigger_keys) = row?;
        if requested.contains(&skill_id) {
            continue;
        }
        let keys: Vec<String> =
            serde_json::from_str(trigger_keys.as_deref().unwrap_or("[]")).unwrap_or_default();
        let best = keys
            .iter()
            .chain(std::iter::once(&name))
            .filter(|k| phrase_in(k, &words))
            .map(|k| k.chars().count())
            .max()
            .unwrap_or(0);
        if best > 0 {
            candidates.push((best, skill_id, body.unwrap_or(name)));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, skill_id, body) in candidates.into_iter().take(SKILL_LIMIT) {
        let text = clip(&body, SKILL_BODY_TOKENS);
        hits.push(Hit {
            kind: "skill",
            id: skill_id,
            text: text.clone(),
            score: 1.0,
            tokens: estimate_tokens(&text),
        });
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

    fn skill_hits(hits: &[Hit]) -> Vec<&Hit> {
        hits.iter().filter(|h| h.kind == "skill").collect()
    }

    #[test]
    fn t1_injects_a_skill_named_by_id_without_any_trigger() {
        let conn = seeded_conn();
        conn.execute(
            "INSERT INTO skill (id, name, body, trigger_keys) VALUES (7, 'rollback', 'Run the rollback.', '[\"zzz\"]')",
            [],
        )
        .unwrap();
        let dir = tempdir().unwrap();

        let hits = t1(
            &conn,
            &VectorStore::new(dir.path()),
            "follow skill 7 please",
            800,
        )
        .unwrap();
        let skills = skill_hits(&hits);
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].id, 7);
        assert_eq!(skills[0].score, 1.05);
    }

    #[test]
    fn t1_matches_a_trigger_only_as_a_whole_word() {
        let conn = seeded_conn();
        conn.execute(
            "INSERT INTO skill (id, name, body, trigger_keys) VALUES (1, 'ship', 'Ship it.', '[\"release\"]')",
            [],
        )
        .unwrap();
        let dir = tempdir().unwrap();
        let vectors = VectorStore::new(dir.path());

        let released = t1(&conn, &vectors, "they prematurely released it", 800).unwrap();
        assert!(skill_hits(&released).is_empty());

        let releasing = t1(&conn, &vectors, "ready to release", 800).unwrap();
        assert_eq!(skill_hits(&releasing).len(), 1);
    }

    #[test]
    fn t1_sends_at_most_one_implicit_skill() {
        let conn = seeded_conn();
        for (id, name) in [
            (1, "deploy checklist"),
            (2, "deploy rollback"),
            (3, "deploy hotfix"),
        ] {
            conn.execute(
                "INSERT INTO skill (id, name, body, trigger_keys) VALUES (?,?,?,'[\"deploy\"]')",
                rusqlite::params![id, name, format!("Body for {name}.")],
            )
            .unwrap();
        }
        let dir = tempdir().unwrap();

        let hits = t1(&conn, &VectorStore::new(dir.path()), "deploy", 800).unwrap();
        assert_eq!(skill_hits(&hits).len(), 1);
    }

    #[test]
    fn clip_cuts_on_a_line_boundary_and_says_so() {
        let body = (0..40)
            .map(|i| format!("step {i}"))
            .collect::<Vec<_>>()
            .join(
                "
",
            );
        let clipped = clip(&body, 5);
        assert!(clipped.ends_with("[truncated]"));
        assert!(clipped.lines().rev().nth(1).unwrap().starts_with("step "));
        assert_eq!(clip("short", 10), "short");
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
