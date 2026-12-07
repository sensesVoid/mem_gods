use crate::bsc::{BscEncoder, DIMS, NGRAM, SEED, VECTOR_BYTES};
use crate::scan::scan_blobs;
use rusqlite::{params_from_iter, Connection};
use std::collections::{HashMap, HashSet};

pub const TIER_BUDGETS_T0: usize = 200;
pub const TIER_BUDGETS_T1: usize = 800;
pub const RERANK_LIMIT: usize = 256;
pub const DOC_RERANK_LIMIT: usize = 64;
pub const DOC_LINK_DEPTH: usize = 2;
pub const DOC_LINK_DOCS: usize = 8;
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

/// Single source of truth for what counts as a word character. Keep this in
/// step with the Python ``_WORD`` regex (``[^\W_]+``).
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric()
}

fn words_of(text: &str) -> std::collections::HashSet<String> {
    text.split(|c| !is_word_char(c))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

/// Every word of the key must appear, so ``release`` does not fire on
/// ``released`` and a multi-word key is more specific than a single word.
fn phrase_in(key: &str, words: &std::collections::HashSet<String>) -> bool {
    let mut any = false;
    for part in key.split(|c| !is_word_char(c)) {
        if part.chars().count() < 3 {
            continue;
        }
        any = true;
        if !words.contains(&part.to_lowercase()) {
            return false;
        }
    }
    any
}

/// Skill ids the turn named outright (``skill 12``, ``skills #12``, ``skill#12``).
fn skill_refs(query: &str) -> Vec<i64> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|t| t.trim_matches(|c| !is_word_char(c) && c != '#'))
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

fn fts_query(text: &str) -> String {
    text.split(|c| !is_word_char(c))
        .filter(|token| token.chars().count() >= 2)
        .map(|token| format!("\"{}\"", token.to_lowercase()))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn rank_chunks(
    rows: &[(i64, i64, String, Option<Vec<u8>>)],
    qvec: &[u8; VECTOR_BYTES],
    base: f64,
    spread: f64,
) -> Vec<Hit> {
    let items: Vec<(i64, Vec<u8>)> = rows
        .iter()
        .filter_map(|row| {
            row.3
                .as_ref()
                .filter(|vec| vec.len() == VECTOR_BYTES)
                .map(|vec| (row.0, vec.clone()))
        })
        .collect();
    if items.is_empty() {
        return Vec::new();
    }
    let distances: HashMap<i64, u32> = scan_blobs(qvec, &items, DOC_RERANK_LIMIT)
        .into_iter()
        .collect();
    rows.iter()
        .filter_map(|(id, _doc_id, text, _)| {
            let distance = distances.get(id)?;
            Some(Hit {
                kind: "doc",
                id: *id,
                text: text.clone(),
                score: base + spread * (1.0 - (*distance as f64) / (DIMS as f64)),
                tokens: estimate_tokens(text),
            })
        })
        .collect()
}

fn linked_docs(conn: &Connection, doc_ids: &[i64]) -> Vec<i64> {
    if doc_ids.is_empty() {
        return Vec::new();
    }
    let marks = vec!["?"; doc_ids.len()].join(",");
    let sql = format!(
        "SELECT dst_doc_id AS id FROM doc_link WHERE src_doc_id IN ({marks}) \
         UNION SELECT src_doc_id AS id FROM doc_link WHERE dst_doc_id IN ({marks})"
    );
    let mut params: Vec<i64> = doc_ids.to_vec();
    params.extend_from_slice(doc_ids);
    let Ok(mut stmt) = conn.prepare(&sql) else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(params_from_iter(params.iter()), |row| row.get::<_, i64>(0))
    else {
        return Vec::new();
    };
    let mut ids: Vec<i64> = rows.filter_map(Result::ok).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// FTS narrows chunks, vectors rerank them, then two link hops add neighbours.
/// A scope the Python writer has not opened yet has no FTS table: return empty
/// instead of failing the whole turn.
pub fn doc_hits(conn: &Connection, query: &str, qvec: &[u8; VECTOR_BYTES]) -> Vec<Hit> {
    let fts = fts_query(query);
    if fts.is_empty() {
        return Vec::new();
    }
    let Ok(mut stmt) =
        conn.prepare("SELECT rowid FROM doc_chunk_fts WHERE doc_chunk_fts MATCH ? LIMIT ?")
    else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(rusqlite::params![fts, DOC_RERANK_LIMIT as i64], |row| {
        row.get::<_, i64>(0)
    }) else {
        return Vec::new();
    };
    let ids: Vec<i64> = rows.filter_map(Result::ok).collect();
    if ids.is_empty() {
        return Vec::new();
    }

    let marks = vec!["?"; ids.len()].join(",");
    let sql = format!("SELECT id, doc_id, text, vec FROM doc_chunk WHERE id IN ({marks})");
    let Ok(mut chunk_stmt) = conn.prepare(&sql) else {
        return Vec::new();
    };
    let Ok(chunk_rows) = chunk_stmt.query_map(params_from_iter(ids.iter()), |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Option<Vec<u8>>>(3)?,
        ))
    }) else {
        return Vec::new();
    };
    let seed_rows: Vec<(i64, i64, String, Option<Vec<u8>>)> =
        chunk_rows.filter_map(Result::ok).collect();

    let mut hits = rank_chunks(&seed_rows, qvec, -0.5, 0.1);
    let mut seen_chunks: HashSet<i64> = hits.iter().map(|hit| hit.id).collect();
    let mut seen_docs: HashSet<i64> = seed_rows.iter().map(|row| row.1).collect();
    let mut frontier: Vec<i64> = seen_docs.iter().copied().collect();
    frontier.sort_unstable();

    for depth in 0..DOC_LINK_DEPTH {
        let mut neighbours: Vec<i64> = linked_docs(conn, &frontier)
            .into_iter()
            .filter(|id| !seen_docs.contains(id))
            .collect();
        neighbours.truncate(DOC_LINK_DOCS);
        if neighbours.is_empty() {
            break;
        }
        let marks = vec!["?"; neighbours.len()].join(",");
        let sql = format!(
            "SELECT id, doc_id, text, vec FROM doc_chunk \
             WHERE doc_id IN ({marks}) ORDER BY doc_id, ordinal LIMIT ?"
        );
        let Ok(mut linked_stmt) = conn.prepare(&sql) else {
            break;
        };
        let mut params: Vec<i64> = neighbours.clone();
        params.push(DOC_RERANK_LIMIT as i64);
        let Ok(linked_rows) = linked_stmt.query_map(params_from_iter(params.iter()), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<Vec<u8>>>(3)?,
            ))
        }) else {
            break;
        };
        let linked_rows: Vec<(i64, i64, String, Option<Vec<u8>>)> =
            linked_rows.filter_map(Result::ok).collect();
        for hit in rank_chunks(&linked_rows, qvec, -0.6 - 0.02 * (depth as f64), 0.05) {
            if seen_chunks.insert(hit.id) {
                hits.push(hit);
            }
        }
        seen_docs.extend(neighbours.iter().copied());
        frontier = neighbours;
    }

    hits
}

pub fn t1(
    conn: &Connection,
    query: &str,
    budget: usize,
) -> Result<Vec<Hit>, Box<dyn std::error::Error>> {
    let mut hits: Vec<Hit> = Vec::new();

    // Vectors live on the row (fact.vec): O(live) I/O, no sidecar fallback.
    let mut enc = BscEncoder::new(SEED, NGRAM);
    let qvec = enc.encode_bits(query);

    let mut fact_hits: Vec<Hit> = Vec::new();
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
        if !rows.is_empty()
            && rows.iter().all(|r| {
                r.2.as_ref()
                    .map(|v| v.len() == VECTOR_BYTES)
                    .unwrap_or(false)
            })
        {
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
        }
    }

    hits.extend(fact_hits);
    hits.extend(doc_hits(conn, query, &qvec));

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

        let hits = t1(&conn, "follow skill 7 please", 800).unwrap();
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
        let released = t1(&conn, "they prematurely released it", 800).unwrap();
        assert!(skill_hits(&released).is_empty());

        let releasing = t1(&conn, "ready to release", 800).unwrap();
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
        let hits = t1(&conn, "deploy", 800).unwrap();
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

        let hits = t1(&conn, "deploy", 800).unwrap();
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

        let hits = t1(&conn, "deploy target", 800).unwrap();
        assert_eq!(
            hits.iter().find(|h| h.kind == "fact").map(|h| h.id),
            Some(1),
            "a row-stored vector must be scanned"
        );
    }

    fn doc_conn() -> Connection {
        let conn = seeded_conn();
        conn.execute_batch(
            "CREATE TABLE doc_chunk (id INTEGER PRIMARY KEY, doc_id INTEGER,
                                     ordinal INTEGER, text TEXT NOT NULL, vec BLOB);
             CREATE VIRTUAL TABLE doc_chunk_fts USING fts5(
               text, content='doc_chunk', content_rowid='id');
             CREATE TABLE doc_link (src_doc_id INTEGER, dst_doc_id INTEGER, kind TEXT);",
        )
        .unwrap();
        conn
    }

    #[test]
    fn t1_returns_a_doc_chunk_for_a_matching_query() {
        let conn = doc_conn();
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let text = "The deploy target is staging.";
        conn.execute(
            "INSERT INTO doc_chunk (id, doc_id, ordinal, text, vec) VALUES (1,1,0,?,?)",
            rusqlite::params![text, enc.encode_bits(text)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO doc_chunk_fts (rowid, text) VALUES (1, ?)",
            rusqlite::params![text],
        )
        .unwrap();

        let hits = t1(&conn, "deploy target", 800).unwrap();
        assert!(hits.iter().any(|hit| hit.kind == "doc" && hit.id == 1));
    }

    #[test]
    fn t1_expands_a_linked_doc_chunk() {
        let conn = doc_conn();
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let seed = "The deploy target is staging.";
        let neighbour = "Run the rollback procedure.";
        conn.execute(
            "INSERT INTO doc_chunk (id, doc_id, ordinal, text, vec) VALUES (1,1,0,?,?)",
            rusqlite::params![seed, enc.encode_bits(seed)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO doc_chunk (id, doc_id, ordinal, text, vec) VALUES (2,2,0,?,?)",
            rusqlite::params![neighbour, enc.encode_bits(neighbour)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO doc_chunk_fts (rowid, text) VALUES (1, ?)",
            rusqlite::params![seed],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO doc_link (src_doc_id, dst_doc_id, kind) VALUES (1,2,'link')",
            [],
        )
        .unwrap();

        let hits = t1(&conn, "deploy target", 800).unwrap();
        assert!(hits.iter().any(|hit| hit.kind == "doc" && hit.id == 2));
    }

    #[test]
    fn fts_syntax_characters_do_not_panic() {
        let conn = doc_conn();
        assert!(doc_hits(&conn, "deploy AND \"target\" * :", &[0u8; VECTOR_BYTES]).is_empty());
    }

    #[test]
    fn fts_query_keeps_non_ascii_tokens() {
        let q = fts_query("café résumé");
        assert!(q.contains("café"), "got {q}");
        assert!(q.contains("résumé"), "got {q}");
    }

    #[test]
    fn t1_skips_a_current_fact_with_no_vector() {
        let conn = seeded_conn();
        conn.execute(
            "INSERT INTO fact (id, statement) VALUES (1, 'never embedded')",
            [],
        )
        .unwrap();

        let hits = t1(&conn, "anything", 800).unwrap();
        assert!(
            hits.is_empty(),
            "an unembedded fact must be skipped, not scored at distance 0"
        );
    }
}
