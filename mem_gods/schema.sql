-- mem_gods schema, version 1.
-- Verbatim from docs/superpowers/specs/2026-12-05-mem-gods-design.md §5.6,
-- with IF NOT EXISTS added so open is idempotent.

CREATE TABLE IF NOT EXISTS episode (
  id          INTEGER PRIMARY KEY,
  scope       TEXT    NOT NULL,
  session     TEXT    NOT NULL,
  created_at  INTEGER NOT NULL,          -- unix ms, also the rowid ordering
  role        TEXT,
  kind        TEXT,                      -- turn | tool | precompact
  raw         TEXT    NOT NULL,          -- immutable
  enc_ver     INTEGER NOT NULL,
  deleted_at  INTEGER,
  consumed_at INTEGER                 -- NULL until the extractor read it
);
CREATE INDEX IF NOT EXISTS episode_time ON episode(scope, created_at);
-- The partial index over consumed_at is created in db._migrate, after the
-- column is guaranteed to exist on databases built by older versions.

CREATE TABLE IF NOT EXISTS fact (
  id          INTEGER PRIMARY KEY,
  episode_id  INTEGER REFERENCES episode(id),
  statement   TEXT    NOT NULL,          -- distilled, retrievable
  subject     TEXT,
  predicate   TEXT,
  object      TEXT,
  kind        TEXT    NOT NULL DEFAULT 'fact',
  salience    REAL,
  utility     REAL    NOT NULL DEFAULT 0,
  valid_from  INTEGER NOT NULL,          -- when it became true
  valid_to    INTEGER,                   -- NULL = still true
  tx_from     INTEGER NOT NULL,          -- when we started believing it
  tx_to       INTEGER,                   -- NULL = current belief
  contradicts INTEGER,                   -- fact id this one conflicts with
  superseded_by INTEGER,                 -- fact id that replaced this belief
  enc_ver     INTEGER NOT NULL,
  vec         BLOB                        -- 128-byte hypervector (rebuildable cache)
);
CREATE INDEX IF NOT EXISTS fact_by_time ON fact(valid_to, tx_to);
CREATE INDEX IF NOT EXISTS fact_entity ON fact(subject, predicate);
-- Makes "do we already believe this statement?" a point lookup, so the
-- extractor can skip a fact it has seen before instead of storing it twice.
CREATE INDEX IF NOT EXISTS idx_fact_statement ON fact(statement)
  WHERE tx_to IS NULL;

CREATE TABLE IF NOT EXISTS skill (
  id               INTEGER PRIMARY KEY,
  name             TEXT NOT NULL,
  body             TEXT NOT NULL,        -- procedure only, no answer
  pattern          TEXT,                 -- 'operator' | 'procedure' | ...
  trigger_keys     TEXT NOT NULL,        -- JSON array; source of the hypervector
  confidence_floor REAL NOT NULL DEFAULT 0.60,
  version          INTEGER NOT NULL,
  retired_at       INTEGER
);

CREATE TABLE IF NOT EXISTS task (
  id         INTEGER PRIMARY KEY,
  scope      TEXT NOT NULL,
  title      TEXT NOT NULL,
  body       TEXT,
  status     TEXT NOT NULL DEFAULT 'open',   -- open | done | archived
  priority   INTEGER,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_state (
  scope      TEXT NOT NULL,
  section    TEXT NOT NULL,              -- identity|instruction|preference|goal|decision|note
  key        TEXT NOT NULL DEFAULT '',
  body       TEXT,
  priority   INTEGER,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (scope, section, key)
);

CREATE TABLE IF NOT EXISTS tension (
  id         INTEGER PRIMARY KEY,
  scope      TEXT NOT NULL,
  fact_a     INTEGER NOT NULL,           -- existing belief
  fact_b     INTEGER NOT NULL,           -- candidate challenge
  confidence REAL NOT NULL,              -- extractor's contradiction score
  status     TEXT NOT NULL DEFAULT 'open',  -- open | merged | dismissed
  created_at INTEGER NOT NULL,
  resolved_at INTEGER
);

-- Current belief: exactly the rows no later observation has retired.
CREATE VIEW IF NOT EXISTS fact_current AS
  SELECT * FROM fact WHERE tx_to IS NULL;

-- Lets the live-only read find current beliefs without scanning the whole
-- (history-heavy) table, so recall stays O(live) rather than O(total).
CREATE INDEX IF NOT EXISTS idx_fact_live ON fact(id) WHERE tx_to IS NULL;

-- Makes "does any fact still lack its vector?" a cheap probe, so the hook can
-- heal older scopes on its own instead of scanning the whole table each time.
CREATE INDEX IF NOT EXISTS idx_fact_missing_vec ON fact(id) WHERE vec IS NULL;

CREATE TABLE IF NOT EXISTS job (
  id         INTEGER PRIMARY KEY,
  kind       TEXT NOT NULL,              -- extract | embed | supersede | reembed
  payload    TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  attempts   INTEGER NOT NULL DEFAULT 0,
  done_at    INTEGER
);
-- Makes "is any extract work still pending?" a cheap lookup on session start.
CREATE INDEX IF NOT EXISTS idx_job_pending ON job(created_at)
  WHERE done_at IS NULL;

-- How far the extractor has consumed each transcript.
CREATE TABLE IF NOT EXISTS cursor (
  path       TEXT PRIMARY KEY,
  offset     INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

-- Idempotent import: one row per cartridge entry already materialised.
CREATE TABLE IF NOT EXISTS imported (
  mem_id      TEXT PRIMARY KEY,
  table_name  TEXT    NOT NULL,
  row_id      INTEGER NOT NULL,
  imported_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS delivery (
  turn_id             TEXT    NOT NULL,  -- session-qualified turn, e.g. 's1:3'
  tier                TEXT NOT NULL,     -- T0 | T1 | T2
  item_kind           TEXT NOT NULL,
  item_id             INTEGER NOT NULL,
  rank                INTEGER,
  tokens              INTEGER,
  utility_at_delivery REAL,
  created_at          INTEGER            -- unix ms, for retention
);

-- Small key/value store for maintenance bookkeeping (last prune, etc.).
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- Documents are source files (markdown/plain text) discovered at SessionStart.
-- The row is a cache of the file's identity so unchanged files are skipped.
CREATE TABLE IF NOT EXISTS doc (
  id           INTEGER PRIMARY KEY,
  scope        TEXT    NOT NULL,
  path         TEXT    NOT NULL,          -- absolute path at ingest time
  title        TEXT,
  mtime_ns     INTEGER,
  size_bytes   INTEGER,
  content_hash TEXT,
  updated_at   INTEGER NOT NULL,
  UNIQUE(scope, path)
);
CREATE INDEX IF NOT EXISTS doc_by_scope ON doc(scope);

-- ~400-token chunks; vec is the same 128-byte hypervector used for facts.
CREATE TABLE IF NOT EXISTS doc_chunk (
  id          INTEGER PRIMARY KEY,
  doc_id      INTEGER NOT NULL REFERENCES doc(id) ON DELETE CASCADE,
  ordinal     INTEGER NOT NULL,
  text        TEXT    NOT NULL,
  token_count INTEGER NOT NULL,
  vec         BLOB,
  UNIQUE(doc_id, ordinal)
);
CREATE INDEX IF NOT EXISTS doc_chunk_by_doc ON doc_chunk(doc_id);
CREATE INDEX IF NOT EXISTS idx_doc_chunk_missing_vec ON doc_chunk(id)
  WHERE vec IS NULL;

-- Derived [[wikilink]] / markdown-link edges between ingested documents.
CREATE TABLE IF NOT EXISTS doc_link (
  src_doc_id INTEGER NOT NULL REFERENCES doc(id) ON DELETE CASCADE,
  dst_doc_id INTEGER NOT NULL REFERENCES doc(id) ON DELETE CASCADE,
  kind       TEXT    NOT NULL DEFAULT 'link',
  PRIMARY KEY (src_doc_id, dst_doc_id, kind)
);
CREATE INDEX IF NOT EXISTS doc_link_by_dst ON doc_link(dst_doc_id);

-- Keyword narrowing over chunk text before the vector rerank.
CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunk_fts USING fts5(
  text,
  content='doc_chunk',
  content_rowid='id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS doc_chunk_ai AFTER INSERT ON doc_chunk BEGIN
  INSERT INTO doc_chunk_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS doc_chunk_ad AFTER DELETE ON doc_chunk BEGIN
  INSERT INTO doc_chunk_fts(doc_chunk_fts, rowid, text)
    VALUES('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS doc_chunk_au AFTER UPDATE ON doc_chunk BEGIN
  INSERT INTO doc_chunk_fts(doc_chunk_fts, rowid, text)
    VALUES('delete', old.id, old.text);
  INSERT INTO doc_chunk_fts(rowid, text) VALUES (new.id, new.text);
END;
