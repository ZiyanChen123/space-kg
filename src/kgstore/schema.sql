-- 知识图谱 SQLite 存储 schema（版本 1）。
--
-- 设计原则：
--   * payload 列保存知识单元的**完整原始 JSON**，保证任意历史字段无损往返；
--   * 关键检索字段单独落列并建索引，避免全表扫描与逐条 json.loads；
--   * 来源 (file, chunk_id) 配对单独建表，支持"某文件已处理""回溯原文"两类查询。
--
-- 一个 .db 文件对应一张知识图谱（与旧的 kg_global_*.json 一一对应）。

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    seq              INTEGER PRIMARY KEY,
    id               TEXT,
    name             TEXT NOT NULL DEFAULT '',
    name_key         TEXT NOT NULL DEFAULT '',
    type             TEXT NOT NULL DEFAULT '',
    normalized_name  TEXT NOT NULL DEFAULT '',
    search_text      TEXT NOT NULL DEFAULT '',
    payload          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entities_id        ON entities(id);
CREATE INDEX IF NOT EXISTS idx_entities_name_key  ON entities(name_key);
CREATE INDEX IF NOT EXISTS idx_entities_type      ON entities(type);
CREATE INDEX IF NOT EXISTS idx_entities_norm_name ON entities(normalized_name);

CREATE TABLE IF NOT EXISTS relations (
    seq          INTEGER PRIMARY KEY,
    id           TEXT,
    head         TEXT NOT NULL DEFAULT '',
    head_key     TEXT NOT NULL DEFAULT '',
    relation     TEXT NOT NULL DEFAULT '',
    relation_key TEXT NOT NULL DEFAULT '',
    tail         TEXT NOT NULL DEFAULT '',
    tail_key     TEXT NOT NULL DEFAULT '',
    head_type    TEXT NOT NULL DEFAULT '',
    tail_type    TEXT NOT NULL DEFAULT '',
    confidence   REAL,
    payload      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_relations_id       ON relations(id);
CREATE INDEX IF NOT EXISTS idx_relations_head_key ON relations(head_key);
CREATE INDEX IF NOT EXISTS idx_relations_tail_key ON relations(tail_key);
CREATE INDEX IF NOT EXISTS idx_relations_triple   ON relations(head_key, relation_key, tail_key);
CREATE INDEX IF NOT EXISTS idx_relations_rel      ON relations(relation_key);

CREATE TABLE IF NOT EXISTS hyperedges (
    seq         INTEGER PRIMARY KEY,
    id          TEXT,
    member_key  TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    confidence  REAL,
    payload     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hyperedges_id     ON hyperedges(id);
CREATE INDEX IF NOT EXISTS idx_hyperedges_member ON hyperedges(member_key);

CREATE TABLE IF NOT EXISTS hyperedge_members (
    hyperedge_seq INTEGER NOT NULL,
    entity_name   TEXT NOT NULL DEFAULT '',
    entity_key    TEXT NOT NULL DEFAULT '',
    position      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hyperedge_seq, entity_key, position),
    FOREIGN KEY (hyperedge_seq) REFERENCES hyperedges(seq) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_hyper_members_key ON hyperedge_members(entity_key);
CREATE INDEX IF NOT EXISTS idx_hyper_members_seq ON hyperedge_members(hyperedge_seq);

CREATE TABLE IF NOT EXISTS sources (
    owner_kind TEXT NOT NULL,   -- entity | binary | hyperedge
    owner_seq  INTEGER NOT NULL,
    owner_id   TEXT,
    file       TEXT NOT NULL DEFAULT '',
    chunk_id   INTEGER,
    PRIMARY KEY (owner_kind, owner_seq, file, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_sources_file  ON sources(file);
CREATE INDEX IF NOT EXISTS idx_sources_owner ON sources(owner_kind, owner_id);

CREATE TABLE IF NOT EXISTS dedup_map (
    src TEXT PRIMARY KEY,
    dst TEXT NOT NULL
);

-- KG 顶层的自定义扩展字段（除三大数组 / metadata / deduplication_map 之外）。
CREATE TABLE IF NOT EXISTS extra (
    key     TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
