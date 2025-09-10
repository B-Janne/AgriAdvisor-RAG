-- Simple Agriculture RAG System Database Schema
-- Core functionality only for KisanVaani dataset

-- Enable foreign key constraints
PRAGMA foreign_keys = ON;

-- Main knowledge base table
CREATE TABLE knowledge_base (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Vector embeddings using sqlite-vec
CREATE VIRTUAL TABLE knowledge_vectors USING vec0(
    id INTEGER PRIMARY KEY,
    embedding FLOAT[384] -- Adjust dimension based on your embedding model
);

-- Basic sync tracking for offline/online functionality
CREATE TABLE sync_status (
    table_name TEXT PRIMARY KEY,
    last_sync_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    record_count INTEGER DEFAULT 0
);

-- Full-text search for keyword-based retrieval
CREATE VIRTUAL TABLE knowledge_fts USING fts5(
    question, answer,
    content='knowledge_base',
    content_rowid='id'
);

-- Triggers to keep FTS and vectors in sync with main table
CREATE TRIGGER knowledge_insert 
AFTER INSERT ON knowledge_base
BEGIN
    INSERT INTO knowledge_fts(rowid, question, answer) 
    VALUES (NEW.id, NEW.question, NEW.answer);
END;

CREATE TRIGGER knowledge_delete 
AFTER DELETE ON knowledge_base
BEGIN
    DELETE FROM knowledge_fts WHERE rowid = OLD.id;
    DELETE FROM knowledge_vectors WHERE rowid = OLD.id;
END;

CREATE TRIGGER knowledge_update 
AFTER UPDATE ON knowledge_base
BEGIN
    UPDATE knowledge_fts SET question = NEW.question, answer = NEW.answer 
    WHERE rowid = NEW.id;
END;

-- Initialize sync status
INSERT INTO sync_status (table_name, record_count) VALUES ('knowledge_base', 0);