-- Runs once when the Postgres container is first created.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS catalog_items (
    id          BIGINT PRIMARY KEY,
    title       TEXT        NOT NULL,
    image_name  TEXT        NOT NULL,
    category    TEXT        NOT NULL,
    embedding   vector(512) NOT NULL
);

CREATE INDEX IF NOT EXISTS catalog_items_embedding_idx
    ON catalog_items USING hnsw (embedding vector_cosine_ops);
