"""Load joint (image + title) embeddings of the catalog into Postgres/pgvector.

Run after `make embed` and after `docker compose up db` (db/init.sql creates the table):
    DATABASE_URL=postgresql://tessera:tessera@localhost:5432/tessera python -m tessera_ml.index_catalog
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psycopg

from .config import ARTIFACTS
from .data import load_items
from .vectors import joint_embedding, to_pgvector

SQL = """
INSERT INTO catalog_items (id, title, image_name, category, embedding)
VALUES (%s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE SET
  title = EXCLUDED.title, image_name = EXCLUDED.image_name,
  category = EXCLUDED.category, embedding = EXCLUDED.embedding
"""


def main() -> None:
    url = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")
    df, _ = load_items()
    emb = ARTIFACTS / "embeddings"
    joint = joint_embedding(np.load(emb / "img.npy"), np.load(emb / "txt.npy"))
    rows = [
        (int(r.id), r.title, Path(r.image_path).name, r.category, to_pgvector(joint[i]))
        for i, r in enumerate(df.itertuples(index=False))
    ]
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        for s in range(0, len(rows), 1000):
            cur.executemany(SQL, rows[s : s + 1000])
        conn.commit()
    print(f"indexed {len(rows):,} catalog items")


if __name__ == "__main__":
    main()
