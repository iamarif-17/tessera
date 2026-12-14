from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, String, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ReviewItem(Base):
    """A prediction a human should check before it is trusted."""

    __tablename__ = "review_items"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    image_key: Mapped[str] = mapped_column(String(300))
    title: Mapped[str] = mapped_column(String(300))
    predictions: Mapped[dict] = mapped_column(JSON)
    low_confidence: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    corrections: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)  # survives idle disconnects


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


def db_alive(engine: Engine) -> bool:
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def find_similar(engine: Engine, vector: str, k: int) -> list[dict]:
    """Nearest catalog items by cosine distance. Empty list when pgvector is not available."""
    if engine.dialect.name != "postgresql":
        return []
    sql = text(
        """
        SELECT id, title, category, image_name,
               1 - (embedding <=> CAST(:q AS vector)) AS score
        FROM catalog_items
        ORDER BY embedding <=> CAST(:q AS vector)
        LIMIT :k
        """
    )
    try:
        with engine.connect() as c:
            rows = c.execute(sql, {"q": vector, "k": k}).mappings().all()
        return [dict(r) for r in rows]
    except Exception:
        return []
