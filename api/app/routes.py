from __future__ import annotations

import hmac
import io
import json
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from . import db as dbm
from .schemas import (HealthOut, PredictResponse, ResolveIn, ReviewOut, SimilarItem)

Image.MAX_IMAGE_PIXELS = 40_000_000  # reject decompression bombs
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
router = APIRouter()
_hits: dict[str, deque] = defaultdict(deque)


# ---------------------------------------------------------------- dependencies
def rate_limit(request: Request) -> None:
    limit = request.app.state.settings.rate_limit_per_min
    ip = request.client.host if request.client else "unknown"
    q, now = _hits[ip], time.monotonic()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "Too many requests. Try again in a minute.")
    q.append(now)


def require_admin(request: Request, x_admin_key: str | None = Header(default=None)) -> None:
    s = request.app.state.settings
    if s.admin_api_key is None:
        if s.env == "dev":
            return
        raise HTTPException(503, "ADMIN_API_KEY is not configured")
    if not x_admin_key or not hmac.compare_digest(x_admin_key, s.admin_api_key):
        raise HTTPException(401, "Invalid admin key")


# ---------------------------------------------------------------- helpers
def decode_image(data: bytes) -> Image.Image:
    try:
        Image.open(io.BytesIO(data)).verify()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "That file is not a readable image. Use a JPG, PNG or WebP.")
    img.thumbnail((1024, 1024))
    return img


def _review_out(request: Request, r: dbm.ReviewItem) -> ReviewOut:
    return ReviewOut(
        id=r.id, created_at=r.created_at, title=r.title,
        image_url=request.app.state.storage.url(r.image_key),
        predictions=r.predictions, low_confidence=r.low_confidence,
        status=r.status, corrections=r.corrections,
    )


# ---------------------------------------------------------------- public routes
@router.get("/health", response_model=HealthOut)
def health(request: Request):
    st = request.app.state
    return HealthOut(status="ok", demo=st.predictor.demo, model=st.predictor.model_name,
                     database=dbm.db_alive(st.engine))


@router.get("/labels")
def labels(request: Request):
    return request.app.state.predictor.labels


@router.post("/predict", response_model=PredictResponse, dependencies=[Depends(rate_limit)])
def predict(request: Request, image: UploadFile = File(...), title: str = Form(...)):
    st = request.app.state
    title = title.strip()
    if not 2 <= len(title) <= 300:
        raise HTTPException(422, "Title must be between 2 and 300 characters.")
    if image.content_type not in ALLOWED:
        raise HTTPException(415, "Upload a JPG, PNG or WebP image.")
    limit = st.settings.max_upload_mb * 1024 * 1024
    data = image.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Image is larger than {st.settings.max_upload_mb} MB.")

    pil = decode_image(data)
    t0 = time.perf_counter()
    result = st.predictor.predict(pil, title)
    low = [k for k, h in result.heads.items() if h.confidence < st.settings.review_threshold]

    review_id = None
    if low:  # store the image (re-encoded, EXIF stripped) only when a human needs to look
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=88)
        key = st.storage.save(buf.getvalue())
        review_id = uuid.uuid4().hex
        with st.sessions() as s:
            s.add(dbm.ReviewItem(
                id=review_id, image_key=key, title=title,
                predictions={k: h.model_dump() for k, h in result.heads.items()}, low_confidence=low,
            ))
            s.commit()

    similar: list[SimilarItem] = []
    if result.joint is not None:
        from tessera_ml.vectors import to_pgvector

        for r in dbm.find_similar(st.engine, to_pgvector(result.joint), st.settings.similar_k):
            similar.append(SimilarItem(id=r["id"], title=r["title"], category=r["category"],
                                       score=round(float(r["score"]), 4),
                                       image_url=f"/catalog-images/{r['image_name']}"))

    return PredictResponse(
        id=uuid.uuid4().hex, model=result.model, demo=result.demo,
        total_ms=round((time.perf_counter() - t0) * 1000, 2),
        predictions=result.heads, low_confidence=low, review_id=review_id,
        trace=result.trace, similar=similar,
    )


@router.get("/eval")
def eval_results(request: Request):
    path = request.app.state.settings.artifacts_dir / "eval" / "results.json"
    if not path.exists():
        return {"available": False, "results": None}
    return {"available": True, "results": json.loads(path.read_text())}


# ---------------------------------------------------------------- admin routes (review queue)
@router.get("/review", response_model=list[ReviewOut], dependencies=[Depends(require_admin)])
def list_review(request: Request, status: str = "pending", limit: int = 50):
    limit = max(1, min(limit, 200))
    with request.app.state.sessions() as s:
        rows = (s.query(dbm.ReviewItem).filter(dbm.ReviewItem.status == status)
                .order_by(dbm.ReviewItem.created_at.desc()).limit(limit).all())
        return [_review_out(request, r) for r in rows]


@router.post("/review/{review_id}/resolve", response_model=ReviewOut, dependencies=[Depends(require_admin)])
def resolve_review(request: Request, review_id: str, body: ResolveIn):
    st = request.app.state
    valid = st.predictor.labels
    for head, label in body.corrections.items():
        if head not in valid or label not in valid[head]:
            raise HTTPException(422, f"'{label}' is not a valid {head}.")
    with st.sessions() as s:
        item = s.get(dbm.ReviewItem, review_id)
        if item is None:
            raise HTTPException(404, "Review item not found.")
        item.status = "resolved"
        item.corrections = body.corrections
        item.resolved_at = datetime.now(timezone.utc)
        s.commit()
        return _review_out(request, item)
