import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def png_bytes(size=(80, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (30, 40, 90)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    s = Settings(demo_mode=True, database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up",
                 env="dev", rate_limit_per_min=1000)
    with TestClient(create_app(s)) as c:
        yield c


def post(client, title="Slim fit cotton tee navy men", data=None, ctype="image/png"):
    return client.post("/predict", data={"title": title},
                       files={"image": ("x.png", data if data is not None else png_bytes(), ctype)})


def test_health_reports_demo(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["demo"] is True and body["database"] is True


def test_predict_returns_all_heads_and_trace(client):
    r = post(client)
    assert r.status_code == 200
    body = r.json()
    assert set(body["predictions"]) == {"category", "color", "gender", "season", "usage"}
    assert body["predictions"]["category"]["label"] == "Tshirts"
    assert [t["name"] for t in body["trace"]] == ["Title model", "Image model", "Fusion", "Calibration"]
    assert body["demo"] is True


def test_rejects_non_image_and_wrong_type(client):
    assert post(client, data=b"not an image").status_code == 422
    assert post(client, ctype="application/pdf").status_code == 415


def test_rejects_oversized_upload(tmp_path):
    s = Settings(demo_mode=True, database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up",
                 max_upload_mb=1, rate_limit_per_min=1000)
    with TestClient(create_app(s)) as c:
        assert post(c, data=b"0" * (1024 * 1024 + 10)).status_code == 413


def test_rejects_bad_title(client):
    assert post(client, title="a").status_code == 422


def test_low_confidence_goes_to_review_and_can_be_resolved(tmp_path):
    s = Settings(demo_mode=True, database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up",
                 review_threshold=1.01, rate_limit_per_min=1000)  # everything is "uncertain"
    with TestClient(create_app(s)) as c:
        body = post(c).json()
        assert body["review_id"] and body["low_confidence"]
        items = c.get("/review").json()
        assert len(items) == 1 and items[0]["id"] == body["review_id"]
        assert c.get(items[0]["image_url"]).status_code == 200
        r = c.post(f"/review/{body['review_id']}/resolve", json={"corrections": {"season": "Winter"}})
        assert r.status_code == 200 and r.json()["corrections"] == {"season": "Winter"}
        assert c.get("/review").json() == []


def test_resolve_rejects_unknown_label_and_missing_item(tmp_path):
    s = Settings(demo_mode=True, database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up",
                 review_threshold=1.01, rate_limit_per_min=1000)
    with TestClient(create_app(s)) as c:
        rid = post(c).json()["review_id"]
        assert c.post(f"/review/{rid}/resolve", json={"corrections": {"season": "Monsoon"}}).status_code == 422
        assert c.post("/review/nope/resolve", json={"corrections": {}}).status_code == 404


def test_review_requires_key_in_prod(tmp_path):
    s = Settings(demo_mode=True, env="prod", admin_api_key="secret", database_url=f"sqlite:///{tmp_path}/t.db",
                 uploads_dir=tmp_path / "up")
    with TestClient(create_app(s)) as c:
        assert c.get("/review").status_code == 401
        assert c.get("/review", headers={"X-Admin-Key": "wrong"}).status_code == 401
        assert c.get("/review", headers={"X-Admin-Key": "secret"}).status_code == 200
        assert c.get("/docs").status_code == 404  # docs hidden in prod


def test_prod_without_admin_key_is_locked(tmp_path):
    s = Settings(demo_mode=True, env="prod", database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up")
    with TestClient(create_app(s)) as c:
        assert c.get("/review").status_code == 503


def test_rate_limit(tmp_path):
    s = Settings(demo_mode=True, database_url=f"sqlite:///{tmp_path}/t.db", uploads_dir=tmp_path / "up",
                 rate_limit_per_min=2)
    from app import routes
    routes._hits.clear()
    with TestClient(create_app(s)) as c:
        codes = [post(c).status_code for _ in range(3)]
        assert codes == [200, 200, 429]


def test_eval_empty_state(client):
    assert client.get("/eval").json() == {"available": False, "results": None}
