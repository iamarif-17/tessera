# Plain venv + pip works everywhere. (uv is fine in PyCharm; not used here on purpose.)
PY ?= python

.PHONY: setup-ml data embed train baselines vlm eval index gate test-ml test-api test-web up demo

setup-ml:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -e "ml[train,dev]" -e "api[dev]"

data:      ## build clean splits + label maps from Kaggle files in data/
	$(PY) -m tessera_ml.data

embed:     ## extract frozen CLIP embeddings (GPU recommended, Colab works)
	$(PY) -m tessera_ml.embed

baselines: ## TF-IDF title baseline
	$(PY) -m tessera_ml.text_baseline

train:     ## image-only, title-only, concat and gated fusion, with calibration
	$(PY) -m tessera_ml.train

vlm:       ## Claude zero-shot benchmark on a test sample
	$(PY) -m tessera_ml.vlm_baseline --n 300

index:     ## load catalog embeddings into Postgres/pgvector
	$(PY) -m tessera_ml.index_catalog

gate:      ## fail if best model regressed vs ml/baseline_metrics.json
	$(PY) -m tessera_ml.regression_gate

eval: baselines train gate

test-ml:
	cd ml && $(PY) -m pytest -q

test-api:
	cd api && $(PY) -m pytest -q

test-web:
	cd web && npm run lint && npx tsc --noEmit

up:
	docker compose up --build

demo:      ## API in demo mode (no model needed) + web, without Docker
	cd api && DEMO_MODE=true uvicorn app.main:app --reload --port 8000 & cd web && npm run dev
