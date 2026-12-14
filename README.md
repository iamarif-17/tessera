# Tessera

Upload a product photo and a title. Tessera returns the **category** and four **attributes** (color, gender,
season, usage), says how sure it is for each one, and sends the uncertain ones to a human review queue.

It is built as a small product, not a notebook: a trained multimodal model, a typed API, a web app, a review
loop, and an evaluation page that shows the real numbers.

## What is in the box

| Part | Folder | What it does |
|---|---|---|
| ML pipeline | `ml/` | Data prep, CLIP embeddings, TF-IDF baseline, four fusion variants, calibration, Claude benchmark, ONNX export, CI regression gate |
| API | `api/` | FastAPI: `/predict`, `/labels`, `/eval`, `/review`, with validation, rate limiting and an admin key |
| Web | `web/` | Next.js 15 + TypeScript + Tailwind: Predict, Review queue, Eval results |
| Database | `db/` | Postgres + pgvector (similar items), review table |
| Ops | `docker-compose.yml`, `.github/workflows/ci.yml` | One-command run, CI |

## Try it in five minutes (demo mode, no model needed)

Demo mode uses simple keyword rules so you can see and click through the whole product. It is **not** a trained
model, and the UI says so on every result.

```bash
# terminal 1: API
cd api
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
DEMO_MODE=true REVIEW_THRESHOLD=0.99 uvicorn app.main:app --reload --port 8000

# terminal 2: web
cd web
cp .env.example .env.local
npm install
npm run dev                                              # http://localhost:3000
```

`REVIEW_THRESHOLD=0.99` makes almost everything land in the review queue, so you can try that page too.
Drop three photos named `tee.jpg`, `dress.jpg`, `shoes.jpg` into `web/public/samples/` to get the "Try a sample" chips.

## Train the real model

1. **Get the data.** `scripts/download_data.sh` (needs the Kaggle CLI) puts `styles.csv` and `images/` in `data/`.
   Check the dataset's license before using it commercially. A real product would train on the customer's own catalog.
2. **Install ML deps** (a GPU, or free Colab, makes step 4 about ten times faster):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e "ml[train,dev]" -e "api[dev]"
   ```
3. **Prepare and embed:** `make data` then `make embed`
4. **Baselines and training:** `make baselines` then `make train`
   (trains image-only, title-only, concat and gated, calibrates each, and records the serving model on validation score)
5. **Optional:** `make vlm` (Claude zero-shot on 300 test items, needs `ANTHROPIC_API_KEY`)
6. **Look at the numbers:** run the app and open **Eval results**, or read `artifacts/eval/results.json`.

Then run the full stack with real predictions and similar-item search:

```bash
cp .env.example .env     # set DEMO_MODE=false and a real ADMIN_API_KEY
docker compose up --build
make index               # loads catalog embeddings into pgvector (set DATABASE_URL to localhost:5432)
```

## Results

Fill this in from the Eval results page after training. Do not publish numbers you have not measured.

| Model | Category | Color | Gender | Season | Usage | Mean macro-F1 |
|---|---|---|---|---|---|---|
| Title only (TF-IDF) | | | | | | |
| Title only (CLIP) | | | | | | |
| Image only (CLIP) | | | | | | |
| Image + title (concat) | | | | | | |
| Image + title (gated) | | | | | | |
| Claude, zero-shot (300 items) | | | | | | |

Also report calibration error before and after temperature scaling, and the top category confusions.

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/predict` | multipart: `image` (JPG/PNG/WebP, 5 MB max), `title`. Returns predictions, confidence, per-stage timings, similar items, and a `review_id` when any head is uncertain |
| GET | `/labels` | allowed label values per head |
| GET | `/eval` | contents of `artifacts/eval/results.json` |
| GET | `/review` | pending items (admin key) |
| POST | `/review/{id}/resolve` | `{"corrections": {"season": "Winter"}}` (admin key) |
| GET | `/health` | status, model name, demo flag, database |

Interactive docs are at `/docs` when `ENV=dev` and are switched off in production.

## Security and privacy notes

- Uploads are validated (type, size, decodable, pixel limit), re-encoded, and have EXIF stripped.
- Images are stored only for items that go to review, under random names.
- The review queue needs `ADMIN_API_KEY`; the browser never sees it (Next.js proxies the calls). Set
  `ADMIN_PASSWORD` to also put basic auth in front of `/review`.
- Rate limiting is in-memory per API instance. Put a gateway in front if you scale out.
- `torch.load` uses `weights_only=True`.

## What has and has not been tested

Tested while building this: ML unit tests (data splits, rare-class filter, calibration, vectors), 11 API tests
(validation, oversize and wrong-type uploads, review flow, admin auth, rate limit, prod lockdown), web lint,
type-check and production build, and an end-to-end run of the API and web server together in demo mode.

**Not run yet, because it needs your data, GPU or accounts:** training on the Kaggle data, the PyTorch fusion
tests (they skip without torch), the Docker images, pgvector similarity queries, S3 storage, and the Claude
benchmark. The code for each is written, but expect to fix small things the first time you run them.

## Project layout

```
tessera/
├── ml/            tessera_ml/ (data, embed, fusion, train, calibrate, evaluate, vlm_baseline, ...), tests/
├── api/           app/ (main, routes, inference, db, storage, schemas, config), tests/
├── web/           src/app (pages), src/components, src/lib (api client, zod schemas), public/samples
├── db/            init.sql (pgvector table + HNSW index)
├── docs/          ARCHITECTURE.md (decisions, trade-offs, limits, roadmap)
├── scripts/       download_data.sh
├── Makefile  docker-compose.yml  .env.example  .github/workflows/ci.yml
```

## Branding

The logo is a placeholder in `web/src/components/Logo.tsx`. Replace the SVG there; the sidebar picks it up.
Colors and fonts live in `web/tailwind.config.ts` and `web/src/app/globals.css`.
