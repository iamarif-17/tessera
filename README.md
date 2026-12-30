# Tessera

Upload a product photo and a title. Tessera returns the **category** and four **attributes** (color, gender,
season, usage), says how sure it is for each one, and sends the uncertain ones to a human review queue.

It is built as a small product, not a notebook: a trained multimodal model, a typed API, a web app, a review
loop, and an evaluation page that shows the real numbers.

![Tessera predicting a navy shirt, with similar catalog items](docs/demo.png)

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
model, and the UI says so on every result. This is also what you get if you run the stack without the trained
artifacts.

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

I trained this on a free Colab T4 (about 15 minutes end to end). Set the Colab runtime to GPU before you start:
`make embed` silently falls back to CPU if there is no GPU, and then it takes hours instead of minutes.

Then run the full stack with real predictions and similar-item search:

```bash
cp .env.example .env     # set DEMO_MODE=false and a real ADMIN_API_KEY
docker compose up --build
make index               # loads catalog embeddings into pgvector (set DATABASE_URL to localhost:5432)
```

For similar items to show thumbnails, put the dataset photos in `data/images/` (the compose file mounts that folder).

## Results

Scores are macro-F1 on the held-out test set (6,409 items). Data: 42,726 products, split 29,908 train / 6,409 val / 6,409 test.

| Model | Category | Color | Gender | Season | Usage | Mean macro-F1 |
|---|---|---|---|---|---|---|
| Title only (TF-IDF) | 0.951 | 0.887 | 0.990 | 0.831 | 0.723 | 0.877 |
| Title only (CLIP) | 0.950 | 0.881 | 0.982 | 0.850 | 0.729 | 0.879 |
| Image only (CLIP) | 0.855 | 0.484 | 0.859 | 0.798 | 0.699 | 0.739 |
| Image + title (concat) | 0.954 | 0.881 | 0.978 | 0.874 | 0.778 | **0.893** |
| Image + title (gated) | 0.953 | 0.881 | 0.981 | 0.868 | 0.744 | 0.886 |

What I found:

- Fusion beats either input alone, but only by about 1.5 points. A plain TF-IDF baseline is already strong.
- Concat and gated are close enough that I would not call a winner. The API serves the gated model, which scored best on validation.
- The title does most of the work. When the title and the photo disagree, the title usually wins.
- Image-only is weakest on color (0.484). Navy, black and blue look alike in photos.
- Usage is the weakest target overall. Accuracy is about 95%, but macro-F1 is 0.72 to 0.78, which means the rare classes fail.

Not measured yet: the Claude zero-shot row, and calibration error before and after temperature scaling.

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
  `ADMIN_PASSWORD` to also put basic auth in front of `/review` (user name: `admin`).
- Rate limiting is in-memory per API instance. Put a gateway in front if you scale out.
- `torch.load` uses `weights_only=True`.

## What has and has not been tested

**Run end to end:** training on the Kaggle data (Colab T4), the API and web app serving the trained model,
the Docker Compose stack (database, API, web), and pgvector similar-item search.

Unit tests for the ML code and the API are in the repo (`make test-ml`, `make test-api`).

**Not run:** S3 storage and the Claude zero-shot benchmark.

## Project layout

```
tessera/
├── ml/            tessera_ml/ (data, embed, fusion, train, calibrate, evaluate, vlm_baseline, ...), tests/
├── api/           app/ (main, routes, inference, db, storage, schemas, config), tests/
├── web/           src/app (pages), src/components, src/lib (api client, zod schemas), public/samples
├── db/            init.sql (pgvector table + HNSW index)
├── docs/          ARCHITECTURE.md (decisions, trade-offs, limits, roadmap), demo.png
├── scripts/       download_data.sh
├── Makefile  docker-compose.yml  .env.example  .github/workflows/ci.yml
```

## Branding

The logo is a placeholder in `web/src/components/Logo.tsx`. Replace the SVG there; the sidebar picks it up.
Colors and fonts live in `web/tailwind.config.ts` and `web/src/app/globals.css`.

## Experiment tracking
Training curves on Weights & Biases:
- [Original titles](https://forge.coreweave.com/wandb/iamarif-17/tessera-original)
- [Masked titles](https://forge.coreweave.com/wandb/iamarif-17/tessera-masked)
