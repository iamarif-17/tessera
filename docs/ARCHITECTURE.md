# Architecture and decisions

## Flow

```
photo + title ──> FastAPI /predict
                   │
                   ├─ OpenCLIP title encoder  ─┐
                   ├─ OpenCLIP image encoder  ─┼─> fusion head (5 classification heads)
                   │                           │        │
                   │                           │        └─> temperature scaling -> calibrated confidence
                   └─ joint vector ──> pgvector (cosine) ──> similar catalog items
                   │
                   └─ any head below REVIEW_THRESHOLD ──> review_items table (+ stored image)
                                                              │
                                    Next.js /review  <───────┘  human fixes label -> saved for retraining
```

## Why these choices (and what each one costs)

**Frozen CLIP encoders + small trained heads.** Embeddings are extracted once, so training the heads takes
minutes on a laptop and ablations are cheap. Cost: no end-to-end fine-tuning, so a ceiling on accuracy for
unusual products. The next step would be LoRA on the image encoder.

**Multi-task heads from one shared trunk.** One forward pass answers category, color, gender, season and
usage. Cost: heads compete for capacity; the ablation table shows whether sharing helps or hurts.

**Four variants trained the same way** (image only, title only, concat, gated). The results page is an
ablation, so every claim about fusion is backed by a number from the same split and seed.

**Temperature scaling, then a review threshold.** Raw softmax scores are over-confident. A single scalar
per head is fit on the validation set, and expected calibration error is reported. The review threshold
only means something because the confidence is calibrated.

**Serving model is chosen on validation score, never on test.** The test set is touched once per model.

**Rare classes are dropped (fewer than 50 examples).** They cannot be learned or evaluated reliably.
Consequence: Tessera will still guess something for a very rare item. The `/review` queue and the
confidence score are the safety net, and open-set rejection is the proper fix (see roadmap).

**Uploads are stored only when a person needs to review them.** Images are re-encoded (EXIF and GPS
stripped) and given random names. Everything else is processed in memory and discarded.

**Admin key stays on the server.** The browser talks to `/api/admin/*` on the Next.js server, which adds
`X-Admin-Key`. In production the API refuses review access unless `ADMIN_API_KEY` is set.

**Demo mode is explicit.** `DEMO_MODE=true` uses keyword rules so the UI can be built without a trained
model. Every demo response carries `demo: true` and the UI says so. It never runs unless asked for.

## Known limits

- Fashion Product Images is a clean, studio-style catalog dataset. Phone photos with messy backgrounds
  will do worse. Measure this before promising anything to a customer.
- Titles in this dataset are English and fairly descriptive. Short or non-English titles weaken the title branch.
- Labels come from one retailer's taxonomy. A new customer's taxonomy needs a mapping or retraining.
- Single-process rate limiting is per instance. Use a gateway or Redis if you run several replicas.

## Roadmap (in order of value)

1. Train, fill the results table in the README, publish the live demo.
2. Claude zero-shot benchmark (`make vlm`) and a cost/latency comparison.
3. Retrain loop: export resolved review items, fine-tune heads, gate on the regression check.
4. Open-set rejection (distance to nearest training embedding) for unseen categories.
5. ONNX Runtime for the head, int8 quantization, Redis cache for repeat images.
6. LoRA on the CLIP image encoder.
