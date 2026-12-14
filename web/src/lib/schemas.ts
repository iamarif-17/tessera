import { z } from "zod";

export const HeadSchema = z.object({
  label: z.string(),
  confidence: z.number(),
  alternatives: z.array(z.object({ label: z.string(), confidence: z.number() })),
});

export const PredictSchema = z.object({
  id: z.string(),
  model: z.string(),
  demo: z.boolean(),
  total_ms: z.number(),
  predictions: z.record(HeadSchema),
  low_confidence: z.array(z.string()),
  review_id: z.string().nullable(),
  trace: z.array(z.object({ name: z.string(), ms: z.number() })),
  similar: z.array(
    z.object({ id: z.number(), title: z.string(), category: z.string(), score: z.number(), image_url: z.string() }),
  ),
});

export const ReviewSchema = z.object({
  id: z.string(),
  created_at: z.string(),
  title: z.string(),
  image_url: z.string(),
  predictions: z.record(HeadSchema),
  low_confidence: z.array(z.string()),
  status: z.string(),
  corrections: z.record(z.string()).nullable().optional(),
});

const Metric = z.object({ accuracy: z.number(), macro_f1: z.number() });
export const ModelResultSchema = z
  .object({
    per_target: z.record(Metric),
    mean_macro_f1: z.number(),
    ece: z.record(z.number()).optional(),
    top_confusions: z.array(z.object({ true: z.string(), pred: z.string(), count: z.number() })).optional(),
    avg_latency_ms: z.number().optional(),
    avg_input_tokens: z.number().optional(),
    avg_output_tokens: z.number().optional(),
    samples: z.number().optional(),
  })
  .passthrough();

export const EvalSchema = z.object({
  available: z.boolean(),
  results: z.object({ models: z.record(ModelResultSchema), updated_at: z.string().optional() }).nullable(),
});

export const LabelsSchema = z.record(z.array(z.string()));

export type Head = z.infer<typeof HeadSchema>;
export type PredictResult = z.infer<typeof PredictSchema>;
export type ReviewItem = z.infer<typeof ReviewSchema>;
export type ModelResult = z.infer<typeof ModelResultSchema>;
