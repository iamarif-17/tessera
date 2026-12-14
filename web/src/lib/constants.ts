export const HEADS = ["category", "color", "gender", "season", "usage"] as const;

export const HEAD_LABEL: Record<string, string> = {
  category: "Category",
  color: "Color",
  gender: "Gender",
  season: "Season",
  usage: "Usage",
};

// Confidence bands. Keep in sync with REVIEW_THRESHOLD on the API (0.6).
export const HIGH = 0.85;
export const LOW = 0.6;

export const MODEL_LABEL: Record<string, string> = {
  text_tfidf: "Title only (TF-IDF)",
  clip_text: "Title only (CLIP)",
  clip_image: "Image only (CLIP)",
  fusion_concat: "Image + title (concat)",
  fusion_gated: "Image + title (gated)",
  claude_zero_shot: "Claude, zero-shot",
};

export const MODEL_ORDER = ["text_tfidf", "clip_text", "clip_image", "fusion_concat", "fusion_gated", "claude_zero_shot"];

export const SAMPLES = [
  { name: "Navy tee", file: "/samples/tee.jpg", title: "Slim fit cotton crew neck t-shirt, navy" },
  { name: "Floral dress", file: "/samples/dress.jpg", title: "Floral print midi dress with ruffle hem" },
  { name: "White sneakers", file: "/samples/shoes.jpg", title: "White lightweight running shoes" },
];
