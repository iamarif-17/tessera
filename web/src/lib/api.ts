import { z } from "zod";
import { EvalSchema, LabelsSchema, PredictSchema, ReviewSchema } from "./schemas";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function parse<T>(res: Response, schema: z.ZodType<T>): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : "Something went wrong. Try again.";
    throw new ApiError(res.status, detail);
  }
  return schema.parse(await res.json());
}

/** Image URLs from the API are relative (/uploads/...) for local storage, absolute for S3. */
export const assetUrl = (u: string) => (u.startsWith("http") ? u : `${API_URL}${u}`);

export async function predict(file: File | Blob, title: string) {
  const fd = new FormData();
  fd.append("image", file, file instanceof File ? file.name : "sample.jpg");
  fd.append("title", title);
  return parse(await fetch(`${API_URL}/predict`, { method: "POST", body: fd }), PredictSchema);
}

export const getLabels = async () => parse(await fetch(`${API_URL}/labels`), LabelsSchema);
export const getEval = async () => parse(await fetch(`${API_URL}/eval`, { cache: "no-store" }), EvalSchema);

// Admin calls go through the Next.js proxy so the admin key never reaches the browser.
export const getReview = async () =>
  parse(await fetch("/api/admin/review?status=pending", { cache: "no-store" }), z.array(ReviewSchema));

export const resolveReview = async (id: string, corrections: Record<string, string>) =>
  parse(
    await fetch(`/api/admin/review/${id}/resolve`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ corrections }),
    }),
    ReviewSchema,
  );
