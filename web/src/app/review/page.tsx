"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ReviewCard } from "@/components/ReviewCard";
import { getLabels, getReview, resolveReview } from "@/lib/api";

export default function ReviewPage() {
  const qc = useQueryClient();
  const items = useQuery({ queryKey: ["review"], queryFn: getReview });
  const labels = useQuery({ queryKey: ["labels"], queryFn: getLabels });
  const resolve = useMutation({
    mutationFn: (v: { id: string; corrections: Record<string, string> }) => resolveReview(v.id, v.corrections),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["review"] }),
  });

  return (
    <main className="min-w-0 flex-1 overflow-auto px-[clamp(16px,4vw,48px)] pb-12 pt-8">
      <h1 className="font-display text-[clamp(32px,4vw,46px)] font-medium leading-tight">Review queue</h1>
      <p className="mb-6 mt-1.5 max-w-prose text-muted">
        Predictions the model was unsure about. Fix what is wrong. Corrections are saved so they can be used in the next training run.
      </p>

      {items.isLoading && <p className="text-muted">Loading…</p>}
      {items.error && <p role="alert" className="text-brick">{items.error.message}</p>}
      {resolve.error && <p role="alert" className="mb-3 text-brick">{resolve.error.message}</p>}

      {items.data?.length === 0 && (
        <p className="rounded-xl border border-line bg-surface p-6 text-muted">
          Nothing to review. Uncertain predictions will show up here.
        </p>
      )}

      <ul className="grid gap-4">
        {items.data?.map((it) => (
          <ReviewCard
            key={it.id}
            item={it}
            labels={labels.data ?? {}}
            saving={resolve.isPending}
            onResolve={(corrections) => resolve.mutate({ id: it.id, corrections })}
          />
        ))}
      </ul>
    </main>
  );
}
