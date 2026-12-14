"use client";

import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { PipelinePanel } from "@/components/PipelinePanel";
import { ResultCard } from "@/components/ResultCard";
import { UploadCard } from "@/components/UploadCard";
import { predict } from "@/lib/api";

export default function PredictPage() {
  const [file, setFile] = useState<File | Blob | null>(null);
  const [title, setTitle] = useState("");
  const mutation = useMutation({ mutationFn: () => predict(file!, title.trim()) });

  return (
    <>
      <main className="min-w-0 flex-1 overflow-auto px-[clamp(16px,4vw,48px)] pb-12 pt-8">
        <h1 className="font-display text-[clamp(32px,4vw,46px)] font-medium leading-tight">What is this product?</h1>
        <p className="mb-6 mt-1.5 max-w-prose text-muted">
          Add a photo and a title. Tessera returns the category and attributes, and tells you how sure it is.
        </p>

        <UploadCard
          file={file}
          title={title}
          pending={mutation.isPending}
          error={mutation.error?.message ?? null}
          onFile={(f) => { setFile(f); mutation.reset(); }}
          onTitle={setTitle}
          onSubmit={() => mutation.mutate()}
        />

        {mutation.data && <ResultCard result={mutation.data} />}
      </main>
      <PipelinePanel result={mutation.data ?? null} pending={mutation.isPending} />
    </>
  );
}
