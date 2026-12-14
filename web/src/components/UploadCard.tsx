"use client";

import { useEffect, useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";
import { SAMPLES } from "@/lib/constants";

type Props = {
  file: File | Blob | null;
  title: string;
  pending: boolean;
  error: string | null;
  onFile: (f: File | Blob) => void;
  onTitle: (t: string) => void;
  onSubmit: () => void;
};

export function UploadCard({ file, title, pending, error, onFile, onTitle, onSubmit }: Props) {
  const preview = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const [available, setAvailable] = useState<typeof SAMPLES>([]);
  useEffect(() => {
    // Only offer sample chips whose image actually exists in /public/samples.
    Promise.all(SAMPLES.map((s) => fetch(s.file, { method: "HEAD" }).then((r) => (r.ok ? s : null)).catch(() => null))).then(
      (r) => setAvailable(r.filter((x): x is (typeof SAMPLES)[number] => x !== null)),
    );
  }, []);

  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    accept: { "image/jpeg": [], "image/png": [], "image/webp": [] },
    maxSize: 5 * 1024 * 1024,
    multiple: false,
    onDrop: (files) => files[0] && onFile(files[0]),
  });

  async function chooseSample(s: (typeof SAMPLES)[number]) {
    const blob = await (await fetch(s.file)).blob();
    onFile(blob);
    onTitle(s.title);
  }

  const canSubmit = !!file && title.trim().length >= 2 && !pending;

  return (
    <section aria-label="Upload" className="rounded-2xl border border-dashed border-gold bg-surface p-5">
      <div className="grid gap-5 sm:grid-cols-[170px_1fr]">
        <div
          {...getRootProps()}
          className={`grid aspect-square cursor-pointer place-items-center overflow-hidden rounded-xl border bg-bg text-center text-sm text-muted ${
            isDragActive ? "border-gold" : "border-line"
          }`}
        >
          <input {...getInputProps()} aria-label="Product photo" />
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={preview} alt="Selected product" className="h-full w-full object-contain" />
          ) : (
            <span className="px-3">Drop a photo here, or click to choose one</span>
          )}
        </div>

        <div>
          <label htmlFor="title" className="mb-1.5 block text-sm text-muted">Product title</label>
          <input
            id="title"
            value={title}
            maxLength={300}
            onChange={(e) => onTitle(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && canSubmit && onSubmit()}
            placeholder="e.g. Slim fit cotton crew neck t-shirt, navy"
            className="w-full rounded-lg border border-line bg-bg px-3 py-2.5"
          />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button
              onClick={onSubmit}
              disabled={!canSubmit}
              className="rounded-lg bg-gold px-6 py-2.5 font-semibold text-[#1C1917] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {pending ? "Predicting…" : "Predict"}
            </button>
            <span className="text-sm text-muted">JPG, PNG or WebP, up to 5 MB</span>
          </div>

          {(error || fileRejections.length > 0) && (
            <p role="alert" className="mt-3 text-sm text-brick">
              {error ?? "That file can’t be used. Choose a JPG, PNG or WebP under 5 MB."}
            </p>
          )}

          {available.length > 0 && (
            <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="Sample products">
              <span className="self-center text-sm text-muted">Try a sample:</span>
              {available.map((s) => (
                <button key={s.name} onClick={() => chooseSample(s)} className="rounded-full border border-line bg-bg px-3 py-1 text-sm hover:border-gold">
                  {s.name}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
