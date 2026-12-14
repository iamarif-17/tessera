"use client";

import { useState } from "react";
import { assetUrl } from "@/lib/api";
import { HEAD_LABEL } from "@/lib/constants";
import type { ReviewItem } from "@/lib/schemas";
import { pct, tone } from "@/lib/utils";

const TEXT = { teal: "text-teal", amber: "text-amber", brick: "text-brick" } as const;

type Props = {
  item: ReviewItem;
  labels: Record<string, string[]>;
  saving: boolean;
  onResolve: (corrections: Record<string, string>) => void;
};

export function ReviewCard({ item, labels, saving, onResolve }: Props) {
  // Each uncertain head starts on the model's guess; the reviewer only changes what is wrong.
  const [picked, setPicked] = useState<Record<string, string>>(
    Object.fromEntries(item.low_confidence.map((h) => [h, item.predictions[h].label])),
  );
  const changed = Object.fromEntries(
    Object.entries(picked).filter(([h, v]) => v !== item.predictions[h].label),
  );

  return (
    <li className="grid gap-4 rounded-2xl border border-line bg-surface p-4 sm:grid-cols-[160px_1fr]">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={assetUrl(item.image_url)} alt={item.title} className="aspect-square w-full rounded-lg border border-line bg-bg object-contain" />
      <div>
        <p className="font-medium">{item.title}</p>
        <p className="mb-3 font-mono text-xs text-muted">{new Date(item.created_at).toLocaleString()}</p>

        <div className="grid gap-2.5">
          {item.low_confidence.map((h) => {
            const p = item.predictions[h];
            return (
              <div key={h} className="grid grid-cols-[84px_1fr_auto] items-center gap-3 max-sm:grid-cols-1">
                <label htmlFor={`${item.id}-${h}`} className="text-sm text-muted">{HEAD_LABEL[h] ?? h}</label>
                <select
                  id={`${item.id}-${h}`}
                  value={picked[h]}
                  onChange={(e) => setPicked({ ...picked, [h]: e.target.value })}
                  className="rounded-lg border border-line bg-bg px-2.5 py-2"
                >
                  {(labels[h] ?? [p.label]).map((l) => <option key={l}>{l}</option>)}
                </select>
                <span className={`font-mono text-xs ${TEXT[tone(p.confidence)]}`}>model: {p.label} ({pct(p.confidence)})</span>
              </div>
            );
          })}
        </div>

        <div className="mt-4 flex flex-wrap gap-2.5">
          <button
            disabled={saving}
            onClick={() => onResolve(changed)}
            className="rounded-lg bg-gold px-5 py-2 text-sm font-semibold text-[#1C1917] disabled:opacity-50"
          >
            {Object.keys(changed).length ? "Save correction" : "Mark as correct"}
          </button>
        </div>
      </div>
    </li>
  );
}
