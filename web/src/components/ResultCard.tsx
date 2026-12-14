import { HEADS, HEAD_LABEL } from "@/lib/constants";
import { assetUrl } from "@/lib/api";
import type { PredictResult } from "@/lib/schemas";
import { pct } from "@/lib/utils";
import { ConfidenceBar } from "./ConfidenceBar";

export function ResultCard({ result }: { result: PredictResult }) {
  const cat = result.predictions.category;
  const attrs = HEADS.filter((h) => h !== "category" && result.predictions[h]);
  const uncertain = result.low_confidence.map((h) => HEAD_LABEL[h] ?? h);

  return (
    <section aria-live="polite" className="mt-6 rounded-2xl border border-line bg-surface p-6">
      {result.demo && (
        <p className="mb-4 rounded-lg border border-amber/50 bg-amber/10 px-3 py-2 text-sm">
          Demo mode: these results come from simple keyword rules, not a trained model.
        </p>
      )}

      <h2 className="font-display text-4xl font-semibold">
        {cat.label}
        <span className="ml-3 font-sans text-sm font-normal text-muted">{pct(cat.confidence)} sure</span>
      </h2>
      {cat.alternatives.length > 0 && (
        <p className="mt-1 text-sm text-muted">
          Also considered: {cat.alternatives.map((a) => `${a.label} (${pct(a.confidence)})`).join(", ")}
        </p>
      )}

      <dl className="mt-5 grid gap-4">
        {attrs.map((h) => {
          const p = result.predictions[h];
          return (
            <div key={h} className="grid grid-cols-[84px_1fr_48px] items-center gap-3 max-sm:grid-cols-[70px_1fr_44px]">
              <dt className="text-sm text-muted">{HEAD_LABEL[h]}</dt>
              <dd>
                <span className="font-medium">{p.label}</span>
                <ConfidenceBar value={p.confidence} />
              </dd>
              <span className="text-right font-mono text-sm">{pct(p.confidence)}</span>
            </div>
          );
        })}
      </dl>

      <div
        className={`mt-6 rounded-xl border px-4 py-3 text-sm ${
          result.review_id ? "border-terra/40 bg-terra/10" : "border-teal/40 bg-teal/10"
        }`}
      >
        {result.review_id
          ? `${uncertain.join(", ")} ${uncertain.length > 1 ? "were" : "was"} uncertain, so this was sent to the review queue for a person to check.`
          : "Every attribute is above the confidence threshold. No review needed."}
      </div>

      {result.similar.length > 0 && (
        <div className="mt-7">
          <h3 className="mb-2.5 text-sm font-semibold">Similar items in the catalog</h3>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {result.similar.map((s) => (
              <li key={s.id} className="overflow-hidden rounded-lg border border-line bg-bg">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={assetUrl(s.image_url)} alt={s.title} className="aspect-square w-full object-contain" loading="lazy" />
                <p className="truncate px-2 pt-1.5 text-xs">{s.title}</p>
                <p className="px-2 pb-1.5 font-mono text-[11px] text-muted">{s.score.toFixed(2)} match</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
