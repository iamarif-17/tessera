"use client";

import { useQuery } from "@tanstack/react-query";
import { getEval } from "@/lib/api";
import { HEADS, HEAD_LABEL, MODEL_LABEL, MODEL_ORDER } from "@/lib/constants";
import { ms } from "@/lib/utils";

export default function EvalPage() {
  const q = useQuery({ queryKey: ["eval"], queryFn: getEval });
  const models = q.data?.results?.models ?? {};
  const names = MODEL_ORDER.filter((m) => models[m]);
  const best = names.reduce<string | null>((a, m) => (!a || models[m].mean_macro_f1 > models[a].mean_macro_f1 ? m : a), null);
  const fused = names.filter((n) => n.startsWith("fusion_")).sort((a, b) => models[b].mean_macro_f1 - models[a].mean_macro_f1)[0];
  const claude = models["claude_zero_shot"];

  return (
    <main className="min-w-0 flex-1 overflow-auto px-[clamp(16px,4vw,48px)] pb-12 pt-8">
      <h1 className="font-display text-[clamp(32px,4vw,46px)] font-medium leading-tight">Eval results</h1>
      <p className="mb-6 mt-1.5 max-w-prose text-muted">
        Macro-F1 on the held-out test set, per attribute. Macro-F1 weights every class equally, so rare items count as much as common ones.
      </p>

      {q.isLoading && <p className="text-muted">Loading…</p>}
      {q.error && <p role="alert" className="text-brick">{q.error.message}</p>}

      {q.data && !q.data.available && (
        <div className="rounded-xl border border-line bg-surface p-6">
          <p className="font-medium">No results yet.</p>
          <p className="mt-1 text-muted">Train the models to fill this page. From the repo root:</p>
          <pre className="mt-3 overflow-x-auto rounded-lg bg-bg p-3 font-mono text-sm">make data embed baselines train</pre>
        </div>
      )}

      {names.length > 0 && (
        <>
          <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead className="text-muted">
                <tr className="border-b border-line">
                  <th className="px-4 py-3 font-medium">Model</th>
                  {HEADS.map((h) => <th key={h} className="px-3 py-3 font-medium">{HEAD_LABEL[h]}</th>)}
                  <th className="px-4 py-3 font-medium">Mean</th>
                </tr>
              </thead>
              <tbody>
                {names.map((m) => (
                  <tr key={m} className={`border-b border-line last:border-0 ${m === best ? "bg-gold/15" : ""}`}>
                    <td className="px-4 py-3 font-medium">{MODEL_LABEL[m] ?? m}</td>
                    {HEADS.map((h) => (
                      <td key={h} className="px-3 py-3 font-mono">{models[m].per_target[h]?.macro_f1.toFixed(3) ?? "-"}</td>
                    ))}
                    <td className="px-4 py-3 font-mono font-semibold">{models[m].mean_macro_f1.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {claude && (
            <p className="mt-3 text-sm text-muted">
              Claude was scored on a sample of {claude.samples} test items, so its row is not directly comparable. Average
              {" "}{claude.avg_latency_ms ? ms(claude.avg_latency_ms) : "-"} per item.
            </p>
          )}

          {fused && models[fused].top_confusions && models[fused].top_confusions!.length > 0 && (
            <section className="mt-8">
              <h2 className="font-display text-2xl font-semibold">Where it gets confused</h2>
              <p className="mb-3 text-sm text-muted">Most common category mistakes for {MODEL_LABEL[fused]}.</p>
              <ul className="grid gap-2">
                {models[fused].top_confusions!.map((c) => (
                  <li key={`${c.true}-${c.pred}`} className="flex items-center justify-between rounded-lg border border-line bg-surface px-4 py-2.5 text-sm">
                    <span>{c.true} <span className="text-muted">predicted as</span> {c.pred}</span>
                    <span className="font-mono">{c.count}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {fused && models[fused].ece && (
            <section className="mt-8">
              <h2 className="font-display text-2xl font-semibold">Calibration</h2>
              <p className="mb-3 max-w-prose text-sm text-muted">
                Expected calibration error after temperature scaling. Lower is better: a score of 0.02 means the stated confidence is off by about 2 points.
              </p>
              <div className="flex flex-wrap gap-2.5">
                {HEADS.map((h) => (
                  <div key={h} className="rounded-lg border border-line bg-surface px-4 py-2.5">
                    <p className="text-xs text-muted">{HEAD_LABEL[h]}</p>
                    <p className="font-mono">{models[fused].ece![h]?.toFixed(3) ?? "-"}</p>
                  </div>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </main>
  );
}
