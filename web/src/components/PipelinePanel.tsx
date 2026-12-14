import type { PredictResult } from "@/lib/schemas";
import { ms } from "@/lib/utils";

const STEPS = [
  { name: "Title model", note: "Reads the words in the title" },
  { name: "Image model", note: "Looks at the photo" },
  { name: "Fusion", note: "Combines title and image" },
  { name: "Calibration", note: "Makes confidence honest" },
];

export function PipelinePanel({ result, pending }: { result: PredictResult | null; pending: boolean }) {
  return (
    <aside aria-label="Pipeline" className="hidden w-72 shrink-0 border-l border-line bg-surface p-5 xl:block">
      <h2 className="font-display text-2xl font-semibold">Pipeline</h2>
      <p className="mb-5 mt-1 text-sm text-muted">Each stage runs in turn. Times are measured on the server for this request.</p>
      <ol>
        {STEPS.map((s, i) => {
          const done = result?.trace.find((t) => t.name === s.name);
          return (
            <li key={s.name} className="relative grid grid-cols-[18px_1fr] gap-3 pb-5">
              {i < STEPS.length - 1 && <span className="absolute bottom-0 left-[8px] top-5 w-px bg-line" aria-hidden />}
              <span
                aria-hidden
                className={`mt-1 h-[17px] w-[17px] rounded-full border-2 ${
                  done ? "border-teal bg-teal" : pending ? "animate-pulse border-gold" : "border-line"
                }`}
              />
              <div>
                <p className="text-sm font-semibold">{s.name}</p>
                <p className="text-[13px] text-muted">{s.note}</p>
                {done && <p className="font-mono text-xs">{ms(done.ms)}</p>}
              </div>
            </li>
          );
        })}
      </ol>
      {result && (
        <p className="border-t border-line pt-3 font-mono text-xs text-muted">
          Total {ms(result.total_ms)} · model: {result.model}
        </p>
      )}
    </aside>
  );
}
