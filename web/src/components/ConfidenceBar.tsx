import { pct, tone } from "@/lib/utils";

const BG = { teal: "bg-teal", amber: "bg-amber", brick: "bg-brick" } as const;

export function ConfidenceBar({ value }: { value: number }) {
  return (
    <div
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}
      aria-label={`Confidence ${pct(value)}`}
      className="mt-1.5 h-2 overflow-hidden rounded-full bg-line"
    >
      <div className={`h-full rounded-full transition-[width] duration-700 ${BG[tone(value)]}`} style={{ width: pct(value) }} />
    </div>
  );
}
