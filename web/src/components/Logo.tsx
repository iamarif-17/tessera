// Placeholder mark (four tiles = a tessera mosaic). Swap this file's SVG when the real logo is ready.
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" role="img" aria-label="Tessera">
      <rect x="2" y="2" width="12" height="12" rx="2" className="fill-gold" />
      <rect x="18" y="2" width="12" height="12" rx="2" className="fill-gold" opacity=".55" />
      <rect x="2" y="18" width="12" height="12" rx="2" className="fill-gold" opacity=".55" />
      <rect x="18" y="18" width="12" height="12" rx="2" className="fill-teal" />
    </svg>
  );
}
