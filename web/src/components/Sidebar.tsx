"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { Logo } from "./Logo";

const NAV = [
  { href: "/", label: "Predict", icon: "M4 16l4-4 4 4 4-6 4 6M4 20h16" },
  { href: "/review", label: "Review queue", icon: "M9 11l3 3 8-8M4 12v7h14" },
  { href: "/eval", label: "Eval results", icon: "M5 20V10M12 20V4M19 20v-7" },
];

export function Sidebar() {
  const path = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside
      className={`flex shrink-0 flex-col border-r border-line bg-surface transition-[width] max-md:w-16 ${
        collapsed ? "w-16" : "w-60"
      }`}
    >
      <Link href="/" className="flex items-center gap-2.5 px-4 py-5">
        <Logo />
        <span className={`font-display text-2xl font-semibold ${collapsed ? "hidden" : "max-md:hidden"}`}>Tessera</span>
      </Link>

      <nav aria-label="Main" className="flex flex-col gap-0.5 px-2.5">
        {NAV.map((n) => {
          const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
          return (
            <Link
              key={n.href}
              href={n.href}
              aria-current={active ? "page" : undefined}
              title={n.label}
              className={`flex items-center gap-3 rounded-lg px-2.5 py-2 text-sm hover:bg-bg ${
                active ? "bg-bg shadow-[inset_3px_0_0_rgb(var(--gold))]" : ""
              }`}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="shrink-0" aria-hidden>
                <path d={n.icon} />
              </svg>
              <span className={collapsed ? "hidden" : "max-md:hidden"}>{n.label}</span>
            </Link>
          );
        })}
      </nav>

      <button
        onClick={() => setCollapsed((c) => !c)}
        aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        className="m-3 mt-auto rounded-lg border border-line p-2 text-sm text-muted hover:text-ink max-md:hidden"
      >
        {collapsed ? "»" : "«"}
      </button>
    </aside>
  );
}
