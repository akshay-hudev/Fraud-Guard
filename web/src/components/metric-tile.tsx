"use client";

import { useSyncExternalStore } from "react";

import { NumberTicker } from "@/components/ui/number-ticker";

const query = "(prefers-reduced-motion: reduce)";
const subscribe = (cb: () => void) => {
  const mql = window.matchMedia(query);
  mql.addEventListener("change", cb);
  return () => mql.removeEventListener("change", cb);
};

export function useReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => window.matchMedia(query).matches,
    () => true, // server render: show the final value, no animation
  );
}

export function MetricTile({ label, value, hint, digits = 3 }: { label: string; value: number; hint: string; digits?: number }) {
  const reduced = useReducedMotion();
  return (
    <div className="flex flex-col gap-1 rounded-lg border bg-card p-4">
      <dt className="text-muted-foreground text-sm">{label}</dt>
      <dd className="font-mono text-3xl font-semibold tabular-nums tracking-tight">
        {reduced ? (
          value.toFixed(digits)
        ) : (
          <NumberTicker value={value} decimalPlaces={digits} className="text-foreground tracking-tight" />
        )}
      </dd>
      <dd className="text-muted-foreground text-xs leading-snug">{hint}</dd>
    </div>
  );
}
