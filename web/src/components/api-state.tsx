"use client";

import { AlertCircle, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import type { ApiError } from "@/lib/api";

function describe(details: unknown): string[] {
  if (!details) return [];
  if (Array.isArray(details)) {
    return details.slice(0, 5).map((d) => {
      const item = d as { row?: number; column?: string; value?: string; loc?: unknown[]; msg?: string; allowed?: number[] };
      if (item.row !== undefined) return `Row ${item.row}, ${item.column}: "${item.value}" (allowed ${item.allowed?.join(" to ")})`;
      if (item.loc) return `${item.loc.slice(1).join(".")}: ${item.msg}`;
      return JSON.stringify(d);
    });
  }
  const missing = (details as { missing?: string[] }).missing;
  return missing ? [`Missing columns: ${missing.join(", ")}`] : [];
}

export function ErrorAlert({ error, onRetry }: { error: ApiError; onRetry?: () => void }) {
  const lines = describe(error.details);
  return (
    <Alert variant="destructive" role="alert">
      <AlertCircle aria-hidden />
      <AlertTitle>{error.message}</AlertTitle>
      <AlertDescription>
        {lines.length > 0 && (
          <ul className="list-disc pl-4">
            {lines.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
        <span className="text-muted-foreground text-xs">
          {error.status > 0 ? `HTTP ${error.status} · ${error.code}` : error.code}
          {error.requestId ? ` · request ${error.requestId}` : ""}
        </span>
        {onRetry && (
          <Button variant="outline" size="sm" className="mt-2 w-fit" onClick={onRetry}>
            Try again
          </Button>
        )}
      </AlertDescription>
    </Alert>
  );
}

/** Spinner that explains the cold start if a request takes longer than a few seconds. */
export function Pending({ label }: { label: string }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 4000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <p className="text-muted-foreground flex items-center gap-2 text-sm" role="status" aria-live="polite">
      <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
      {label}
      {slow && " The API runs on a free instance that sleeps when idle; the first request can take up to a minute."}
    </p>
  );
}
