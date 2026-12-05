"use client";

import { CircleAlert, CircleCheck, TriangleAlert } from "lucide-react";
import { useState } from "react";

import { ErrorAlert, Pending } from "@/components/api-state";
import { CsvDrop } from "@/components/csv-drop";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useModelCard } from "@/hooks/use-model-card";
import { api, ApiError, uploadCsv, type DriftResponse, type FeatureDrift } from "@/lib/api";
import { SAMPLE_HOLDOUT, SAMPLE_SHIFTED } from "@/lib/site";

// Status palette (fixed): good, warning, critical. Always paired with an icon and a word.
const LEVEL = {
  stable: { icon: CircleCheck, color: "#0aac23", text: "Stable" },
  moderate: { icon: TriangleAlert, color: "#fbb315", text: "Moderate" },
  significant: { icon: CircleAlert, color: "#dc3c3d", text: "Significant" },
} as const;
const PSI_AXIS_MAX = 1;

export default function DriftPage() {
  const { card } = useModelCard();
  const labels = Object.fromEntries((card?.features ?? []).map((f) => [f.name, f.label]));
  const [report, setReport] = useState<DriftResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (call: () => Promise<DriftResponse>) => {
    setBusy(true);
    setError(null);
    try {
      setReport(await call());
    } catch (exc) {
      setReport(null);
      setError(exc instanceof ApiError ? exc : new ApiError(0, "error", String(exc)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <header className="flex max-w-3xl flex-col gap-2">
        <h1 className="text-2xl font-semibold tracking-tight">Input drift</h1>
        <p className="text-muted-foreground">
          Compares each feature of a current window with the training reference (2,000 training rows, never overlapping
          serving data) using the population stability index and a Kolmogorov–Smirnov test. Try the{" "}
          <a className="text-primary underline underline-offset-2" href={SAMPLE_HOLDOUT} download>
            held-out window
          </a>{" "}
          or a{" "}
          <a className="text-primary underline underline-offset-2" href={SAMPLE_SHIFTED} download>
            shifted population
          </a>{" "}
          where patients file twice as many claims and upcoding is three times as common. The held-out window comes from a
          world the model never saw; each synthetic world sets its own specialty prices, so absolute claim amounts can move
          while the other features stay stable.
        </p>
      </header>
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <CsvDrop
          label="Upload a provider CSV to check for drift"
          disabled={busy}
          onFile={(file) => run(() => uploadCsv<DriftResponse>("drift", file))}
        />
        <Card>
          <CardHeader>
            <CardTitle>Recent traffic</CardTitle>
            <CardDescription>
              Uses the providers this API instance scored since it started (at least 30 are needed).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button variant="outline" disabled={busy} onClick={() => run(() => api<DriftResponse>("drift"))}>
              Check recent traffic
            </Button>
          </CardContent>
        </Card>
      </div>
      <div aria-live="polite">
        {busy && <Pending label="Computing drift." />}
        {error && <ErrorAlert error={error} />}
      </div>
      {report && <DriftReport report={report} labels={labels} />}
    </div>
  );
}

function DriftReport({ report, labels }: { report: DriftResponse; labels: Record<string, string> }) {
  const rows = [...report.features].sort((a, b) => b.psi - a.psi);
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          {report.n_drifted} of {report.features.length} features drifted
        </CardTitle>
        <CardDescription>
          Current: {report.current.source} ({report.current.rows.toLocaleString()} rows). Reference: {report.reference.source} (
          {report.reference.rows.toLocaleString()} rows). Rule: {report.rule}.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableCaption>Features sorted by PSI. PSI bars run from 0 to {PSI_AXIS_MAX}; ticks mark 0.10 and 0.25.</TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead scope="col">Feature</TableHead>
              <TableHead scope="col" className="w-[30%]">
                PSI
              </TableHead>
              <TableHead scope="col">Level</TableHead>
              <TableHead scope="col" className="text-right">
                KS stat.
              </TableHead>
              <TableHead scope="col" className="text-right">
                KS p (adj.)
              </TableHead>
              <TableHead scope="col" className="text-right">
                Mean: reference → current
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <DriftRow key={r.feature} row={r} label={labels[r.feature] ?? r.feature} />
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

function DriftRow({ row, label }: { row: FeatureDrift; label: string }) {
  const level = LEVEL[row.psi_level];
  const Icon = level.icon;
  const width = Math.min(row.psi / PSI_AXIS_MAX, 1) * 100;
  return (
    <TableRow>
      <TableCell className={row.drifted ? "font-medium" : undefined}>
        {label}
        {row.drifted && <span className="sr-only"> (drifted)</span>}
      </TableCell>
      <TableCell>
        <div className="flex items-center gap-2">
          <div className="relative h-2.5 flex-1 rounded-sm bg-muted" aria-hidden>
            <div className="h-2.5 rounded-r-sm bg-foreground/70" style={{ width: `${width}%` }} />
            <div className="absolute -top-0.5 h-3.5 w-px bg-foreground/40" style={{ left: "10%" }} />
            <div className="absolute -top-0.5 h-3.5 w-px bg-foreground/40" style={{ left: "25%" }} />
          </div>
          <span className="w-12 text-right font-mono text-xs tabular-nums">{row.psi.toFixed(3)}</span>
        </div>
      </TableCell>
      <TableCell>
        <span className="flex items-center gap-1.5">
          <Icon className="size-4" style={{ color: level.color }} aria-hidden />
          {level.text}
        </span>
      </TableCell>
      <TableCell className="text-right font-mono tabular-nums">{row.ks_statistic.toFixed(3)}</TableCell>
      <TableCell className="text-right font-mono tabular-nums">
        {row.ks_pvalue_adjusted < 0.001 ? "<0.001" : row.ks_pvalue_adjusted.toFixed(3)}
      </TableCell>
      <TableCell className="text-right font-mono text-xs tabular-nums">
        {row.reference_mean.toFixed(3)} → {row.current_mean.toFixed(3)}
      </TableCell>
    </TableRow>
  );
}
