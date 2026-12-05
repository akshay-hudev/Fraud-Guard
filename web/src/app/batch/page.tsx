"use client";

import { ArrowDownUp, CircleAlert } from "lucide-react";
import { useMemo, useState } from "react";

import { ErrorAlert, Pending } from "@/components/api-state";
import { CsvDrop, parseRows } from "@/components/csv-drop";
import { ScoreResult } from "@/components/score-result";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useModelCard } from "@/hooks/use-model-card";
import { api, ApiError, uploadCsv, type BatchResponse, type ScoreResponse } from "@/lib/api";
import { SAMPLE_HOLDOUT } from "@/lib/site";

const PAGE = 50;
// Same rule as the API's provider_id field; batch uploads accept any text, single scores do not.
const PROVIDER_ID = /^[A-Za-z0-9._:-]{1,64}$/;

export default function BatchPage() {
  const { card } = useModelCard();
  const [result, setResult] = useState<BatchResponse | null>(null);
  const [rows, setRows] = useState<Record<string, string>[] | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  const [descending, setDescending] = useState(true);
  const [limit, setLimit] = useState(PAGE);
  const [explained, setExplained] = useState<{ row: number; result: ScoreResponse } | null>(null);
  const [explainError, setExplainError] = useState<ApiError | null>(null);
  const [explaining, setExplaining] = useState<number | null>(null);

  const upload = async (file: File) => {
    setBusy(true);
    setError(null);
    setResult(null);
    setExplained(null);
    setExplainError(null);
    setLimit(PAGE);
    try {
      const [scored, parsed] = await Promise.all([uploadCsv<BatchResponse>("score/batch", file), parseRows(file)]);
      setResult(scored);
      setRows(parsed);
    } catch (exc) {
      setError(exc instanceof ApiError ? exc : new ApiError(0, "error", String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const view = useMemo(() => {
    if (!result) return [];
    const list = result.results.filter((r) => !onlyFlagged || r.flagged);
    return [...list].sort((a, b) => (descending ? b.score - a.score : a.score - b.score));
  }, [result, onlyFlagged, descending]);

  const explain = async (row: number) => {
    if (!rows || !card) return;
    setExplainError(null);
    setExplained(null);
    setExplaining(row);
    const source = rows[row - 1];
    const features = Object.fromEntries(card.features.map((f) => [f.name, Number(source[f.name])]));
    const providerId = PROVIDER_ID.test(source.provider_id ?? "") ? source.provider_id : null;
    try {
      const scored = await api<ScoreResponse>("score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider_id: providerId, features }),
      });
      setExplained({ row, result: scored });
    } catch (exc) {
      setExplainError(exc instanceof ApiError ? exc : new ApiError(0, "error", String(exc)));
    } finally {
      setExplaining(null);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <header className="flex max-w-3xl flex-col gap-2">
        <h1 className="text-2xl font-semibold tracking-tight">Score an audit window</h1>
        <p className="text-muted-foreground">
          Upload one row per provider. The{" "}
          <a className="text-primary underline underline-offset-2" href={SAMPLE_HOLDOUT} download>
            sample file
          </a>{" "}
          is one six-month window of a held-out synthetic world (295 providers).
        </p>
      </header>
      <CsvDrop onFile={upload} disabled={busy} label="Upload a provider CSV to score" />
      <div aria-live="polite">
        {busy && <Pending label="Scoring the upload." />}
        {error && <ErrorAlert error={error} />}
      </div>
      {result && (
        <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,6fr)_minmax(0,5fr)]">
          <Card>
            <CardHeader>
              <CardTitle>
                {result.n_flagged} of {result.n_rows.toLocaleString()} providers flagged
              </CardTitle>
              <CardDescription>
                Threshold {result.threshold.toFixed(3)} · model {result.model_version}
                {result.ignored_columns.length > 0 && ` · ignored columns: ${result.ignored_columns.join(", ")}`}
              </CardDescription>
              <div className="flex flex-wrap gap-2 pt-2">
                <Button variant="outline" size="sm" aria-pressed={onlyFlagged} onClick={() => setOnlyFlagged((v) => !v)}>
                  {onlyFlagged ? "Show all" : "Only flagged"}
                </Button>
                <Button variant="outline" size="sm" onClick={() => setDescending((v) => !v)}>
                  <ArrowDownUp aria-hidden /> Score {descending ? "high to low" : "low to high"}
                </Button>
              </div>
            </CardHeader>
            <CardContent>
              <Table>
                <TableCaption>
                  Showing {Math.min(limit, view.length)} of {view.length} rows
                </TableCaption>
                <TableHeader>
                  <TableRow>
                    <TableHead scope="col">Row</TableHead>
                    <TableHead scope="col">Provider</TableHead>
                    <TableHead scope="col" className="text-right" aria-sort={descending ? "descending" : "ascending"}>
                      Score
                    </TableHead>
                    <TableHead scope="col">Decision</TableHead>
                    <TableHead scope="col">
                      <span className="sr-only">Explanation</span>
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {view.slice(0, limit).map((r) => (
                    <TableRow key={r.row} data-state={explained?.row === r.row ? "selected" : undefined}>
                      <TableCell className="font-mono tabular-nums">{r.row}</TableCell>
                      <TableCell className="max-w-[12rem] truncate font-mono text-xs">{r.provider_id ?? "—"}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{r.score.toFixed(3)}</TableCell>
                      <TableCell>
                        {r.flagged ? (
                          <span className="flex items-center gap-1 font-medium">
                            <CircleAlert className="size-3.5 text-[#dc3c3d]" aria-hidden /> Flagged
                          </span>
                        ) : (
                          <span className="text-muted-foreground">Below</span>
                        )}
                      </TableCell>
                      <TableCell className="text-right">
                        {rows && card && (
                          <Button variant="ghost" size="sm" disabled={explaining !== null} onClick={() => explain(r.row)}>
                            Explain<span className="sr-only"> row {r.row}</span>
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              {view.length > limit && (
                <Button variant="outline" size="sm" className="mt-3" onClick={() => setLimit((n) => n + PAGE)}>
                  Show {Math.min(PAGE, view.length - limit)} more
                </Button>
              )}
            </CardContent>
          </Card>
          <Card className="lg:sticky lg:top-6">
            <CardHeader>
              <CardTitle>{explained ? `Row ${explained.row}` : explaining ? `Row ${explaining}` : "Explanation"}</CardTitle>
            </CardHeader>
            <CardContent aria-live="polite">
              {explainError && <ErrorAlert error={explainError} />}
              {explaining !== null ? (
                <Pending label="Explaining the row." />
              ) : explained ? (
                <ScoreResult result={explained.result} />
              ) : explainError ? null : (
                <p className="text-muted-foreground text-sm">
                  {rows ? "Choose Explain on a row to see its SHAP explanation." : "Explanations need an unquoted CSV such as the sample."}
                </p>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
