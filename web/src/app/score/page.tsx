"use client";

import { useState, type FormEvent } from "react";

import { ErrorAlert, Pending } from "@/components/api-state";
import { ScoreResult } from "@/components/score-result";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useModelCard } from "@/hooks/use-model-card";
import { api, ApiError, type ModelCard, type ScoreResponse } from "@/lib/api";

export default function ScorePage() {
  const { card, error, retry } = useModelCard();
  return (
    <div className="flex flex-col gap-6">
      <header className="flex max-w-3xl flex-col gap-2">
        <h1 className="text-2xl font-semibold tracking-tight">Score a provider</h1>
        <p className="text-muted-foreground">
          Enter one provider&apos;s features for an audit window, or load a held-out provider from the test split. The API
          validates every value against the feature&apos;s allowed range.
        </p>
      </header>
      {error && <ErrorAlert error={error} onRetry={retry} />}
      {!card && !error && <Pending label="Loading the feature list from the API." />}
      {card && <ScoreForm card={card} />}
    </div>
  );
}

function ScoreForm({ card }: { card: ModelCard }) {
  const [values, setValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(card.features.map((f) => [f.name, String(card.examples[0]?.features[f.name] ?? "")])),
  );
  const [providerId, setProviderId] = useState(card.examples[0]?.provider_id ?? "");
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  const load = (index: number) => {
    const ex = card.examples[index];
    setValues(Object.fromEntries(card.features.map((f) => [f.name, String(ex.features[f.name])])));
    setProviderId(ex.provider_id);
    setResult(null);
    setError(null);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const features = Object.fromEntries(card.features.map((f) => [f.name, Number(values[f.name])]));
      const body = { provider_id: providerId.trim() || null, features, explain: true };
      setResult(
        await api<ScoreResponse>("score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
      );
    } catch (exc) {
      setResult(null);
      setError(exc instanceof ApiError ? exc : new ApiError(0, "error", String(exc)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <Card>
        <CardHeader>
          <CardTitle>Provider features</CardTitle>
          <CardDescription>Examples are drawn at random from the test split, not picked for effect.</CardDescription>
          <div className="flex flex-wrap gap-2 pt-2" role="group" aria-label="Load an example">
            {card.examples.map((ex, i) => (
              <Button key={ex.provider_id} type="button" variant="outline" size="sm" onClick={() => load(i)}>
                {ex.is_ring_member ? "Ring member" : "Not in a ring"} {i % 2 + 1}
              </Button>
            ))}
          </div>
        </CardHeader>
        <CardContent>
          <form onSubmit={submit} className="flex flex-col gap-6">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="provider_id">Provider ID (optional)</Label>
              <Input
                id="provider_id"
                value={providerId}
                maxLength={64}
                pattern="[A-Za-z0-9._:\-]+"
                onChange={(e) => setProviderId(e.target.value)}
              />
            </div>
            {(["P", "G"] as const).map((group) => (
              <fieldset key={group} className="flex flex-col gap-3">
                <legend className="mb-1 text-sm font-medium">
                  {group === "P" ? "Provider aggregates" : "Shared-patient graph"}
                </legend>
                <div className="grid gap-3 sm:grid-cols-2">
                  {card.features
                    .filter((f) => f.group === group)
                    .map((f) => (
                      <div key={f.name} className="flex flex-col gap-1.5">
                        <Label htmlFor={f.name}>{f.label}</Label>
                        <Input
                          id={f.name}
                          type="number"
                          inputMode="decimal"
                          step="any"
                          min={f.minimum}
                          max={f.maximum}
                          required
                          value={values[f.name]}
                          aria-describedby={`${f.name}-hint`}
                          onChange={(e) => setValues((v) => ({ ...v, [f.name]: e.target.value }))}
                          className="font-mono tabular-nums"
                        />
                        <p id={`${f.name}-hint`} className="text-muted-foreground text-xs leading-snug">
                          {f.description}
                        </p>
                      </div>
                    ))}
                </div>
              </fieldset>
            ))}
            <Button type="submit" disabled={busy} className="w-fit">
              {busy ? "Scoring…" : "Score provider"}
            </Button>
          </form>
        </CardContent>
      </Card>
      <Card className="lg:sticky lg:top-6">
        <CardHeader>
          <CardTitle>Result</CardTitle>
        </CardHeader>
        <CardContent aria-live="polite">
          {busy && <Pending label="Scoring." />}
          {error && <ErrorAlert error={error} />}
          {!busy && !error && !result && (
            <p className="text-muted-foreground text-sm">Submit the form to see the score and its explanation.</p>
          )}
          {!busy && result && <ScoreResult result={result} />}
        </CardContent>
      </Card>
    </div>
  );
}
