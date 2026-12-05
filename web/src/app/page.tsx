"use client";

import Link from "next/link";

import { AblationChart } from "@/components/ablation-chart";
import { ErrorAlert, Pending } from "@/components/api-state";
import { MetricTile } from "@/components/metric-tile";
import { ResearchSummary } from "@/components/research-summary";
import { Badge } from "@/components/ui/badge";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useModelCard } from "@/hooks/use-model-card";
import type { ModelCard } from "@/lib/api";
import { num, pct } from "@/lib/site";

export default function Home() {
  const { card, error, retry } = useModelCard();
  return (
    <div className="flex flex-col gap-12">
      <section className="flex max-w-3xl flex-col gap-4">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Which providers belong to a billing ring?</h1>
        <p className="text-muted-foreground text-lg leading-relaxed">
          FraudGuard scores each healthcare provider in an audit window for membership in a collusive ring, using gradient
          boosting on provider aggregates plus shared-patient graph features. That is the best practical model from a benchmark
          of 16 methods, including five heterogeneous graph neural networks. Every score comes with a SHAP explanation.
        </p>
        <div className="flex flex-wrap gap-3">
          <Link href="/score" className={buttonVariants()}>
            Score a provider
          </Link>
          <Link href="/batch" className={buttonVariants({ variant: "outline" })}>
            Upload a window
          </Link>
        </div>
      </section>

      <section aria-labelledby="model-card" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="model-card" className="text-xl font-semibold tracking-tight">
            Model card
          </h2>
          {card && (
            <p className="text-muted-foreground text-sm">
              {card.name} {card.version} · trained {card.created_utc.slice(0, 10)} · commit{" "}
              <code className="font-mono">{card.git_commit.slice(0, 7)}</code>
            </p>
          )}
        </div>
        {error && <ErrorAlert error={error} onRetry={retry} />}
        {!card && !error && <Pending label="Loading the model card from the API." />}
        {card && <ModelCardView card={card} />}
      </section>

      <ResearchSummary />
    </div>
  );
}

function ModelCardView({ card }: { card: ModelCard }) {
  const test = card.metrics.test;
  const splits = card.training_data.splits;
  const served = card.ablation[0];
  const aggregates = card.ablation[1];
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <Card className="lg:col-span-3">
        <CardHeader>
          <CardTitle>Held-out performance</CardTitle>
          <CardDescription>
            {test.n.toLocaleString()} provider-windows from {splits.test.world_seeds.length} synthetic worlds never used in
            training; {pct(test.prevalence)} are ring members.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <dl className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <MetricTile label="Average precision" value={test.average_precision} hint={`Chance level is ${num(test.prevalence, 3)}`} />
            <MetricTile label="ROC-AUC" value={test.roc_auc} hint="Ranking quality over all thresholds" />
            <MetricTile
              label={`Precision, top ${pct(test.budget_fraction, 0)}`}
              value={test.precision_at_budget}
              hint="Share of ring members among the providers an auditor would review first"
            />
            <MetricTile
              label={`Recall, top ${pct(test.budget_fraction, 0)}`}
              value={test.recall_at_budget}
              hint="Share of all ring members found in that review budget"
            />
          </dl>
        </CardContent>
      </Card>

      <Card className="lg:col-span-2">
        <CardHeader>
          <CardTitle>What the graph features add</CardTitle>
          <CardDescription>
            Same model family and tuning, with and without the five shared-patient features: test AP{" "}
            {num(served.test_average_precision)} vs {num(aggregates.test_average_precision)}. The gain sits in low-volume rings,
            where aggregates alone miss members who bill little.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <AblationChart rows={card.ablation} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Decision rule</CardTitle>
          <CardDescription>The threshold {card.threshold_rule}.</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3 text-sm">
          <p>
            Flag at score ≥ <span className="font-mono">{num(card.threshold)}</span>: precision {num(test.precision)}, recall{" "}
            {num(test.recall)} on the test split.
          </p>
          <p className="text-muted-foreground">
            Brier score {num(test.brier, 4)}. Scores are probabilities from a model trained without class reweighting.
          </p>
          <p className="text-muted-foreground">
            {card.model_class.split(".").pop()} · {card.selection}.
          </p>
        </CardContent>
      </Card>

      <Card className="lg:col-span-2">
        <CardHeader>
          <CardTitle>Features ({card.features.length})</CardTitle>
          <CardDescription>Computed per provider and audit window from claims; no labels are used.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-6 sm:grid-cols-2">
          {(["P", "G"] as const).map((group) => (
            <div key={group}>
              <h3 className="mb-2 text-sm font-medium">{group === "P" ? "Provider aggregates" : "Shared-patient graph"}</h3>
              <ul className="flex flex-col gap-1.5 text-sm">
                {card.features
                  .filter((f) => f.group === group)
                  .map((f) => (
                    <li key={f.name}>
                      <span className="font-medium">{f.label}</span>
                      <span className="text-muted-foreground"> · {f.description}</span>
                    </li>
                  ))}
              </ul>
            </div>
          ))}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Training data</CardTitle>
          <CardDescription>
            <Badge variant="outline">Synthetic</Badge>
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3 text-sm">
          <p>{card.training_data.description}</p>
          <p className="text-muted-foreground">
            Label: {card.training_data.label}. Split by world, so test providers, patients and rings never appear in training:
            train {splits.train.n_rows.toLocaleString()}, validation {splits.val.n_rows.toLocaleString()}, test{" "}
            {splits.test.n_rows.toLocaleString()} rows.
          </p>
          <p className="text-muted-foreground break-all text-xs">
            Model SHA-256 <code className="font-mono">{card.model_sha256.slice(0, 16)}…</code> · scikit-learn{" "}
            {card.library_versions["scikit-learn"]}
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
