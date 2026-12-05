import { RESEARCH_URL, TAG_URL } from "@/lib/site";

const FINDINGS = [
  {
    title: "Aggregates catch busy rings",
    body: "At the default ring volume (ring patients filing 5.7 times the average), per-entity aggregates alone reached average precision 0.89–0.92; graph features added up to 0.10 for dense rings.",
  },
  {
    title: "Graph features matter when rings bill little",
    body: "At 4–8 ring claims per month, aggregates fell to 0.05–0.42 while engineered graph features reached 0.41–0.92 for denser rings.",
  },
  {
    title: "No pure GNN beat gradient boosting with graph features",
    body: "Pure GNNs trailed by 0.17–0.57 at low volume, also after a wider hyperparameter search; averaged over regimes no GNN won (upper 95% limits ≤ 0.006). Hybrids gained 0.01; GNNs were 0.09–0.23 worse on isolated fraud.",
  },
  {
    title: "Leakage inflates results",
    body: "Letting ring members recur between training and test inflated performance by up to 0.60, so every comparison tests on unseen ring members.",
  },
  {
    title: "On public data, aggregates were best",
    body: "On public provider-labelled claims (Kaggle, CC0), gradient boosting on provider aggregates was best (AP 0.704), also for expert-flagged group fraud; graph features did not add to it there.",
  },
];

export function ResearchSummary() {
  return (
    <section aria-labelledby="research" className="flex flex-col gap-4">
      <div className="flex max-w-3xl flex-col gap-2">
        <h2 id="research" className="text-xl font-semibold tracking-tight">
          The research behind the model
        </h2>
        <p className="text-muted-foreground">
          A synthetic claims benchmark that varies feature signal, doctor–patient density, claim volume and ring shape, plus a
          validation on public data: 16 methods, including five heterogeneous and two fraud-specialised GNNs. The manuscript is
          under review at <em>Health Information Science and Systems</em>.
        </p>
      </div>
      <ol className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
        {FINDINGS.map((f, i) => (
          <li key={f.title} className="rounded-lg border bg-card p-4">
            <p className="text-muted-foreground font-mono text-xs">{String(i + 1).padStart(2, "0")}</p>
            <h3 className="mt-1 font-medium">{f.title}</h3>
            <p className="text-muted-foreground mt-1 text-sm leading-relaxed">{f.body}</p>
          </li>
        ))}
        <li className="flex flex-col justify-between gap-3 rounded-lg border border-dashed p-4 text-sm">
          <p>
            The served model is the practical conclusion: gradient boosting on aggregates plus shared-patient features, trained
            here on the benchmark generator because the public data is not redistributed.
          </p>
          <p className="flex flex-col gap-1">
            <a className="text-primary underline underline-offset-2" href={RESEARCH_URL}>
              Research code and reproduction steps
            </a>
            <a className="text-primary underline underline-offset-2" href={TAG_URL}>
              Submitted snapshot (tag hiss-submission-v2)
            </a>
          </p>
        </li>
      </ol>
    </section>
  );
}
