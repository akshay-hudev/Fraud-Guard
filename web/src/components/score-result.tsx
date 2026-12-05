import { CircleAlert, CircleCheck } from "lucide-react";

import { ShapChart } from "@/components/shap-chart";
import type { ScoreResponse } from "@/lib/api";

export function ScoreResult({ result }: { result: ScoreResponse }) {
  const pctScore = result.score * 100;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-end gap-x-6 gap-y-2">
          <div>
            <p className="text-muted-foreground text-sm">
              Ring-membership score{result.provider_id ? ` · ${result.provider_id}` : ""}
            </p>
            <p className="font-mono text-4xl font-semibold tabular-nums">{result.score.toFixed(3)}</p>
          </div>
          {result.flagged ? (
            <p className="flex items-center gap-1.5 rounded-md border border-[#dc3c3d] px-2 py-1 text-sm font-medium">
              <CircleAlert className="size-4 text-[#dc3c3d]" aria-hidden /> Flagged for review
            </p>
          ) : (
            <p className="flex items-center gap-1.5 rounded-md border px-2 py-1 text-sm">
              <CircleCheck className="text-muted-foreground size-4" aria-hidden /> Below the review threshold
            </p>
          )}
        </div>
        <div className="relative h-2 w-full rounded-full bg-muted" aria-hidden>
          <div className="h-2 rounded-full bg-foreground" style={{ width: `${pctScore}%` }} />
          <div className="absolute -top-1 h-4 w-0.5 bg-[#dc3c3d]" style={{ left: `${result.threshold * 100}%` }} />
        </div>
        <p className="text-muted-foreground text-xs">
          Threshold {result.threshold.toFixed(3)} (red tick) · model {result.model_version}
        </p>
      </div>
      {result.explanation && (
        <div className="flex flex-col gap-2">
          <h3 className="font-medium">Why this score</h3>
          <ShapChart
            contributions={result.explanation.contributions}
            baseValue={result.explanation.base_value}
            outputValue={result.explanation.output_value}
          />
        </div>
      )}
    </div>
  );
}
