import type { Contribution } from "@/lib/api";

// Diverging pair of the validated default palette: red raises the risk score, blue lowers it.
const RAISES = "#ec4647";
const LOWERS = "#257de0";
const TOP = 10;

function fmtValue(x: number): string {
  return Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(3);
}

/** SHAP contributions in log-odds as a table with diverging bars, largest effect first. */
export function ShapChart({ contributions, baseValue, outputValue }: { contributions: Contribution[]; baseValue: number; outputValue: number }) {
  const shown = contributions.slice(0, TOP);
  const rest = contributions.slice(TOP);
  const restSum = rest.reduce((s, c) => s + c.shap, 0);
  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.shap)), Math.abs(restSum), 1e-9);
  const bar = (v: number) => {
    const width = `${(Math.abs(v) / maxAbs) * 50}%`;
    return (
      <div className="relative h-3.5 w-full" aria-hidden>
        <div className="bg-border absolute inset-y-[-3px] left-1/2 w-px" />
        <div
          className={v >= 0 ? "absolute inset-y-0 left-1/2 rounded-r" : "absolute inset-y-0 right-1/2 rounded-l"}
          style={{ width, background: v >= 0 ? RAISES : LOWERS }}
        />
      </div>
    );
  };
  return (
    <figure className="flex flex-col gap-3">
      <ul className="flex flex-wrap gap-4 text-sm" aria-label="Legend">
        <li className="flex items-center gap-2">
          <span className="inline-block size-3 rounded-sm" style={{ background: RAISES }} aria-hidden /> Raises the score (+)
        </li>
        <li className="flex items-center gap-2">
          <span className="inline-block size-3 rounded-sm" style={{ background: LOWERS }} aria-hidden /> Lowers the score (âˆ’)
        </li>
      </ul>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[34rem] text-sm">
          <caption className="sr-only">SHAP contribution of each feature to this provider&apos;s score, in log-odds</caption>
          <thead className="text-muted-foreground text-xs">
            <tr className="border-b">
              <th scope="col" className="py-2 pr-3 text-left font-normal">
                Feature
              </th>
              <th scope="col" className="py-2 pr-3 text-right font-normal">
                Value
              </th>
              <th scope="col" className="w-[40%] py-2 font-normal">
                <span className="sr-only">Contribution bar</span>
              </th>
              <th scope="col" className="py-2 pl-3 text-right font-normal">
                SHAP
              </th>
            </tr>
          </thead>
          <tbody>
            {shown.map((c) => (
              <tr key={c.feature} className="border-b last:border-0">
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  {c.label}
                </th>
                <td className="py-1.5 pr-3 text-right font-mono tabular-nums">{fmtValue(c.value)}</td>
                <td className="py-1.5">{bar(c.shap)}</td>
                <td className="py-1.5 pl-3 text-right font-mono tabular-nums">
                  {c.shap >= 0 ? "+" : "âˆ’"}
                  {Math.abs(c.shap).toFixed(3)}
                </td>
              </tr>
            ))}
            {rest.length > 0 && (
              <tr className="text-muted-foreground">
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  {rest.length} other features
                </th>
                <td />
                <td className="py-1.5">{bar(restSum)}</td>
                <td className="py-1.5 pl-3 text-right font-mono tabular-nums">
                  {restSum >= 0 ? "+" : "âˆ’"}
                  {Math.abs(restSum).toFixed(3)}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <figcaption className="text-muted-foreground text-xs leading-relaxed">
        SHAP TreeExplainer on the served model, in log-odds. Base value {baseValue.toFixed(3)} (average model output) plus the
        contributions equals {outputValue.toFixed(3)}, whose logistic transform is the score.
      </figcaption>
    </figure>
  );
}
