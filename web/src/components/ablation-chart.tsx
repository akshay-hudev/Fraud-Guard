import type { AblationRow } from "@/lib/api";

// Categorical slots 1 and 2 of the validated default palette (blue, orange).
const SERIES = ["#257de0", "#f47230"];

/** Test average precision by ring claim volume, served model vs aggregates only. Grouped horizontal bars. */
export function AblationChart({ rows }: { rows: AblationRow[] }) {
  const volumes = Object.keys(rows[0]?.test_average_precision_by_volume ?? {}).sort((a, b) => Number(a) - Number(b));
  return (
    <figure className="flex flex-col gap-4">
      <ul className="flex flex-wrap gap-4 text-sm" aria-label="Legend">
        {rows.map((row, i) => (
          <li key={row.feature_set} className="flex items-center gap-2">
            <span className="inline-block size-3 rounded-sm" style={{ background: SERIES[i] }} aria-hidden />
            {row.feature_set}
          </li>
        ))}
      </ul>
      <div className="flex flex-col gap-4" aria-hidden>
        {volumes.map((volume) => (
          <div key={volume} className="grid grid-cols-[7.5rem_1fr] items-center gap-3">
            <span className="text-muted-foreground text-sm">{volume} ring claims/mo</span>
            <div className="flex flex-col gap-0.5">
              {rows.map((row, i) => {
                const v = row.test_average_precision_by_volume[volume];
                return (
                  <div key={row.feature_set} className="flex items-center gap-2" title={`${row.feature_set}: AP ${v.toFixed(3)}`}>
                    <div className="h-3 flex-1">
                      <div className="h-3 rounded-r" style={{ width: `${v * 100}%`, background: SERIES[i] }} />
                    </div>
                    <span className="w-10 text-right font-mono text-xs tabular-nums">{v.toFixed(2)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <table className="sr-only">
        <caption>Test average precision by ring claim volume</caption>
        <thead>
          <tr>
            <th scope="col">Ring claims per month</th>
            {rows.map((row) => (
              <th key={row.feature_set} scope="col">
                {row.feature_set}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {volumes.map((volume) => (
            <tr key={volume}>
              <th scope="row">{volume}</th>
              {rows.map((row) => (
                <td key={row.feature_set}>{row.test_average_precision_by_volume[volume].toFixed(3)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption className="text-muted-foreground text-xs">
        Average precision on the held-out worlds (x axis 0 to 1). Each volume pools 6 test worlds across ring density and feature
        shift.
      </figcaption>
    </figure>
  );
}
