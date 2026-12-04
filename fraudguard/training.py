"""Train the served provider model and write a versioned artifact.

    python -m fraudguard.training --version 1.0.0            # full run (about 2 minutes on 4 cores)
    python -m fraudguard.training --smoke --out /tmp/models  # tiny configuration for tests

Data: synthetic worlds from the research benchmark generator
(``research/synth/generator.py``), because the public provider-labelled data
used in the paper (Kaggle, CC0) is not redistributed in this repository. Each
world is a population of patients, doctors (the providers) and hospitals with
legitimate claims, isolated upcoding and collusive provider rings. Worlds are
drawn over a grid of ring regimes (ring claim volume x structural density x
feature shift) so that the model sees rings that are easy and hard to spot from
aggregates alone.

Unit and label: a provider in one six-month audit window; positive if the
provider belongs to a ring that is active in that window.

Split: by world. Every regime contributes whole worlds to train, validation
and test, so test providers, patients and rings never occur in training
(provider-disjoint and ring-disjoint by construction).

Model: scikit-learn HistGradientBoostingClassifier on provider aggregates plus
shared-patient graph features (the paper's "GB with graph features"),
hyperparameters selected by validation average precision. The same selection
is repeated on aggregates alone so the metadata records what the graph
features add.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

from . import artifact
from .features import AGGREGATE_FEATURES, FEATURE_NAMES, FEATURES, provider_features

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "models" / "provider-gbm"
BUDGET_FRACTION = 0.05
REFERENCE_ROWS = 2000
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class TrainConfig:
    volumes: tuple[float, ...] = (4.0, 8.0, 16.0)  # ring claims per month
    densities: tuple[float, ...] = (0.1, 0.5, 0.9)  # ring_density (s)
    shifts: tuple[float, ...] = (0.0, 1.0)  # ring_shift (delta)
    worlds_per_split: tuple[int, int, int] = (2, 1, 1)  # per regime: train, val, test
    base_seed: int = 2000  # disjoint from the paper's seeds (1-18, 901-902)
    generator: tuple[tuple[str, Any], ...] = ()  # GeneratorConfig overrides
    grid: tuple[tuple[str, tuple[Any, ...]], ...] = (
        ("learning_rate", (0.05, 0.1)),
        ("max_leaf_nodes", (15, 31)),
        ("min_samples_leaf", (20, 50)),
        ("l2_regularization", (0.0, 1.0)),
        ("max_iter", (300,)),
    )

    def regimes(self) -> list[dict[str, float]]:
        return [
            {"ring_claims_per_month": v, "ring_density": s, "ring_shift": d}
            for v in self.volumes
            for s in self.densities
            for d in self.shifts
        ]

    def worlds(self) -> list[tuple[str, int, dict[str, float]]]:
        """(split, seed, regime) for every world; seeds are unique, so worlds never share entities."""
        out, seed = [], self.base_seed
        for regime in self.regimes():
            for split, n in zip(SPLITS, self.worlds_per_split, strict=True):
                for _ in range(n):
                    seed += 1
                    out.append((split, seed, regime))
        return out


SMOKE = TrainConfig(
    volumes=(4.0, 16.0),
    densities=(0.9,),
    shifts=(0.0,),
    worlds_per_split=(1, 1, 1),
    generator=(("n_patients", 1500), ("n_doctors", 120), ("rings_per_period", 2)),
    grid=(
        ("learning_rate", (0.1,)),
        ("max_leaf_nodes", (15,)),
        ("min_samples_leaf", (20,)),
        ("l2_regularization", (0.0,)),
        ("max_iter", (50,)),
    ),
)


def world_table(seed: int, regime: dict[str, float], overrides: dict[str, Any]) -> pd.DataFrame:
    """Provider-window feature rows of one synthetic world, with labels."""
    from research.synth.generator import GeneratorConfig, generate  # training-only dependency

    world = generate(GeneratorConfig(seed=seed, **regime, **overrides))
    doctors = world.doctors.set_index("doctor_id")
    patients = world.patients.set_index("patient_id")
    claims = pd.DataFrame(
        {
            "provider_id": world.claims["doctor_id"].to_numpy(),
            "patient_id": world.claims["patient_id"].to_numpy(),
            "claim_amount": world.claims["claim_amount"].to_numpy(),
            "num_procedures": world.claims["num_procedures"].to_numpy(),
            "inpatient": world.claims["inpatient"].to_numpy(),
            "provider_specialty": doctors.loc[world.claims["doctor_id"], "specialty"].to_numpy(),
            "patient_age": patients.loc[world.claims["patient_id"], "age"].to_numpy(),
            "patient_chronic_count": patients.loc[world.claims["patient_id"], "chronic_count"].to_numpy(),
        }
    )
    is_ring = (world.truth["fraud_type"] == "ring").to_numpy()
    frames = []
    for period in np.unique(world.period):
        in_window = world.period == period
        feats = provider_features(claims[in_window])
        ring_docs = set(claims.loc[in_window & is_ring, "provider_id"])
        feats.insert(0, "y", [int(d in ring_docs) for d in feats.index])
        feats.insert(0, "period", int(period))
        feats.insert(0, "world_seed", seed)
        feats.insert(0, "doctor_id", feats.index.to_numpy())
        frames.append(feats.reset_index(drop=True))
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "provider_id", [f"w{seed}-d{d}-p{p}" for d, p in zip(out["doctor_id"], out["period"], strict=True)])
    out.insert(1, "ring_claims_per_month", regime["ring_claims_per_month"])
    return out


def build_tables(cfg: TrainConfig, jobs: int) -> dict[str, pd.DataFrame]:
    worlds = cfg.worlds()
    overrides = dict(cfg.generator)
    args = ([w[1] for w in worlds], [w[2] for w in worlds], [overrides] * len(worlds))
    if jobs <= 1:
        tables = list(map(world_table, *args))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tables = list(pool.map(world_table, *args))
    return {
        split: pd.concat([t for (s, _, _), t in zip(worlds, tables, strict=True) if s == split], ignore_index=True)
        for split in SPLITS
    }


def table_sha256(table: pd.DataFrame) -> str:
    cols = ["provider_id", "y", *FEATURE_NAMES]
    return hashlib.sha256(table[cols].to_csv(index=False, float_format="%.10g").encode()).hexdigest()


def _grid(cfg: TrainConfig) -> list[dict[str, Any]]:
    keys = [k for k, _ in cfg.grid]
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*(v for _, v in cfg.grid))]


def select(
    tables: dict[str, pd.DataFrame], features: list[str], cfg: TrainConfig, seed: int
) -> tuple[HistGradientBoostingClassifier, dict[str, Any], float]:
    """Fit every grid point on train; keep the one with the best validation AP."""
    best: tuple[float, dict[str, Any], HistGradientBoostingClassifier] | None = None
    X_tr, y_tr = tables["train"][features], tables["train"]["y"]
    X_va, y_va = tables["val"][features], tables["val"]["y"]
    for hp in _grid(cfg):
        model = HistGradientBoostingClassifier(**hp, random_state=seed).fit(X_tr, y_tr)
        ap = float(average_precision_score(y_va, model.predict_proba(X_va)[:, 1]))
        if best is None or ap > best[0]:
            best = (ap, hp, model)
    if best is None:
        raise ValueError("empty hyperparameter grid")
    return best[2], best[1], best[0]


def f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> artifact.EvalMetrics:
    pred = scores >= threshold
    tp = int((pred & (y == 1)).sum())
    precision = tp / max(int(pred.sum()), 1)
    recall = tp / max(int(y.sum()), 1)
    k = max(1, round(BUDGET_FRACTION * len(y)))
    top = np.argsort(-scores, kind="stable")[:k]
    tp_budget = int(y[top].sum())
    return artifact.EvalMetrics(
        n=len(y),
        n_positive=int(y.sum()),
        prevalence=float(y.mean()),
        average_precision=float(average_precision_score(y, scores)),
        roc_auc=float(roc_auc_score(y, scores)),
        brier=float(brier_score_loss(y, scores)),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-12),
        budget_fraction=BUDGET_FRACTION,
        precision_at_budget=tp_budget / k,
        recall_at_budget=tp_budget / max(int(y.sum()), 1),
    )


def ap_by_volume(table: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    out = {}
    for volume, idx in table.groupby("ring_claims_per_month").indices.items():
        out[f"{volume:g}"] = float(average_precision_score(table["y"].to_numpy()[idx], scores[idx]))
    return out


def generator_settings(cfg: TrainConfig) -> dict[str, Any]:
    """Generator settings shared by every world (seed and regime knobs vary per world)."""
    from dataclasses import asdict

    from research.synth.generator import GeneratorConfig

    settings = asdict(GeneratorConfig(**dict(cfg.generator)))
    for key in ("seed", "ring_claims_per_month", "ring_density", "ring_shift"):
        settings.pop(key)
    return settings


def _git(*args: str) -> str:
    # Fixed argument list, no user input.
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def git_commit() -> str:
    try:
        sha, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}{'-dirty' if dirty else ''}"


def pick_examples(table: pd.DataFrame, scores: np.ndarray, seed: int) -> list[artifact.Example]:
    """Two held-out ring members and two other providers, drawn at random (not cherry-picked)."""
    rng = np.random.default_rng(seed)
    out = []
    for label, text in [(1, "Held-out provider in an active ring"), (0, "Held-out provider not in a ring")]:
        idx = rng.choice(np.flatnonzero(table["y"].to_numpy() == label), size=2, replace=False)
        for i in idx:
            row = table.iloc[int(i)]
            out.append(
                artifact.Example(
                    provider_id=str(row["provider_id"]),
                    description=text,
                    is_ring_member=bool(label),
                    features={f: round(float(row[f]), 6) for f in FEATURE_NAMES},
                )
            )
    return out


def train(cfg: TrainConfig, out_dir: Path, version: str, jobs: int, seed: int = 0) -> artifact.ModelMetadata:
    tables = build_tables(cfg, jobs)
    all_features = list(FEATURE_NAMES)
    model, hp, val_ap = select(tables, all_features, cfg, seed)
    ablation_model, ablation_hp, ablation_val_ap = select(tables, list(AGGREGATE_FEATURES), cfg, seed)

    y = {s: tables[s]["y"].to_numpy() for s in SPLITS}
    scores = {s: model.predict_proba(tables[s][all_features])[:, 1] for s in ("val", "test")}
    threshold = f1_threshold(y["val"], scores["val"])
    ablation_test = ablation_model.predict_proba(tables["test"][list(AGGREGATE_FEATURES)])[:, 1]

    target = out_dir / version
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / artifact.MODEL_FILE)
    worlds = cfg.worlds()
    gen = generator_settings(cfg)
    metadata = artifact.ModelMetadata(
        name="provider-gbm",
        version=version,
        created_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        git_commit=git_commit(),
        model_class="sklearn.ensemble.HistGradientBoostingClassifier",
        hyperparameters={**hp, "random_state": seed},
        selection=f"grid of {len(_grid(cfg))} settings, best validation average precision",
        features=[
            artifact.FeatureInfo(
                name=f.name,
                group=f.group,
                label=f.label,
                description=f.description,
                minimum=f.minimum,
                maximum=f.maximum,
            )
            for f in FEATURES
        ],
        threshold=threshold,
        threshold_rule="maximises F1 on the validation split",
        output="probability that the provider belongs to an active ring; SHAP values are in log-odds",
        training_data=artifact.TrainingData(
            source="synthetic: research/synth/generator.py (the paper's benchmark generator)",
            description=(
                f"{len(worlds)} synthetic worlds, each with {gen['n_patients']:,} patients, "
                f"{gen['n_doctors']} doctors and {gen['n_hospitals']} hospitals over {gen['n_periods']} "
                f"audit windows of {gen['period_months']} months, with legitimate claims, isolated upcoding "
                f"and {gen['rings_per_period']} new rings per window of {gen['ring_doctors']} doctors and "
                f"{gen['ring_patients']} recruited patients. The public provider-labelled data used in the "
                "paper is not redistributed here, so the served model is trained on synthetic data only."
            ),
            label="provider is a member of a ring active in the audit window",
            unit="provider x six-month audit window",
            regimes=cfg.regimes(),
            generator_config=gen,
            splits={
                s: artifact.SplitInfo(
                    world_seeds=[w[1] for w in worlds if w[0] == s],
                    n_rows=len(tables[s]),
                    n_providers=int(tables[s][["world_seed", "doctor_id"]].drop_duplicates().shape[0]),
                    n_positive=int(y[s].sum()),
                    sha256=table_sha256(tables[s]),
                )
                for s in SPLITS
            },
        ),
        metrics={s: evaluate(y[s], scores[s], threshold) for s in ("val", "test")},
        ablation=[
            artifact.AblationRow(
                feature_set="P+G (served)",
                features=all_features,
                hyperparameters=hp,
                validation_average_precision=val_ap,
                test_average_precision=float(average_precision_score(y["test"], scores["test"])),
                test_roc_auc=float(roc_auc_score(y["test"], scores["test"])),
                test_average_precision_by_volume=ap_by_volume(tables["test"], scores["test"]),
            ),
            artifact.AblationRow(
                feature_set="P (aggregates only)",
                features=list(AGGREGATE_FEATURES),
                hyperparameters=ablation_hp,
                validation_average_precision=ablation_val_ap,
                test_average_precision=float(average_precision_score(y["test"], ablation_test)),
                test_roc_auc=float(roc_auc_score(y["test"], ablation_test)),
                test_average_precision_by_volume=ap_by_volume(tables["test"], ablation_test),
            ),
        ],
        library_versions={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        model_sha256=artifact.sha256_file(target / artifact.MODEL_FILE),
        reference_rows=min(REFERENCE_ROWS, len(tables["train"])),
        examples=pick_examples(tables["test"], scores["test"], seed),
    )
    reference = tables["train"].sample(n=metadata.reference_rows, random_state=seed)
    artifact.save(target, model, metadata, reference)
    return metadata


def export_samples(cfg: TrainConfig, out: Path) -> None:
    """Demo CSVs: one held-out window to score, and a window from a shifted population for the drift view."""
    out.mkdir(parents=True, exist_ok=True)
    overrides = dict(cfg.generator)
    holdout = world_table(cfg.worlds()[-1][1], cfg.worlds()[-1][2], overrides)
    holdout = holdout[holdout["period"] == holdout["period"].max()]
    holdout[["provider_id", *FEATURE_NAMES]].to_csv(out / "providers_holdout.csv", index=False, float_format="%.6g")
    # Shifted population: patients use care twice as often and isolated upcoding is three times as common.
    shifted = world_table(
        cfg.base_seed + 9001, cfg.regimes()[-1], {**overrides, "legit_rate_mean": 6.0, "isolated_rate": 0.09}
    )
    shifted = shifted[shifted["period"] == shifted["period"].max()]
    shifted[["provider_id", *FEATURE_NAMES]].to_csv(out / "providers_shifted.csv", index=False, float_format="%.6g")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="artifact root; the version is a subfolder")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="tiny configuration for tests")
    parser.add_argument("--samples", type=Path, default=None, help="also write demo CSVs to this folder")
    args = parser.parse_args(argv)
    cfg = SMOKE if args.smoke else TrainConfig()
    meta = train(cfg, args.out, args.version, args.jobs)
    if args.samples is not None:
        export_samples(cfg, args.samples)
    test = meta.metrics["test"]
    summary = {
        "artifact": str(args.out / args.version),
        "test_average_precision": round(test.average_precision, 4),
        "test_roc_auc": round(test.roc_auc, 4),
        "threshold": round(meta.threshold, 4),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
