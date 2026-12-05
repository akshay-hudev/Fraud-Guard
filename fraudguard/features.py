"""Provider-level features computed from one audit window of claims.

The unit of prediction is a provider in an audit window (the paper analyses
each window on its own, so count features keep the same meaning in every
split). Two feature groups are produced, both label-free:

* ``P`` provider aggregates: volume, amounts, procedures and the profile of
  the provider's patients (these mirror the "provider aggregates" of the
  public-data experiment in ``research/realdata/kaggle.py``).
* ``G`` shared-patient graph features from the provider x patient incidence
  matrix: how many other providers share patients with this one and how
  strongly (the same construction as ``_overlap_features`` in
  ``research/realdata/kaggle.py``, plus a count of providers that share at
  least two patients, which is what makes dense collusive rings visible).

The same function is used to build the training table and the reference
window for drift monitoring, so the definitions cannot diverge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

FeatureGroup = Literal["P", "G"]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: FeatureGroup
    label: str
    description: str
    minimum: float
    maximum: float


# Bounds are physical limits (shares in [0, 1], non-negative counts) widened
# to values no real audit window would exceed; they reject garbage input, they
# are not outlier filters.
FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("log_n_claims", "P", "Claims (log)", "log(1 + claims filed by the provider in the window)", 0, 15),
    FeatureSpec("log_n_patients", "P", "Patients (log)", "log(1 + distinct patients billed)", 0, 15),
    FeatureSpec("claims_per_patient", "P", "Claims per patient", "Claims divided by distinct patients", 1, 1000),
    FeatureSpec("inpatient_share", "P", "Inpatient share", "Share of claims that are inpatient stays", 0, 1),
    FeatureSpec("mean_log_amount", "P", "Mean log amount", "Mean of log(claim amount)", 0, 20),
    FeatureSpec(
        "std_log_amount", "P", "SD of log amount", "Standard deviation of log(claim amount); 0 for one claim", 0, 10
    ),
    FeatureSpec("max_log_amount", "P", "Max log amount", "Largest log(claim amount)", 0, 20),
    FeatureSpec(
        "amount_vs_specialty",
        "P",
        "Amount vs specialty",
        "Mean log amount minus the mean log amount of all claims of the same specialty in the window",
        -20,
        20,
    ),
    FeatureSpec("mean_procedures", "P", "Procedures per claim", "Mean number of procedures per claim", 0, 100),
    FeatureSpec(
        "patient_mean_claims",
        "P",
        "Patient utilisation",
        "Mean number of claims (with any provider) filed by the provider's patients in the window",
        1,
        1000,
    ),
    FeatureSpec("patient_mean_age", "P", "Patient mean age", "Mean age of the provider's patients", 0, 120),
    FeatureSpec(
        "patient_mean_chronic",
        "P",
        "Patient chronic conditions",
        "Mean number of chronic conditions of the provider's patients",
        0,
        30,
    ),
    FeatureSpec(
        "log_n_coproviders",
        "G",
        "Co-providers (log)",
        "log(1 + other providers that share at least one patient)",
        0,
        15,
    ),
    FeatureSpec(
        "log_n_strong_coproviders",
        "G",
        "Strong co-providers (log)",
        "log(1 + other providers that share at least two patients)",
        0,
        15,
    ),
    FeatureSpec(
        "max_jaccard",
        "G",
        "Max patient overlap",
        "Largest Jaccard overlap between this provider's patient set and another provider's",
        0,
        1,
    ),
    FeatureSpec(
        "shared_patient_share",
        "G",
        "Shared-patient share",
        "Share of the provider's patients who also see another provider",
        0,
        1,
    ),
    FeatureSpec(
        "mean_patient_degree",
        "G",
        "Providers per patient",
        "Mean number of distinct providers seen by the provider's patients",
        1,
        1000,
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
AGGREGATE_FEATURES: tuple[str, ...] = tuple(f.name for f in FEATURES if f.group == "P")
GRAPH_FEATURES: tuple[str, ...] = tuple(f.name for f in FEATURES if f.group == "G")

# Columns of a claims window, one row per claim.
CLAIM_COLUMNS: tuple[str, ...] = (
    "provider_id",
    "patient_id",
    "claim_amount",
    "num_procedures",
    "inpatient",
    "provider_specialty",
    "patient_age",
    "patient_chronic_count",
)


def _incidence(rows: pd.Series, cols: pd.Series, row_index: pd.Index, col_index: pd.Index) -> sp.csr_matrix:
    r = row_index.get_indexer(pd.Index(rows))
    k = col_index.get_indexer(pd.Index(cols))
    m = sp.csr_matrix((np.ones(len(r)), (r, k)), shape=(len(row_index), len(col_index)))
    m.data[:] = 1.0  # binary: duplicate (provider, patient) pairs count once
    return m


def graph_features(B: sp.csr_matrix) -> pd.DataFrame:
    """Shared-patient statistics for each row (provider) of a provider x patient incidence matrix."""
    C = (B @ B.T).tocsr()
    deg = np.asarray(B.sum(1)).ravel()
    C.setdiag(0)
    C.eliminate_zeros()
    coo = C.tocoo()
    n_co = np.bincount(coo.row, minlength=B.shape[0])
    n_strong = np.bincount(coo.row, weights=(coo.data >= 2).astype(float), minlength=B.shape[0])
    jac = coo.data / (deg[coo.row] + deg[coo.col] - coo.data)
    max_j = np.zeros(B.shape[0])
    np.maximum.at(max_j, coo.row, jac)
    col_deg = np.asarray(B.sum(0)).ravel()
    shared = np.asarray(B @ (col_deg > 1).astype(float)).ravel() / np.maximum(deg, 1)
    mean_col_deg = np.asarray(B @ col_deg).ravel() / np.maximum(deg, 1)
    return pd.DataFrame(
        {
            "log_n_coproviders": np.log1p(n_co),
            "log_n_strong_coproviders": np.log1p(n_strong),
            "max_jaccard": max_j,
            "shared_patient_share": shared,
            "mean_patient_degree": mean_col_deg,
        }
    )


def provider_features(claims: pd.DataFrame) -> pd.DataFrame:
    """Return one row per provider (index ``provider_id``, sorted) with every column of ``FEATURE_NAMES``.

    ``claims`` holds every claim of one audit window with the columns in ``CLAIM_COLUMNS``.
    """
    missing = [col for col in CLAIM_COLUMNS if col not in claims.columns]
    if missing:
        raise ValueError(f"claims window is missing columns: {missing}")
    if len(claims) == 0:
        raise ValueError("claims window is empty")
    if (claims["claim_amount"] <= 0).any():
        raise ValueError("claim_amount must be positive")

    c = claims.loc[:, list(CLAIM_COLUMNS)].copy()
    c["log_amount"] = np.log(c["claim_amount"].astype(float))
    c["patient_n_claims"] = c.groupby("patient_id")["patient_id"].transform("size")
    spec_mean = c.groupby("provider_specialty")["log_amount"].transform("mean")
    c["amount_vs_spec"] = c["log_amount"] - spec_mean

    g = c.groupby("provider_id", sort=True)
    n_claims = g.size()
    n_patients = g["patient_id"].nunique()
    # Patient profile: one row per (provider, patient) so frequent visitors are not over-weighted.
    pairs = c.drop_duplicates(["provider_id", "patient_id"]).groupby("provider_id", sort=True)
    P = pd.DataFrame(
        {
            "log_n_claims": np.log1p(n_claims),
            "log_n_patients": np.log1p(n_patients),
            "claims_per_patient": n_claims / n_patients,
            "inpatient_share": g["inpatient"].mean(),
            "mean_log_amount": g["log_amount"].mean(),
            "std_log_amount": g["log_amount"].std(ddof=0),
            "max_log_amount": g["log_amount"].max(),
            "amount_vs_specialty": g["amount_vs_spec"].mean(),
            "mean_procedures": g["num_procedures"].mean(),
            "patient_mean_claims": pairs["patient_n_claims"].mean(),
            "patient_mean_age": pairs["patient_age"].mean(),
            "patient_mean_chronic": pairs["patient_chronic_count"].mean(),
        }
    )

    providers = pd.Index(P.index)
    patients = pd.Index(np.sort(c["patient_id"].unique()))
    pp = c[["provider_id", "patient_id"]].drop_duplicates()
    G = graph_features(_incidence(pp["provider_id"], pp["patient_id"], providers, patients))
    G.index = providers
    out = pd.concat([P, G], axis=1)[list(FEATURE_NAMES)].astype(float)
    out.index.name = "provider_id"
    return out
