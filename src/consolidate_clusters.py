from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm

from settings import BASE_ANALYSIS_DIR


INPUT_DIR = BASE_ANALYSIS_DIR
MIN_MODEL_JOBS = 1_000.0
SEED = 20260730

TOP_CLUSTER_LABELS = {
    1: "Frontline services & delivery",
    2: "Sales & real estate",
    0: "Production & assembly",
    14: "Design, construction & market operations",
    10: "Industrial engineering & automation",
    7: "Finance, legal & corporate administration",
    4: "Digital media & live commerce",
    11: "Software development & IT",
    9: "Education & training",
    12: "Quality & production management",
    5: "International trade & cross-border commerce",
    3: "Freight & commercial driving",
    15: "Healthcare & medical sales",
    6: "Human resources & recruitment",
    17: "Facilities & technical support",
    8: "Warehousing & enterprise systems",
    19: "Automotive services & engineering",
    16: "Ride-hailing & passenger driving",
    13: "Security & venue operations",
    18: "Renewable energy operations",
}

FAMILY_LABELS = [
    "Local services & mobility",
    "Sales, media & trade",
    "Manufacturing & engineering",
    "Business operations",
    "Digital & design",
    "Education & health",
    "Specialised occupations",
]

OLD_CLUSTER_TO_FAMILY = {
    1: 0,
    3: 0,
    16: 0,
    13: 0,
    2: 1,
    4: 1,
    5: 1,
    0: 2,
    10: 2,
    12: 2,
    19: 2,
    18: 2,
    17: 2,
    7: 3,
    6: 3,
    8: 3,
    14: 4,
    11: 4,
    9: 5,
    15: 5,
}


def unique_terms(values: list[str], limit: int = 12) -> str:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        for term in str(value).split(" | "):
            term = term.strip()
            if term and term not in seen:
                result.append(term)
                seen.add(term)
            if len(result) >= limit:
                return " | ".join(result)
    return " | ".join(result)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    values = values[valid]
    weights = weights[valid]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    return float(values[np.searchsorted(np.cumsum(weights), weights.sum() / 2)])


def main() -> None:
    clusters = pd.read_csv(INPUT_DIR / "skill_clusters.csv")
    edges = pd.read_csv(INPUT_DIR / "cluster_edges.csv")
    cities = pd.read_csv(INPUT_DIR / "city_metrics.csv")
    vocabulary = pd.read_csv(INPUT_DIR / "skill_vocabulary.csv")

    ranked = clusters.sort_values("weighted_demand", ascending=False).reset_index(drop=True)
    top_old_ids = ranked.head(20)["cluster_id"].astype(int).tolist()
    expected = set(TOP_CLUSTER_LABELS)
    if set(top_old_ids) != expected:
        raise RuntimeError(f"Top-cluster set changed: {top_old_ids}")

    old_to_display = {old_id: rank for rank, old_id in enumerate(top_old_ids)}
    long_tail_id = 20
    for old_id in clusters["cluster_id"].astype(int):
        old_to_display.setdefault(old_id, long_tail_id)

    display_rows: list[dict[str, object]] = []
    for display_id in range(21):
        old_ids = [
            old_id for old_id, target in old_to_display.items() if target == display_id
        ]
        subset = clusters.loc[clusters["cluster_id"].isin(old_ids)].sort_values(
            "weighted_demand", ascending=False
        )
        if display_id < long_tail_id:
            old_id = old_ids[0]
            label = TOP_CLUSTER_LABELS[old_id]
            family_id = OLD_CLUSTER_TO_FAMILY[old_id]
        else:
            label = "Specialised long-tail occupations"
            family_id = 6
        display_rows.append(
            {
                "cluster_id": display_id,
                "family_id": family_id,
                "family_label": FAMILY_LABELS[family_id],
                "label": label,
                "source_cluster_ids": " | ".join(map(str, sorted(old_ids))),
                "top_skills": unique_terms(subset["top_skills"].tolist()),
                "top_titles": unique_terms(subset["top_titles"].tolist()),
                "skill_count": int(subset["skill_count"].sum()),
                "weighted_demand": float(subset["weighted_demand"].sum()),
                "median_monthly_salary": weighted_median(
                    subset["median_monthly_salary"].to_numpy(float),
                    subset["salary_observation_weight"].to_numpy(float),
                ),
                "salary_observation_weight": float(
                    subset["salary_observation_weight"].sum()
                ),
            }
        )
    display_clusters = pd.DataFrame(display_rows)

    edge_totals: dict[tuple[int, int], float] = defaultdict(float)
    for edge in edges.itertuples(index=False):
        source = old_to_display[int(edge.source)]
        target = old_to_display[int(edge.target)]
        if source == target:
            continue
        key = tuple(sorted((source, target)))
        edge_totals[key] += float(edge.weight)
    display_edges = pd.DataFrame(
        [
            {"source": source, "target": target, "weight": weight}
            for (source, target), weight in edge_totals.items()
        ]
    )

    graph = nx.Graph()
    graph.add_nodes_from(range(21))
    for edge in display_edges.itertuples(index=False):
        graph.add_edge(int(edge.source), int(edge.target), weight=float(edge.weight))
    positions = nx.spring_layout(
        graph,
        seed=SEED,
        weight="weight",
        iterations=500,
        k=0.55,
    )
    display_clusters["x"] = [positions[index][0] for index in range(21)]
    display_clusters["y"] = [positions[index][1] for index in range(21)]

    base_columns = [
        "city_cn",
        "city_en",
        "population_10k",
        "x_geo",
        "y_geo",
        "weighted_jobs",
    ]
    display_cities = cities[base_columns].copy()
    for display_id in range(21):
        old_ids = [
            old_id for old_id, target in old_to_display.items() if target == display_id
        ]
        columns = [f"cluster_{old_id:02d}_share" for old_id in old_ids]
        display_cities[f"cluster_{display_id:02d}_share"] = cities[columns].sum(axis=1)
    for family_id in range(7):
        cluster_ids = display_clusters.loc[
            display_clusters["family_id"] == family_id, "cluster_id"
        ].astype(int)
        columns = [f"cluster_{cluster_id:02d}_share" for cluster_id in cluster_ids]
        display_cities[f"family_{family_id:02d}_share"] = display_cities[columns].sum(
            axis=1
        )

    included = (
        (display_cities["population_10k"] > 0)
        & (display_cities["weighted_jobs"] >= MIN_MODEL_JOBS)
    )
    model_data = display_cities.loc[included]
    design = sm.add_constant(np.log(model_data["population_10k"]))
    model = sm.OLS(np.log(model_data["weighted_jobs"]), design).fit(cov_type="HC3")
    display_cities["analysis_included"] = included
    display_cities["scaling_residual"] = np.nan
    positive = (
        (display_cities["population_10k"] > 0)
        & (display_cities["weighted_jobs"] > 0)
    )
    prediction = model.predict(
        sm.add_constant(np.log(display_cities.loc[positive, "population_10k"]))
    )
    display_cities.loc[positive, "scaling_residual"] = (
        np.log(display_cities.loc[positive, "weighted_jobs"]) - prediction
    )
    included_residual = display_cities.loc[included, "scaling_residual"]
    residual_mean = float(included_residual.mean())
    residual_std = float(included_residual.std(ddof=1))
    display_cities["residual_z"] = (
        display_cities["scaling_residual"] - residual_mean
    ) / residual_std

    regression = pd.DataFrame(
        [
            {
                "term": "const",
                "coefficient": model.params.iloc[0],
                "std_error_hc3": model.bse.iloc[0],
                "p_value": model.pvalues.iloc[0],
                "ci_low": model.conf_int().iloc[0, 0],
                "ci_high": model.conf_int().iloc[0, 1],
                "r_squared": model.rsquared,
                "n_cities": int(included.sum()),
                "minimum_month_standardised_jobs": MIN_MODEL_JOBS,
            },
            {
                "term": "population_10k",
                "coefficient": model.params.iloc[1],
                "std_error_hc3": model.bse.iloc[1],
                "p_value": model.pvalues.iloc[1],
                "ci_low": model.conf_int().iloc[1, 0],
                "ci_high": model.conf_int().iloc[1, 1],
                "r_squared": np.nan,
                "n_cities": np.nan,
                "minimum_month_standardised_jobs": MIN_MODEL_JOBS,
            },
        ]
    )

    vocabulary["display_cluster_id"] = (
        vocabulary["cluster_id"].map(old_to_display).fillna(long_tail_id).astype(int)
    )
    family_lookup = display_clusters.set_index("cluster_id")["family_id"].to_dict()
    vocabulary["display_family_id"] = vocabulary["display_cluster_id"].map(family_lookup)

    family_frame = pd.DataFrame(
        {"family_id": range(7), "family_label": FAMILY_LABELS}
    )
    display_clusters.to_csv(
        INPUT_DIR / "skill_clusters_display.csv", index=False, encoding="utf-8-sig"
    )
    display_edges.to_csv(
        INPUT_DIR / "cluster_edges_display.csv", index=False, encoding="utf-8-sig"
    )
    display_cities.to_csv(
        INPUT_DIR / "city_metrics_display.csv", index=False, encoding="utf-8-sig"
    )
    vocabulary.to_csv(
        INPUT_DIR / "skill_vocabulary_display.csv", index=False, encoding="utf-8-sig"
    )
    regression.to_csv(
        INPUT_DIR / "population_scaling_regression_display.csv",
        index=False,
        encoding="utf-8-sig",
    )
    family_frame.to_csv(
        INPUT_DIR / "skill_families_display.csv", index=False, encoding="utf-8-sig"
    )
    print(
        "CONSOLIDATION_COMPLETE "
        f"display_clusters={len(display_clusters)} "
        f"top20_coverage={ranked.head(20)['weighted_demand'].sum()/ranked['weighted_demand'].sum():.6f} "
        f"model_cities={included.sum()} "
        f"exponent={model.params.iloc[1]:.4f}"
    )


if __name__ == "__main__":
    main()
