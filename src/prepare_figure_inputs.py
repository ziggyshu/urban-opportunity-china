from __future__ import annotations

import heapq
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm

import build_skill_network as base
from settings import (
    BASE_ANALYSIS_DIR,
    DISPLAY_CLUSTER_COUNT,
    FIGURE_INPUT_DIR,
    MINIMUM_CITY_POSTINGS,
)


SOURCE_DIR = BASE_ANALYSIS_DIR
OUTPUT_DIR = FIGURE_INPUT_DIR
RAW_POSTING_THRESHOLD = MINIMUM_CITY_POSTINGS
DISPLAY_CLUSTERS = DISPLAY_CLUSTER_COUNT


def build_raw_display_edges(
    aggregate: sqlite3.Connection,
    vocabulary: pd.DataFrame,
) -> pd.DataFrame:
    max_skill_id = int(vocabulary["skill_id"].max())
    raw_frequency = np.zeros(max_skill_id + 1, dtype=float)
    display_cluster = np.full(max_skill_id + 1, -1, dtype=int)
    for row in vocabulary.itertuples(index=False):
        raw_frequency[int(row.skill_id)] = float(row.raw_postings)
        display_cluster[int(row.skill_id)] = int(row.display_cluster_id)

    heaps: list[list[tuple[float, int, int]]] = [
        [] for _ in range(max_skill_id + 1)
    ]
    rows = aggregate.execute(
        """
        SELECT skill_i, skill_j, raw_n
        FROM pair_counts
        WHERE raw_n >= ?
        """,
        (base.MIN_PAIR_POSTINGS,),
    )
    for left, right, raw_n in rows:
        denominator = math.sqrt(raw_frequency[left] * raw_frequency[right])
        if denominator <= 0:
            continue
        similarity = float(raw_n) / denominator
        for source, target in ((left, right), (right, left)):
            item = (similarity, target, int(raw_n))
            if len(heaps[source]) < base.KNN_EDGES:
                heapq.heappush(heaps[source], item)
            elif similarity > heaps[source][0][0]:
                heapq.heapreplace(heaps[source], item)

    skill_graph = nx.Graph()
    skill_graph.add_nodes_from(range(max_skill_id + 1))
    for left, heap in enumerate(heaps):
        for similarity, right, raw_n in heap:
            if skill_graph.has_edge(left, right):
                if similarity > skill_graph[left][right]["weight"]:
                    skill_graph[left][right].update(
                        weight=similarity,
                        raw_n=raw_n,
                    )
            else:
                skill_graph.add_edge(
                    left,
                    right,
                    weight=similarity,
                    raw_n=raw_n,
                )

    totals: defaultdict[tuple[int, int], float] = defaultdict(float)
    for left, right, values in skill_graph.edges(data=True):
        first = display_cluster[left]
        second = display_cluster[right]
        if first < 0 or second < 0 or first == second:
            continue
        key = tuple(sorted((int(first), int(second))))
        totals[key] += float(values["weight"])
    return pd.DataFrame(
        [
            {"source": source, "target": target, "weight": weight}
            for (source, target), weight in totals.items()
        ]
    )


def fit_raw_scaling(cities: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = cities.copy()
    valid = (result["population_10k"] > 0) & (result["raw_jobs"] > 0)
    model_data = result.loc[valid]
    design = sm.add_constant(np.log(model_data["population_10k"]))
    model = sm.OLS(np.log(model_data["raw_jobs"]), design).fit(cov_type="HC3")
    prediction = model.predict(
        sm.add_constant(np.log(result.loc[valid, "population_10k"]))
    )
    result["analysis_included"] = valid
    result["scaling_residual"] = np.nan
    result.loc[valid, "scaling_residual"] = (
        np.log(result.loc[valid, "raw_jobs"]) - prediction
    )
    residuals = result.loc[valid, "scaling_residual"]
    result["residual_z"] = (
        result["scaling_residual"] - residuals.mean()
    ) / residuals.std(ddof=1)
    interval = model.conf_int()
    regression = pd.DataFrame(
        [
            {
                "term": "const",
                "coefficient": model.params.iloc[0],
                "std_error_hc3": model.bse.iloc[0],
                "p_value": model.pvalues.iloc[0],
                "ci_low": interval.iloc[0, 0],
                "ci_high": interval.iloc[0, 1],
                "r_squared": model.rsquared,
                "n_cities": int(valid.sum()),
                "raw_posting_threshold": RAW_POSTING_THRESHOLD,
            },
            {
                "term": "population_10k",
                "coefficient": model.params.iloc[1],
                "std_error_hc3": model.bse.iloc[1],
                "p_value": model.pvalues.iloc[1],
                "ci_low": interval.iloc[1, 0],
                "ci_high": interval.iloc[1, 1],
                "r_squared": np.nan,
                "n_cities": np.nan,
                "raw_posting_threshold": RAW_POSTING_THRESHOLD,
            },
        ]
    )
    return result, regression


def area_diagnostics(cities: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    demand = cities["raw_jobs"].to_numpy(float)
    for exponent in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        raw_area = demand**exponent
        for floor_quantile in [0.00, 0.05, 0.10]:
            floor = float(np.quantile(raw_area, floor_quantile))
            area = np.maximum(raw_area, floor)
            side = np.sqrt(area / area.sum())
            rows.append(
                {
                    "area_exponent": exponent,
                    "floor_quantile": floor_quantile,
                    "floor_area_raw": floor,
                    "largest_area_share": area.max() / area.sum(),
                    "largest_to_median_side": side.max() / np.median(side),
                    "largest_to_smallest_side": side.max() / side.min(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    population = base.load_population()
    matcher = base.CityMatcher(population)
    source_cities = pd.read_csv(SOURCE_DIR / "city_metrics_display.csv")
    if source_cities["city_cn"].tolist() != population["city_cn"].tolist():
        raise RuntimeError("Population and city metric row order differ")

    vocabulary = pd.read_csv(SOURCE_DIR / "skill_vocabulary_display.csv")
    skill_to_id = dict(
        zip(vocabulary["skill"], vocabulary["skill_id"].astype(int))
    )
    display_assignment = np.full(
        int(vocabulary["skill_id"].max()) + 1,
        -1,
        dtype=int,
    )
    display_assignment[vocabulary["skill_id"].astype(int)] = (
        vocabulary["display_cluster_id"].astype(int)
    )

    connection = base.database_connection(base.DB_PATH)
    month_weights = {month: 1.0 for month in range(1, 13)}
    city_clusters, city_jobs, cluster_demand, _, salary_summary = (
        base.pass_three_city_clusters(
            connection,
            matcher,
            skill_to_id,
            display_assignment,
            month_weights,
            DISPLAY_CLUSTERS,
        )
    )
    connection.close()

    match_log = pd.read_csv(SOURCE_DIR / "city_match_log.csv")
    threshold_counts = (
        match_log.loc[match_log["matched_city_count"].eq(1)]
        .groupby("matched_cities", as_index=False)["posting_count"]
        .sum()
        .rename(
            columns={
                "matched_cities": "city_cn",
                "posting_count": "raw_postings",
            }
        )
    )

    cities = source_cities[
        ["city_cn", "city_en", "population_10k", "x_geo", "y_geo"]
    ].copy()
    cities["raw_jobs"] = city_jobs
    cluster_totals = city_clusters.sum(axis=1, keepdims=True)
    cluster_shares = np.divide(
        city_clusters,
        cluster_totals,
        out=np.zeros_like(city_clusters),
        where=cluster_totals > 0,
    )
    clusters = pd.read_csv(SOURCE_DIR / "skill_clusters_display.csv")
    family_ids = clusters.set_index("cluster_id")["family_id"].astype(int)
    family_shares = np.zeros((len(cities), 7), dtype=float)
    for cluster_id in range(DISPLAY_CLUSTERS):
        cities[f"cluster_{cluster_id:02d}_share"] = cluster_shares[:, cluster_id]
        family_shares[:, family_ids.loc[cluster_id]] += cluster_shares[:, cluster_id]
    for family_id in range(7):
        cities[f"family_{family_id:02d}_share"] = family_shares[:, family_id]

    cities = cities.merge(threshold_counts, on="city_cn", how="left")
    cities["raw_postings"] = cities["raw_postings"].fillna(0).astype(int)
    cities["city100_included"] = cities["raw_postings"] >= RAW_POSTING_THRESHOLD
    cities["exclusion_reason"] = np.where(
        cities["city100_included"],
        "",
        f"Raw deduplicated postings < {RAW_POSTING_THRESHOLD}",
    )
    retained = cities.loc[cities["city100_included"]].copy()
    retained, regression = fit_raw_scaling(retained)

    aggregate = base.database_connection(base.AGG_DB_PATH)
    raw_edges = build_raw_display_edges(aggregate, vocabulary)
    aggregate.close()
    network = nx.Graph()
    network.add_nodes_from(range(DISPLAY_CLUSTERS))
    for edge in raw_edges.itertuples(index=False):
        network.add_edge(
            int(edge.source),
            int(edge.target),
            weight=float(edge.weight),
        )
    positions = nx.spring_layout(
        network,
        seed=base.SEED,
        weight="weight",
        iterations=500,
        k=0.55,
    )

    clusters["raw_demand_all"] = cluster_demand
    clusters["raw_demand"] = city_clusters[
        cities["city100_included"].to_numpy(bool)
    ].sum(axis=0)
    clusters["median_monthly_salary"] = salary_summary[0]
    clusters["salary_observation_count"] = salary_summary[1]
    clusters["x"] = [positions[index][0] for index in range(DISPLAY_CLUSTERS)]
    clusters["y"] = [positions[index][1] for index in range(DISPLAY_CLUSTERS)]

    retained.to_csv(
        OUTPUT_DIR / "city_metrics_city100_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cities[
        [
            "city_cn",
            "city_en",
            "raw_postings",
            "raw_jobs",
            "city100_included",
            "exclusion_reason",
        ]
    ].to_csv(
        OUTPUT_DIR / "city_exclusion_audit_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    clusters.to_csv(
        OUTPUT_DIR / "skill_clusters_city100_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    raw_edges.to_csv(
        OUTPUT_DIR / "cluster_edges_city100_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    regression.to_csv(
        OUTPUT_DIR / "population_scaling_city100_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    area_diagnostics(retained).to_csv(
        OUTPUT_DIR / "area_exponent_diagnostics_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    coefficient = regression.loc[
        regression["term"].eq("population_10k"), "coefficient"
    ].iloc[0]
    print(
        "RAW_CITY100_PREPARATION_COMPLETE "
        f"retained={len(retained)} "
        f"raw_jobs={retained['raw_jobs'].sum():.2f} "
        f"clusters={len(clusters)} "
        f"edges={len(raw_edges)} "
        f"scaling_exponent={coefficient:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
