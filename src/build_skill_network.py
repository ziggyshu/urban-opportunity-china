from __future__ import annotations

import ast
import csv
import heapq
import math
import os
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import psutil
import statsmodels.api as sm
from openpyxl import load_workbook
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

from settings import (
    AGGREGATE_DATABASE_PATH,
    BASE_ANALYSIS_DIR,
    CITY_BOUNDARY_PATH,
    JOBS_DATABASE_PATH,
    POPULATION_PATH,
    WORK_DIR,
)


OUTPUT_DIR = BASE_ANALYSIS_DIR
DB_PATH = JOBS_DATABASE_PATH
AGG_DB_PATH = AGGREGATE_DATABASE_PATH
CITY_SHP = CITY_BOUNDARY_PATH

SEED = 20260730
MIN_SKILL_POSTINGS = 500
MIN_SKILL_CITIES = 20
MIN_PAIR_POSTINGS = 100
KNN_EDGES = 10
TARGET_CLUSTERS = 21
TOP_FAMILIES = 7
REPORT_EVERY = 500_000
LOCAL_FLUSH_EVERY = 50_000
WARN_RSS_GB = 4.0
ABORT_RSS_GB = 6.0

SPLIT_SKILLS = re.compile(r"[,，、;；|•·\n\r\t]+")
SPLIT_LOCATIONS = re.compile(r"[,，、;；|/]+")
SALARY_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*[-~—–至到]\s*(\d+(?:\.\d+)?)")
CITY_SUFFIXES = (
    "壮族苗族自治州",
    "藏族羌族自治州",
    "蒙古族藏族自治州",
    "哈尼族彝族自治州",
    "傣族景颇族自治州",
    "布依族苗族自治州",
    "苗族侗族自治州",
    "朝鲜族自治州",
    "蒙古自治州",
    "藏族自治州",
    "彝族自治州",
    "自治州",
    "地区",
    "市",
    "盟",
)


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def check_memory(stage: str) -> None:
    value = rss_gb()
    if value >= ABORT_RSS_GB:
        raise MemoryError(f"{stage}: RSS {value:.2f} GB exceeded {ABORT_RSS_GB:.1f} GB")
    if value >= WARN_RSS_GB:
        print(f"MEMORY_WARNING stage={stage} rss_gb={value:.2f}", flush=True)


def normalize_space(value: object) -> str:
    return re.sub(r"\s+", " ", "" if value is None else str(value)).strip()


def normalize_city_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", normalize_space(value))
    return re.sub(r"\s+", "", text)


def city_stem(name: str) -> str:
    for suffix in CITY_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix) + 1:
            return name[: -len(suffix)]
    return name


def load_population() -> pd.DataFrame:
    workbook = load_workbook(POPULATION_PATH, read_only=True, data_only=True)
    sheet = workbook["Sheet1"]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    frame = pd.DataFrame(rows, columns=["city_cn", "city_en", "population_10k"])
    frame = frame.dropna(subset=["city_cn", "population_10k"]).copy()
    frame["city_cn"] = frame["city_cn"].map(normalize_city_text)
    frame["city_en"] = frame["city_en"].map(normalize_space)
    frame["population_10k"] = pd.to_numeric(frame["population_10k"], errors="coerce")
    frame = frame.dropna(subset=["population_10k"]).drop_duplicates("city_cn")
    return frame.reset_index(drop=True)


class CityMatcher:
    def __init__(self, population: pd.DataFrame):
        self.population = population
        self.exact = {name: i for i, name in enumerate(population["city_cn"])}
        stem_map: dict[str, list[int]] = defaultdict(list)
        for index, name in enumerate(population["city_cn"]):
            stem_map[city_stem(name)].append(index)
        self.unique_stems = {
            stem: indices[0]
            for stem, indices in stem_map.items()
            if len(indices) == 1 and len(stem) >= 2
        }
        self.sorted_stems = sorted(self.unique_stems, key=len, reverse=True)
        self.cache: dict[str, tuple[int, ...]] = {}

    def match(self, raw: object) -> tuple[int, ...]:
        text = normalize_city_text(raw)
        if text in self.cache:
            return self.cache[text]
        if not text or text in {"全国", "不限", "中国", "海外"}:
            self.cache[text] = ()
            return ()

        matches: list[int] = []
        parts = [part for part in SPLIT_LOCATIONS.split(text) if part]
        for part in parts:
            if part in self.exact:
                matches.append(self.exact[part])
                continue
            stripped = re.sub(
                r"^(?:[^省]{2,12}省|[^区]{2,16}自治区|北京市|天津市|上海市|重庆市)",
                "",
                part,
            )
            if stripped in self.exact:
                matches.append(self.exact[stripped])
                continue
            candidate_texts = [part, stripped]
            found = None
            for candidate in candidate_texts:
                for stem in self.sorted_stems:
                    if stem in candidate:
                        found = self.unique_stems[stem]
                        break
                if found is not None:
                    break
            if found is not None:
                matches.append(found)
        result = tuple(dict.fromkeys(matches))
        self.cache[text] = result
        return result


def normalize_skill(value: object) -> str:
    text = unicodedata.normalize("NFKC", normalize_space(value)).strip(" \"'[](){}")
    text = re.sub(r"^(?:熟练掌握|熟练使用|熟悉掌握|掌握|熟悉|具备|了解)\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if re.search(r"[A-Za-z]", text):
        text = text.lower()
    return text


def parse_skills(raw: object) -> tuple[str, ...]:
    text = normalize_space(raw)
    if not text:
        return ()
    values: list[object] | None = None
    if text[:1] in "[({" and text[-1:] in "])}":
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                values = list(parsed)
        except (ValueError, SyntaxError):
            values = None
    if values is None:
        values = SPLIT_SKILLS.split(text.strip("[](){}"))
    skills = []
    for value in values:
        skill = normalize_skill(value)
        if not skill or len(skill) < 2 or len(skill) > 40:
            continue
        if skill in {"不限", "无要求", "其他", "无", "若干", "暂无"}:
            continue
        if re.fullmatch(r"[\d\W_]+", skill):
            continue
        skills.append(skill)
    return tuple(dict.fromkeys(skills[:30]))


def parse_salary(raw: object) -> float | None:
    text = unicodedata.normalize("NFKC", normalize_space(raw))
    match = SALARY_RANGE.search(text)
    if not match:
        return None
    low, high = float(match.group(1)), float(match.group(2))
    if high < low or low <= 0:
        return None
    if high <= 100:
        low *= 1000
        high *= 1000
    if low < 1000 or high > 200000 or high / low > 20:
        return None
    return (low + high) / 2


def database_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=120)
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA mmap_size=0")
    return connection


def read_month_weights(connection: sqlite3.Connection) -> tuple[dict[int, float], dict[int, int]]:
    rows = connection.execute(
        "SELECT month, COUNT(*) FROM jobs GROUP BY month ORDER BY month"
    ).fetchall()
    counts = {int(month): int(count) for month, count in rows}
    missing = [month for month in range(1, 13) if month not in counts]
    if missing:
        raise RuntimeError(f"Missing months in deduplicated data: {missing}")
    total = sum(counts.values())
    weights = {month: total / (12 * count) for month, count in counts.items()}
    return weights, counts


def iter_jobs(connection: sqlite3.Connection, columns: str):
    cursor = connection.execute(f"SELECT {columns} FROM jobs")
    cursor.arraysize = 10_000
    while True:
        rows = cursor.fetchmany(10_000)
        if not rows:
            break
        yield from rows


def pass_one_vocabulary(
    connection: sqlite3.Connection,
    matcher: CityMatcher,
) -> tuple[Counter[str], dict[str, int], Counter[str]]:
    frequencies: Counter[str] = Counter()
    city_bits: dict[str, int] = {}
    location_counts: Counter[str] = Counter()
    started = time.perf_counter()
    for number, (city_raw, skill_raw) in enumerate(
        iter_jobs(connection, "city_raw, skill_raw"),
        start=1,
    ):
        cities = matcher.match(city_raw)
        location_counts[normalize_city_text(city_raw)] += 1
        mask = 0
        for city in cities:
            mask |= 1 << city
        for skill in parse_skills(skill_raw):
            frequencies[skill] += 1
            city_bits[skill] = city_bits.get(skill, 0) | mask
        if number % REPORT_EVERY == 0:
            check_memory("vocabulary")
            print(
                f"VOCAB_PROGRESS rows={number} skills={len(frequencies)} "
                f"rss_gb={rss_gb():.2f} elapsed={time.perf_counter()-started:.1f}",
                flush=True,
            )
    return frequencies, city_bits, location_counts


def choose_vocabulary(
    frequencies: Counter[str],
    city_bits: dict[str, int],
) -> list[str]:
    settings = [
        (MIN_SKILL_POSTINGS, MIN_SKILL_CITIES),
        (200, 10),
        (1000, 30),
    ]
    retained = [
        skill
        for skill, count in frequencies.items()
        if count >= settings[0][0] and city_bits.get(skill, 0).bit_count() >= settings[0][1]
    ]
    if len(retained) < 300:
        retained = [
            skill
            for skill, count in frequencies.items()
            if count >= settings[1][0] and city_bits.get(skill, 0).bit_count() >= settings[1][1]
        ]
    if len(retained) > 5000:
        retained = [
            skill
            for skill, count in frequencies.items()
            if count >= settings[2][0] and city_bits.get(skill, 0).bit_count() >= settings[2][1]
        ]
    retained.sort(key=lambda item: (-frequencies[item], item))
    if not retained:
        raise RuntimeError("No skills retained after frequency and city coverage filtering")
    return retained


def prepare_aggregate_database(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    connection = database_connection(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.executescript(
        """
        CREATE TABLE pair_counts (
            skill_i INTEGER,
            skill_j INTEGER,
            raw_n INTEGER,
            weighted_n REAL,
            PRIMARY KEY(skill_i, skill_j)
        );
        CREATE TABLE city_skill (
            city_i INTEGER,
            skill_i INTEGER,
            weighted_n REAL,
            PRIMARY KEY(city_i, skill_i)
        );
        """
    )
    return connection


def flush_aggregates(
    connection: sqlite3.Connection,
    pairs: dict[tuple[int, int], list[float]],
    city_skills: Counter[tuple[int, int]],
) -> None:
    connection.executemany(
        """
        INSERT INTO pair_counts(skill_i, skill_j, raw_n, weighted_n)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(skill_i, skill_j) DO UPDATE SET
            raw_n=raw_n+excluded.raw_n,
            weighted_n=weighted_n+excluded.weighted_n
        """,
        [(i, j, int(values[0]), float(values[1])) for (i, j), values in pairs.items()],
    )
    connection.executemany(
        """
        INSERT INTO city_skill(city_i, skill_i, weighted_n)
        VALUES (?, ?, ?)
        ON CONFLICT(city_i, skill_i) DO UPDATE SET
            weighted_n=weighted_n+excluded.weighted_n
        """,
        [(city, skill, float(value)) for (city, skill), value in city_skills.items()],
    )
    connection.commit()
    pairs.clear()
    city_skills.clear()


def pass_two_network_counts(
    connection: sqlite3.Connection,
    aggregate: sqlite3.Connection,
    matcher: CityMatcher,
    skill_to_id: dict[str, int],
    month_weights: dict[int, float],
) -> np.ndarray:
    skill_frequency = np.zeros(len(skill_to_id), dtype=float)
    local_pairs: dict[tuple[int, int], list[float]] = {}
    local_city_skill: Counter[tuple[int, int]] = Counter()
    started = time.perf_counter()

    for number, (month, city_raw, skill_raw) in enumerate(
        iter_jobs(connection, "month, city_raw, skill_raw"),
        start=1,
    ):
        weight = month_weights[int(month)]
        skill_ids = sorted(
            {
                skill_to_id[skill]
                for skill in parse_skills(skill_raw)
                if skill in skill_to_id
            }
        )
        if skill_ids:
            for skill_id in skill_ids:
                skill_frequency[skill_id] += weight
            for left_position, left in enumerate(skill_ids):
                for right in skill_ids[left_position + 1 :]:
                    key = (left, right)
                    values = local_pairs.setdefault(key, [0.0, 0.0])
                    values[0] += 1
                    values[1] += weight
            cities = matcher.match(city_raw)
            if cities:
                city_weight = weight / len(cities)
                for city in cities:
                    for skill_id in skill_ids:
                        local_city_skill[(city, skill_id)] += city_weight

        if number % LOCAL_FLUSH_EVERY == 0:
            flush_aggregates(aggregate, local_pairs, local_city_skill)
        if number % REPORT_EVERY == 0:
            check_memory("network_counts")
            print(
                f"NETWORK_PROGRESS rows={number} rss_gb={rss_gb():.2f} "
                f"elapsed={time.perf_counter()-started:.1f}",
                flush=True,
            )
    flush_aggregates(aggregate, local_pairs, local_city_skill)
    return skill_frequency


def build_skill_graph(
    aggregate: sqlite3.Connection,
    skill_frequency: np.ndarray,
) -> nx.Graph:
    heaps: list[list[tuple[float, int, int]]] = [[] for _ in skill_frequency]
    rows = aggregate.execute(
        """
        SELECT skill_i, skill_j, raw_n, weighted_n
        FROM pair_counts
        WHERE raw_n >= ?
        """,
        (MIN_PAIR_POSTINGS,),
    )
    for left, right, raw_n, weighted_n in rows:
        denominator = math.sqrt(skill_frequency[left] * skill_frequency[right])
        if denominator <= 0:
            continue
        similarity = float(weighted_n) / denominator
        item_left = (similarity, right, int(raw_n))
        item_right = (similarity, left, int(raw_n))
        if len(heaps[left]) < KNN_EDGES:
            heapq.heappush(heaps[left], item_left)
        elif similarity > heaps[left][0][0]:
            heapq.heapreplace(heaps[left], item_left)
        if len(heaps[right]) < KNN_EDGES:
            heapq.heappush(heaps[right], item_right)
        elif similarity > heaps[right][0][0]:
            heapq.heapreplace(heaps[right], item_right)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(skill_frequency)))
    for left, heap in enumerate(heaps):
        for similarity, right, raw_n in heap:
            if graph.has_edge(left, right):
                if similarity > graph[left][right]["weight"]:
                    graph[left][right].update(weight=similarity, raw_n=raw_n)
            else:
                graph.add_edge(left, right, weight=similarity, raw_n=raw_n)
    isolates = list(nx.isolates(graph))
    graph.remove_nodes_from(isolates)
    if graph.number_of_nodes() < 100:
        raise RuntimeError(f"Skill graph too small after filtering: {graph.number_of_nodes()} nodes")
    return graph


def choose_partition(graph: nx.Graph) -> list[set[int]]:
    candidates = []
    for resolution in np.arange(0.40, 2.51, 0.05):
        communities = nx.community.louvain_communities(
            graph,
            weight="weight",
            resolution=float(resolution),
            seed=SEED,
        )
        count = len(communities)
        modularity = nx.community.modularity(
            graph,
            communities,
            weight="weight",
            resolution=float(resolution),
        )
        candidates.append((abs(count - TARGET_CLUSTERS), -modularity, resolution, communities))
    eligible = [item for item in candidates if 18 <= len(item[3]) <= 24]
    chosen = min(eligible or candidates, key=lambda item: (item[0], item[1], item[2]))
    print(
        f"PARTITION clusters={len(chosen[3])} resolution={chosen[2]:.2f} "
        f"modularity={-chosen[1]:.4f}",
        flush=True,
    )
    return sorted(chosen[3], key=lambda community: min(community))


def assign_families(
    graph: nx.Graph,
    communities: list[set[int]],
) -> tuple[np.ndarray, np.ndarray]:
    skill_cluster = np.full(max(graph.nodes) + 1, -1, dtype=int)
    for cluster, community in enumerate(communities):
        for skill in community:
            skill_cluster[skill] = cluster
    cluster_graph = np.zeros((len(communities), len(communities)), dtype=float)
    for left, right, data in graph.edges(data=True):
        first, second = skill_cluster[left], skill_cluster[right]
        if first >= 0 and second >= 0:
            cluster_graph[first, second] += data["weight"]
            cluster_graph[second, first] += data["weight"]
    similarity = cosine_similarity(cluster_graph + np.eye(len(communities)) * 1e-9)
    distance = np.clip(1 - similarity, 0, 2)
    model = AgglomerativeClustering(
        n_clusters=min(TOP_FAMILIES, len(communities)),
        metric="precomputed",
        linkage="average",
    )
    families = model.fit_predict(distance)
    return skill_cluster, families


def salary_bin(value: float | None, edges: np.ndarray) -> int | None:
    if value is None:
        return None
    index = int(np.searchsorted(edges, value, side="right") - 1)
    return min(max(index, 0), len(edges) - 2)


def weighted_hist_median(histogram: np.ndarray, edges: np.ndarray) -> float:
    total = histogram.sum()
    if total <= 0:
        return float("nan")
    index = int(np.searchsorted(np.cumsum(histogram), total / 2))
    return float(math.sqrt(edges[index] * edges[index + 1]))


def prune_counter(counter: Counter[str], keep: int = 500) -> None:
    if len(counter) > keep * 2:
        retained = counter.most_common(keep)
        counter.clear()
        counter.update(dict(retained))


def pass_three_city_clusters(
    connection: sqlite3.Connection,
    matcher: CityMatcher,
    skill_to_id: dict[str, int],
    skill_cluster: np.ndarray,
    month_weights: dict[int, float],
    cluster_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Counter[str]], np.ndarray]:
    city_clusters = np.zeros((len(matcher.population), cluster_count), dtype=float)
    city_jobs = np.zeros(len(matcher.population), dtype=float)
    cluster_demand = np.zeros(cluster_count, dtype=float)
    title_counts = [Counter() for _ in range(cluster_count)]
    salary_edges = np.geomspace(1000, 200000, 241)
    salary_hist = np.zeros((cluster_count, len(salary_edges) - 1), dtype=float)
    started = time.perf_counter()

    for number, (month, city_raw, skill_raw, salary_raw, title_raw) in enumerate(
        iter_jobs(connection, "month, city_raw, skill_raw, salary_raw, title_raw"),
        start=1,
    ):
        weight = month_weights[int(month)]
        cities = matcher.match(city_raw)
        if cities:
            for city in cities:
                city_jobs[city] += weight / len(cities)

        clusters = {
            int(skill_cluster[skill_to_id[skill]])
            for skill in parse_skills(skill_raw)
            if skill in skill_to_id
            and skill_to_id[skill] < len(skill_cluster)
            and skill_cluster[skill_to_id[skill]] >= 0
        }
        if clusters:
            cluster_weight = weight / len(clusters)
            for cluster in clusters:
                cluster_demand[cluster] += cluster_weight
                if cities:
                    for city in cities:
                        city_clusters[city, cluster] += cluster_weight / len(cities)
                title = normalize_space(title_raw)
                if title:
                    title_counts[cluster][title] += cluster_weight
                index = salary_bin(parse_salary(salary_raw), salary_edges)
                if index is not None:
                    salary_hist[cluster, index] += cluster_weight

        if number % REPORT_EVERY == 0:
            for counter in title_counts:
                prune_counter(counter)
            check_memory("city_clusters")
            print(
                f"CITY_CLUSTER_PROGRESS rows={number} rss_gb={rss_gb():.2f} "
                f"elapsed={time.perf_counter()-started:.1f}",
                flush=True,
            )
    return city_clusters, city_jobs, cluster_demand, title_counts, np.vstack(
        [
            np.array(
                [weighted_hist_median(histogram, salary_edges) for histogram in salary_hist]
            ),
            salary_hist.sum(axis=1),
        ]
    )


def load_coordinates(population: pd.DataFrame) -> pd.DataFrame:
    cities = gpd.read_file(CITY_SHP)
    cities["city_cn"] = cities["地名"].map(normalize_city_text)
    cities = cities.to_crs(
        "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    points = cities.geometry.representative_point()
    cities["x_geo"] = points.x
    cities["y_geo"] = points.y
    coordinates = cities.drop_duplicates("city_cn")[["city_cn", "x_geo", "y_geo"]]
    result = population.merge(coordinates, on="city_cn", how="left")
    missing = result["x_geo"].isna()
    if missing.any():
        print(f"COORDINATE_MISSING cities={result.loc[missing, 'city_cn'].tolist()}", flush=True)
    return result


def cluster_labels(
    graph: nx.Graph,
    communities: list[set[int]],
    vocabulary: list[str],
    title_counts: list[Counter[str]],
) -> tuple[list[str], list[str], list[str]]:
    labels = []
    top_skills_text = []
    top_titles_text = []
    for cluster, community in enumerate(communities):
        ranking = sorted(
            community,
            key=lambda skill: graph.degree(skill, weight="weight"),
            reverse=True,
        )
        top_skills = [vocabulary[skill] for skill in ranking[:8]]
        top_titles = [title for title, _ in title_counts[cluster].most_common(8)]
        labels.append(" / ".join(top_skills[:2]))
        top_skills_text.append(" | ".join(top_skills))
        top_titles_text.append(" | ".join(top_titles))
    return labels, top_skills_text, top_titles_text


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    population = load_population()
    matcher = CityMatcher(population)
    connection = database_connection(DB_PATH)
    month_weights, month_counts = read_month_weights(connection)
    print(f"MONTH_COUNTS {month_counts}", flush=True)
    print(f"MONTH_WEIGHTS {month_weights}", flush=True)

    frequencies, city_bits, location_counts = pass_one_vocabulary(connection, matcher)
    vocabulary = choose_vocabulary(frequencies, city_bits)
    skill_to_id = {skill: index for index, skill in enumerate(vocabulary)}
    print(
        f"VOCAB_COMPLETE raw_skills={len(frequencies)} retained={len(vocabulary)}",
        flush=True,
    )

    aggregate = prepare_aggregate_database(AGG_DB_PATH)
    skill_frequency = pass_two_network_counts(
        connection,
        aggregate,
        matcher,
        skill_to_id,
        month_weights,
    )
    graph = build_skill_graph(aggregate, skill_frequency)
    communities = choose_partition(graph)
    skill_cluster, families = assign_families(graph, communities)

    city_clusters, city_jobs, cluster_demand, title_counts, salary_summary = (
        pass_three_city_clusters(
            connection,
            matcher,
            skill_to_id,
            skill_cluster,
            month_weights,
            len(communities),
        )
    )
    labels, top_skills, top_titles = cluster_labels(
        graph,
        communities,
        vocabulary,
        title_counts,
    )

    population_geo = load_coordinates(population)
    city_metrics = population_geo.copy()
    city_metrics["weighted_jobs"] = city_jobs
    positive = (city_metrics["weighted_jobs"] > 0) & (city_metrics["population_10k"] > 0)
    design = sm.add_constant(np.log(city_metrics.loc[positive, "population_10k"]))
    model = sm.OLS(np.log(city_metrics.loc[positive, "weighted_jobs"]), design).fit(
        cov_type="HC3"
    )
    city_metrics["scaling_residual"] = np.nan
    city_metrics.loc[positive, "scaling_residual"] = model.resid
    residual_mean = city_metrics.loc[positive, "scaling_residual"].mean()
    residual_std = city_metrics.loc[positive, "scaling_residual"].std(ddof=0)
    city_metrics["residual_z"] = (
        city_metrics["scaling_residual"] - residual_mean
    ) / residual_std

    cluster_totals_by_city = city_clusters.sum(axis=1, keepdims=True)
    cluster_shares = np.divide(
        city_clusters,
        cluster_totals_by_city,
        out=np.zeros_like(city_clusters),
        where=cluster_totals_by_city > 0,
    )
    family_shares = np.zeros((len(population), TOP_FAMILIES), dtype=float)
    for cluster, family in enumerate(families):
        family_shares[:, family] += cluster_shares[:, cluster]
    for cluster in range(len(communities)):
        city_metrics[f"cluster_{cluster:02d}_share"] = cluster_shares[:, cluster]
    for family in range(TOP_FAMILIES):
        city_metrics[f"family_{family:02d}_share"] = family_shares[:, family]

    cluster_graph = nx.Graph()
    cluster_graph.add_nodes_from(range(len(communities)))
    cluster_edges = Counter()
    for left, right, data in graph.edges(data=True):
        first, second = skill_cluster[left], skill_cluster[right]
        if first < 0 or second < 0 or first == second:
            continue
        key = tuple(sorted((int(first), int(second))))
        cluster_edges[key] += float(data["weight"])
    for (left, right), weight in cluster_edges.items():
        cluster_graph.add_edge(left, right, weight=weight)
    positions = nx.spring_layout(
        cluster_graph,
        seed=SEED,
        weight="weight",
        iterations=500,
    )

    cluster_rows = []
    for cluster in range(len(communities)):
        cluster_rows.append(
            {
                "cluster_id": cluster,
                "family_id": int(families[cluster]),
                "label": labels[cluster],
                "top_skills": top_skills[cluster],
                "top_titles": top_titles[cluster],
                "skill_count": len(communities[cluster]),
                "weighted_demand": cluster_demand[cluster],
                "median_monthly_salary": salary_summary[0, cluster],
                "salary_observation_weight": salary_summary[1, cluster],
                "x": float(positions[cluster][0]),
                "y": float(positions[cluster][1]),
            }
        )
    cluster_frame = pd.DataFrame(cluster_rows)
    edge_frame = pd.DataFrame(
        [
            {"source": left, "target": right, "weight": weight}
            for (left, right), weight in cluster_edges.items()
        ]
    )
    vocabulary_frame = pd.DataFrame(
        [
            {
                "skill_id": skill_id,
                "skill": skill,
                "raw_postings": frequencies[skill],
                "city_count": city_bits.get(skill, 0).bit_count(),
                "weighted_postings": skill_frequency[skill_id],
                "cluster_id": int(skill_cluster[skill_id])
                if skill_id < len(skill_cluster)
                else -1,
            }
            for skill_id, skill in enumerate(vocabulary)
        ]
    )

    location_rows = []
    for raw, count in location_counts.most_common():
        matches = matcher.match(raw)
        location_rows.append(
            {
                "location_raw": raw,
                "posting_count": count,
                "matched_cities": " | ".join(population.iloc[list(matches)]["city_cn"])
                if matches
                else "",
                "matched_city_count": len(matches),
            }
        )
    location_frame = pd.DataFrame(location_rows)
    monthly_frame = pd.DataFrame(
        [
            {
                "month": month,
                "deduplicated_postings": month_counts[month],
                "analysis_weight": month_weights[month],
                "weighted_total": month_counts[month] * month_weights[month],
            }
            for month in range(1, 13)
        ]
    )
    regression_frame = pd.DataFrame(
        {
            "term": model.params.index,
            "coefficient": model.params.values,
            "std_error_hc3": model.bse.values,
            "p_value": model.pvalues.values,
            "ci_low": model.conf_int()[0].values,
            "ci_high": model.conf_int()[1].values,
            "r_squared": [model.rsquared] + [np.nan] * (len(model.params) - 1),
            "n_cities": [int(positive.sum())] + [np.nan] * (len(model.params) - 1),
        }
    )

    city_metrics.to_csv(OUTPUT_DIR / "city_metrics.csv", index=False, encoding="utf-8-sig")
    cluster_frame.to_csv(OUTPUT_DIR / "skill_clusters.csv", index=False, encoding="utf-8-sig")
    edge_frame.to_csv(OUTPUT_DIR / "cluster_edges.csv", index=False, encoding="utf-8-sig")
    vocabulary_frame.to_csv(
        OUTPUT_DIR / "skill_vocabulary.csv", index=False, encoding="utf-8-sig"
    )
    location_frame.to_csv(
        OUTPUT_DIR / "city_match_log.csv", index=False, encoding="utf-8-sig"
    )
    monthly_frame.to_csv(
        OUTPUT_DIR / "monthly_weights.csv", index=False, encoding="utf-8-sig"
    )
    regression_frame.to_csv(
        OUTPUT_DIR / "population_scaling_regression.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        f"ANALYSIS_COMPLETE cities={len(city_metrics)} clusters={len(cluster_frame)} "
        f"skills={len(vocabulary_frame)} matched_job_cities={(city_jobs>0).sum()} "
        f"rss_gb={rss_gb():.2f}",
        flush=True,
    )
    aggregate.close()
    connection.close()


if __name__ == "__main__":
    main()
