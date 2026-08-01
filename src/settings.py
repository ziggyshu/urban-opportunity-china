"""Project paths and analysis constants.

Paths may be overridden with environment variables. The repository does not
include raw advertisements, population data, or administrative boundaries.
"""

from __future__ import annotations

import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def configured_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default.resolve()


RAW_JOB_DIR = configured_path("UO_RAW_JOB_DIR", REPOSITORY_ROOT / "data" / "raw_jobs")
WORK_DIR = configured_path("UO_WORK_DIR", REPOSITORY_ROOT / "work" / "urban_opportunity_2025")
BASE_ANALYSIS_DIR = configured_path(
    "UO_BASE_ANALYSIS_DIR", REPOSITORY_ROOT / "analysis" / "urban_opportunity_2025"
)
FIGURE_INPUT_DIR = configured_path(
    "UO_FIGURE_INPUT_DIR",
    REPOSITORY_ROOT / "analysis" / "urban_opportunity_2025_city100_raw_counts",
)
OUTPUT_DIR = configured_path("UO_OUTPUT_DIR", REPOSITORY_ROOT / "outputs")

POPULATION_PATH = configured_path(
    "UO_POPULATION_PATH", REPOSITORY_ROOT / "data" / "population_2020.xlsx"
)
CITY_BOUNDARY_PATH = configured_path(
    "UO_CITY_BOUNDARY_PATH", REPOSITORY_ROOT / "data" / "boundaries" / "cities.shp"
)
NATIONAL_BOUNDARY_PATH = configured_path(
    "UO_NATIONAL_BOUNDARY_PATH", REPOSITORY_ROOT / "data" / "boundaries" / "national.shp"
)
NINE_DASH_LINE_PATH = configured_path(
    "UO_NINE_DASH_LINE_PATH", REPOSITORY_ROOT / "data" / "boundaries" / "nine_dash_line.shp"
)

JOBS_DATABASE_PATH = WORK_DIR / "jobs_2025.sqlite"
AGGREGATE_DATABASE_PATH = WORK_DIR / "aggregates.sqlite"

PLATFORM_NAME = "智联招聘"
TARGET_YEAR = 2025
MINIMUM_CITY_POSTINGS = 100
DISPLAY_CLUSTER_COUNT = 21
DISPLAY_FAMILY_COUNT = 7
