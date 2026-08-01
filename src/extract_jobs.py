from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psutil

from settings import (
    JOBS_DATABASE_PATH,
    PLATFORM_NAME,
    RAW_JOB_DIR,
    TARGET_YEAR,
    WORK_DIR,
)


DATA_DIR = RAW_JOB_DIR
DB_PATH = JOBS_DATABASE_PATH
SOURCE = PLATFORM_NAME
BATCH_SIZE = 5_000
REPORT_EVERY = 500_000
WARN_RSS_GB = 4.0
ABORT_RSS_GB = 6.0

FIELDS = [
    "_id",
    "url_index",
    "title",
    "source",
    "location",
    "date",
    "salary",
    "name",
    "common_name",
    "url",
    "industry",
    "description",
    "skill",
    "position",
    "job_1st_class",
    "job_2nd_class",
    "job_3rd_class",
    "job_4th_class",
    "education",
    "years",
]


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def check_memory() -> None:
    value = rss_gb()
    if value >= ABORT_RSS_GB:
        raise MemoryError(f"RSS {value:.2f} GB exceeded hard limit {ABORT_RSS_GB:.1f} GB")
    if value >= WARN_RSS_GB:
        print(f"MEMORY_WARNING rss_gb={value:.2f}", flush=True)


def clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def parse_date(value: str) -> tuple[int | None, int | None]:
    text = clean(value)
    if not text:
        return None, None
    patterns = [
        (r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", (1, 2)),
        (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})", (3, 2)),
    ]
    for pattern, positions in patterns:
        match = re.match(pattern, text)
        if match:
            year = int(match.group(positions[0]))
            month = int(match.group(positions[1]))
            return year, month if 1 <= month <= 12 else None
    match = re.search(r"(\d{4})", text)
    return (int(match.group(1)), None) if match else (None, None)


def normalized_url(value: str) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        parts = urlsplit(text)
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))
    except ValueError:
        return text.split("?", 1)[0].rstrip("/")


def digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def make_keys(row: dict[str, str]) -> tuple[str, str | None]:
    raw_id = clean(row.get("_id"))
    url_index = clean(row.get("url_index"))
    url = normalized_url(row.get("url", ""))
    if raw_id:
        dedup_key = f"id:{raw_id}"
    elif url_index:
        dedup_key = f"ui:{url_index}"
    elif url:
        dedup_key = f"url:{digest(url)}"
    else:
        fallback = "|".join(
            clean(row.get(key)).lower()
            for key in ["name", "common_name", "title", "location", "date", "salary"]
        )
        dedup_key = f"fallback:{digest(fallback)}"

    employer = clean(row.get("name")) or clean(row.get("common_name"))
    event_parts = [
        employer.lower(),
        clean(row.get("title")).lower(),
        clean(row.get("location")).lower(),
        clean(row.get("date")).lower(),
        clean(row.get("salary")).lower(),
    ]
    event_key = f"event:{digest('|'.join(event_parts))}" if all(event_parts[:4]) else None
    return dedup_key, event_key


def connect_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=120)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA mmap_size=0")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            dedup_key TEXT PRIMARY KEY,
            event_key TEXT UNIQUE,
            raw_id TEXT,
            url_index TEXT,
            month INTEGER NOT NULL,
            date_raw TEXT,
            city_raw TEXT,
            title_raw TEXT,
            employer_raw TEXT,
            salary_raw TEXT,
            skill_raw TEXT,
            position_raw TEXT,
            job_1st_class TEXT,
            job_2nd_class TEXT,
            job_3rd_class TEXT,
            job_4th_class TEXT,
            industry_raw TEXT,
            education_raw TEXT,
            years_raw TEXT,
            url_raw TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_jobs_month ON jobs(month);
        CREATE INDEX IF NOT EXISTS idx_jobs_city ON jobs(city_raw);
        CREATE TABLE IF NOT EXISTS scan_progress (
            file_name TEXT PRIMARY KEY,
            complete INTEGER NOT NULL DEFAULT 0,
            rows_seen INTEGER NOT NULL DEFAULT 0,
            selected_rows INTEGER NOT NULL DEFAULT 0,
            inserted_rows INTEGER NOT NULL DEFAULT 0,
            started_at TEXT,
            finished_at TEXT
        );
        CREATE TABLE IF NOT EXISTS extraction_month_counts (
            file_name TEXT,
            month INTEGER,
            selected_rows INTEGER,
            PRIMARY KEY (file_name, month)
        );
        """
    )
    return connection


INSERT_SQL = """
INSERT OR IGNORE INTO jobs (
    dedup_key, event_key, raw_id, url_index, month, date_raw, city_raw, title_raw,
    employer_raw, salary_raw, skill_raw, position_raw, job_1st_class, job_2nd_class,
    job_3rd_class, job_4th_class, industry_raw, education_raw, years_raw, url_raw
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def process_file(path: Path, connection: sqlite3.Connection) -> None:
    status = connection.execute(
        "SELECT complete FROM scan_progress WHERE file_name = ?", (path.name,)
    ).fetchone()
    if status and status[0] == 1:
        print(f"SKIP_COMPLETE file={path.name}", flush=True)
        return

    connection.execute(
        """
        INSERT INTO scan_progress(file_name, complete, started_at)
        VALUES (?, 0, ?)
        ON CONFLICT(file_name) DO UPDATE SET
            complete=0, started_at=excluded.started_at, finished_at=NULL
        """,
        (path.name, datetime.now().isoformat(timespec="seconds")),
    )
    connection.commit()

    seen = 0
    selected = 0
    inserted = 0
    batch: list[tuple] = []
    month_counts: Counter[int] = Counter()
    started = time.perf_counter()

    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="", buffering=8 * 1024 * 1024) as handle:
        reader = csv.reader(handle)
        header = next(reader)
        field_index = {field: index for index, field in enumerate(header)}
        missing = [field for field in FIELDS if field not in field_index]
        if missing:
            raise RuntimeError(f"{path.name} missing required fields: {missing}")
        source_index = field_index["source"]
        date_index = field_index["date"]

        for values in reader:
            seen += 1
            if len(values) <= max(source_index, date_index):
                continue
            if values[source_index] != SOURCE:
                if seen % REPORT_EVERY == 0:
                    check_memory()
                    elapsed = max(time.perf_counter() - started, 0.001)
                    print(
                        f"PROGRESS file={path.name} seen={seen} selected={selected} "
                        f"inserted={inserted} rows_per_sec={seen/elapsed:.0f} rss_gb={rss_gb():.2f}",
                        flush=True,
                    )
                continue

            year, month = parse_date(values[date_index])
            if year != TARGET_YEAR or month is None:
                continue

            selected += 1
            month_counts[month] += 1
            row = {
                field: values[index] if index < len(values) else ""
                for field, index in field_index.items()
                if field in FIELDS
            }
            dedup_key, event_key = make_keys(row)
            employer = clean(row.get("name")) or clean(row.get("common_name"))
            batch.append(
                (
                    dedup_key,
                    event_key,
                    clean(row.get("_id")),
                    clean(row.get("url_index")),
                    month,
                    clean(row.get("date")),
                    clean(row.get("location")),
                    clean(row.get("title")),
                    employer,
                    clean(row.get("salary")),
                    clean(row.get("skill")),
                    clean(row.get("position")),
                    clean(row.get("job_1st_class")),
                    clean(row.get("job_2nd_class")),
                    clean(row.get("job_3rd_class")),
                    clean(row.get("job_4th_class")),
                    clean(row.get("industry")),
                    clean(row.get("education")),
                    clean(row.get("years")),
                    clean(row.get("url")),
                )
            )

            if len(batch) >= BATCH_SIZE:
                before = connection.total_changes
                connection.executemany(INSERT_SQL, batch)
                connection.commit()
                inserted += connection.total_changes - before
                batch.clear()
                check_memory()

            if seen % REPORT_EVERY == 0:
                elapsed = max(time.perf_counter() - started, 0.001)
                print(
                    f"PROGRESS file={path.name} seen={seen} selected={selected} "
                    f"inserted={inserted} rows_per_sec={seen/elapsed:.0f} rss_gb={rss_gb():.2f}",
                    flush=True,
                )

    if batch:
        before = connection.total_changes
        connection.executemany(INSERT_SQL, batch)
        connection.commit()
        inserted += connection.total_changes - before

    connection.execute(
        """
        UPDATE scan_progress
        SET complete=1, rows_seen=?, selected_rows=?, inserted_rows=?, finished_at=?
        WHERE file_name=?
        """,
        (seen, selected, inserted, datetime.now().isoformat(timespec="seconds"), path.name),
    )
    connection.executemany(
        """
        INSERT INTO extraction_month_counts(file_name, month, selected_rows)
        VALUES (?, ?, ?)
        ON CONFLICT(file_name, month) DO UPDATE SET selected_rows=excluded.selected_rows
        """,
        [(path.name, month, count) for month, count in sorted(month_counts.items())],
    )
    connection.commit()
    print(
        f"FILE_COMPLETE file={path.name} seen={seen} selected={selected} inserted={inserted} "
        f"elapsed_seconds={time.perf_counter()-started:.1f} rss_gb={rss_gb():.2f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        DATA_DIR.glob("t_new_jobs_*.csv"),
        key=lambda item: int(item.stem.rsplit("_", 1)[1]),
    )
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No source CSV files found in {DATA_DIR}")

    print(
        f"START files={len(files)} source={SOURCE} year={TARGET_YEAR} db={DB_PATH}",
        flush=True,
    )
    connection = connect_database(DB_PATH)
    try:
        for path in files:
            process_file(path, connection)
        total = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        counts = connection.execute(
            "SELECT month, COUNT(*) FROM jobs GROUP BY month ORDER BY month"
        ).fetchall()
        print(f"ALL_COMPLETE deduplicated_rows={total} month_counts={counts}", flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
