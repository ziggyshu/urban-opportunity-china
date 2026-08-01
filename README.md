# Urban opportunity across Chinese cities

This repository contains the reproducible analysis and figure code for *The topography of urban opportunity: Job demand, skill composition and wage terrain across Chinese cities*.

The pipeline extracts and deduplicates 2025 advertisements from Zhaopin, constructs a skill co-occurrence network, condenses 72 fine-grained communities into 21 display clusters and seven skill families, prepares the 282-city raw-count analysis, and produces the three-panel publication figure. City inclusion requires at least 100 deduplicated advertisements. 
## Repository contents

```text
src/
  settings.py                 paths and constants
  extract_jobs.py             streaming extraction and deduplication
  build_skill_network.py      skill network, city matching and base outputs
  consolidate_clusters.py     72-to-21 cluster consolidation
  prepare_figure_inputs.py    raw-count city and network aggregates
  figure_components.py        reusable plotting functions
  make_figure.py              final editable PDF and PNG figure
```

No data are distributed with this repository. Raw advertisement text remains subject to platform licensing, copyright and privacy conditions. Users must supply licensed Zhaopin CSV files, 2020 census population data, and the required administrative boundary files.

## Expected inputs

By default, place source files under `data/`, which is ignored by Git.

```text
data/
  raw_jobs/t_new_jobs_*.csv
  population_2020.xlsx
  boundaries/cities.shp
  boundaries/national.shp
  boundaries/nine_dash_line.shp
```

The raw CSV files must contain the fields listed in `src/extract_jobs.py`. The population workbook must follow the column structure handled by `load_population()` in `src/build_skill_network.py`. Shapefile sidecars such as `.dbf`, `.prj` and `.shx` must accompany each `.shp` file.

Paths can instead be supplied through the environment variables defined in `src/settings.py`, for example `UO_RAW_JOB_DIR`, `UO_POPULATION_PATH` and `UO_CITY_BOUNDARY_PATH`.

## Reproduction

Create a Python environment and install the dependencies.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the stages from the repository root.

```powershell
python src/extract_jobs.py
python src/build_skill_network.py
python src/consolidate_clusters.py
python src/prepare_figure_inputs.py
python src/make_figure.py
```

The extraction stage streams files into SQLite and does not load the full advertisement collection into memory. Completed source files are recorded in the database and skipped when the command is resumed. Use `python src/extract_jobs.py --max-files 1` for a small pipeline check.

The final script writes an A4-width PNG and an editable vector PDF to `outputs/`. Text remains editable in Adobe Illustrator when the PDF is opened with font substitution disabled.

## Citation

Please cite the accompanying article. Full citation details will be added after publication.
