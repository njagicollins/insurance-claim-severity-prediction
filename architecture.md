# Architecture

> Living document. Updated as each component is built.
> Status legend: ✅ built · 🚧 in progress · 📋 planned

## 1. Problem

A commercial insurer receives thousands of claims across several product lines. Two things decide how a claim should be handled:

1. **Severity**: will this claim be **Low**, **Medium**, or **High** cost?
2. **Prolonged settlement risk**: is this claim likely to take much longer than usual to close?

Predicting both early lets the insurer send complex claims to senior adjusters, set reserves more accurately, and reduce settlement time.

**Product lines covered:** Commercial Auto, General Liability, Workers' Compensation, Commercial Property.

## 2. High-level pipeline

```
 ┌──────────────┐   ┌─────────────────────┐   ┌──────────────────┐
 │ 1. Synthetic │──▶│ 2. Source systems   │──▶│ 3. Integration   │
 │    data gen  │   │  SQLite  ("DB2")    │   │  SQL + PySpark   │
 └──────────────┘   │  Doc store("FileNet")│   │  → Parquet lake  │
                    └─────────────────────┘   └────────┬─────────┘
                                                       ▼
 ┌──────────────┐   ┌──────────────┐   ┌──────────────────────────┐
 │ 6. Reporting │◀──│ 5. Models &  │◀──│ 4. Features              │
 │ Matplotlib + │   │  evaluation  │   │  tabular + NLP (TF-IDF)  │
 │  Streamlit   │   │  (sklearn)   │   └──────────────────────────┘
 └──────────────┘   └──────────────┘
```

| # | Component | Responsibility | Status |
|---|-----------|----------------|--------|
| 0 | Project setup | Structure, environment, config, logging, CI | ✅ |
| 1 | Data generation | Reproducible synthetic policies, claims, claimants, reserves, payments, loss history, adjuster notes, a config-driven mess-maker with an answer key, and one command (`python -m claim_severity.data_generation`) | ✅ |
| 2 | Source systems | Raw exports landed as-is in SQLite (text columns + load metadata), a document store for adjuster notes, and a read-only data-quality profile (column health + 36 SQL rule checks) | 🚧 |
| 3 | Integration | SQL joins and PySpark jobs into a governed, partitioned Parquet dataset with data-quality checks | 📋 |
| 4 | Features | Cleaning, outlier handling, tabular features, NLTK + TF-IDF text indicators (injury, litigation, fraud, severity) | 📋 |
| 5 | Modelling & evaluation | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting for both targets. Precision, recall, F1, ROC-AUC, confusion matrices, cross-validation, per-product-line stability | 📋 |
| 6 | Reporting | Matplotlib reports and a Streamlit dashboard: severity, reserve exposure, loss trends, high-risk segments | 📋 |
| 7 | Automation | CI (lint + tests on every PR, `main` protected) is live since Phase 0. A smoke test runs the data-generation command on a tiny world on every PR. Still to add: continuous deployment of the dashboard | 🚧 |

## 3. Technology mapping

This project mirrors an enterprise claims-analytics stack using open, locally runnable equivalents.

| Enterprise system | Role | Used here |
|-------------------|------|-----------|
| IBM DB2 | Operational database | SQLite (SQL kept portable to PostgreSQL/DB2) |
| IBM FileNet | Document management | File-based document store with a metadata index |
| Hadoop / HDFS / Hive | Distributed storage and SQL | PySpark + partitioned Parquet |
| IBM Cognos | BI reporting | Matplotlib reports + Streamlit dashboard |
| Python 2.7 | Language | Python 3.11 |

## 4. Key design decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Data | Synthetic, seeded (~50,000 claims, configurable) | No privacy risk. Fully reproducible |
| CI/CD | GitHub Actions, set up in Phase 0 (`.github/workflows/ci.yml`) | Native to GitHub, no server to maintain, free for public repos. Every PR runs `ruff` + `pytest` with coverage on a clean Ubuntu / Python 3.11 machine. `main` only accepts green PRs. Least-privilege (read-only) token, outdated runs cancelled, 10-minute timeout |
| Code layout | Logic in an installable `src/` package. Notebooks only for exploration | Testable, reusable, importable by the dashboard and CI |
| Configuration | One YAML file (`config/settings.yaml`) loaded into frozen, typed dataclasses and validated at startup | No magic numbers in code. Bad settings fail fast with a clear error. `CLAIM_SEVERITY_CONFIG` lets CI swap in a small, fast config. `safe_load` only, so a config file can never run code |
| Target definitions | Business thresholds live in a `targets` config section: severity cut points (Low < $10k ≤ Medium < $100k ≤ High) and prolonged settlement (> 365 days). Only cut points are stored, never full ranges | The generator produces raw facts (cost, days). Labelling is a separate, shared decision. Storing each boundary once means bands can never overlap or leave gaps |
| Synthetic data realism | A clean "truth" generator with a hidden cost/duration recipe, then a separate, config-driven mess-maker that injects real-world problems and writes an answer key (git-ignored, under `data/`) | Real claims data is confidential. Fault injection lets the cleaning pipeline be **measured**, not just written |
| Generator design | `claim_severity.data_generation`: one module per table, each a pure function `generate_x(settings, rng) -> DataFrame`. One seeded `numpy` Generator is passed through every step (Faker is seeded from it). Vectorised, with no row loops. World facts (industry hazard, base prices) are module constants. Tunable dials live in config | Fully reproducible from one seed. Each table can be tested on its own. Constants vs config separates how the world works from what you tune |
| Mess-maker | `messiness.py`: one small pure function per kind of damage, each returning (dirty table, answer-key rows). `make_messy()` runs them in a fixed, safe order: code migration → informative missing and orphans → invalid values → missing → disguised missing → labels → mixed formats → duplicates (last). Rates come from the `messiness` config section (`enabled: false` turns it off). Never touches IDs (except copies and orphans) or the adjuster notes. Uses its own seeded Generator | Each order step protects the next: dates are compared before they become text, numbers are broken before they become text, and copies are made last so exact duplicates stay exact. The answer key (`table, row_id, column, issue, original_value, dirty_value`) records every changed cell, so cleaning can be graded |
| Data pipeline | `python -m claim_severity.data_generation` runs `pipeline.py`: build the full truth → cut it at `end_date` (claims, financials, notes and claimants of unreported claims) → `make_messy()` → write CSVs. `SeedSequence(random_seed).spawn(2)` gives independent world and mess generators. Make (`generate_dataset`) and save (`write_dataset`) are separate functions | One reproducible command, the same on every machine. Tuning the mess never reshuffles the world. Tests check tables in memory, without writing files. CSV (not Parquet) because real source exports are CSV, and typed formats would erase the mixed-format mess. Verified: every cell that differs between `raw/` and `clean/` appears in the answer key |
| Source systems | `python -m claim_severity.source_systems` lands the six raw tables in SQLite (`data/claims.db`) **as-is**: every column is TEXT (`dtype=str`, `keep_default_na=False`, only an empty field becomes NULL), with lineage columns `_source_file` and `_loaded_at` (UTC), no keys or constraints, and one transaction. The notes become one `.txt` per note under `data/documents/notes/YYYY-MM/`, plus `index.csv` (metadata and path, written last). Re-runs replace, never append | **Land first, clean later**: the loader never "fixes" anything, so every problem stays visible and auditable, and Phase 3 cleaning can be graded against the answer key. pandas' default blank words (`N/A`, `NULL`, `None`) would silently erase disguised-missing values. Constraints would reject the duplicates. Month folders instead of claim folders: 72 vs 49,792 folders. Writing 133k small files takes about a minute (the small-files problem, which Phase 3 solves by consolidating) |
| Data profiling | `python -m claim_severity.profiling` opens `claims.db` **read-only** and writes two reports: a column profile (blanks, placeholder words, untrimmed text, distinct values, lengths) and 36 rule checks, each a plain-English rule plus SQL that counts the rows breaking it (duplicates, repeated IDs, orphans, non-ISO dates, money with symbols, business rules). Failing checks are logged as warnings; the command still succeeds | **Measure before cleaning**, the way dbt tests and Great Expectations work. The profiler never reads the mess-maker or the answer key, so it finds only what a real analyst could. Read-only mode means it cannot change the data or create an empty database by mistake. Names are quoted and values passed as `?` (no SQL injection). Dates are compared only when both are ISO, so mixed formats can't cause false alarms. Raw data is expected to fail checks, so profiling reports instead of blocking; a blocking quality gate belongs after cleaning. Near duplicates (new ID, tweaked name) slip past exact rules and are left for fuzzy matching in Phase 3 |
| Logging | Standard-library `logging`, configured once by entry points via `setup_logging()`. Modules only call `logging.getLogger(__name__)` | Timestamped, levelled, source-tagged messages. Logs go to stderr so they never corrupt real output on stdout. Optional log file. `CLAIM_SEVERITY_LOG_LEVEL` turns detail up or down without code changes. Independent of config, so it still works when config is broken |

### Simulation assumptions

The synthetic world runs on **documented assumptions**, not statistics copied from a real insurer. The values are chosen to be plausible and, more importantly, to plant clear cause-and-effect patterns for the models to rediscover. All of them are named constants in `src/claim_severity/data_generation/`, so they are easy to find and change.

| Area | Assumption (illustrative) |
|------|---------------------------|
| Claim frequency | Chance of a claim ∝ industry hazard × √employees × days on cover |
| Causes of loss | Each product line has its own causes, with a share and an injury chance (e.g. every workers' comp claim is an injury, and no property theft is) |
| Attorney at first notice | 2% baseline, +18 pts if injured, +10 pts if reported more than 30 days late |
| Final cost | Base cost by line × cause factor × injury (3×) × attorney (2.5×) × late report (1.3×) × industry hazard × size^0.15 × 5% yearly inflation × lognormal noise. 1% catastrophes (Pareto tail). Capped at the policy's coverage limit |
| Litigation | 1% baseline, +40 pts with an attorney at first notice, +3 pts if injured, +10 pts if final cost ≥ $100k |
| Days to close | Base days by line × litigation (3×) × injury (1.5×) × attorney (1.4×) × (cost / $10k)^0.25 × per-adjuster speed × lognormal noise. Capped at 10 years |
| Reserves | Reviewed about every 120 days (at most 3 reviews). Estimate of total cost = truth × lognormal noise whose sigma shrinks from 0.7 at report to 0 at close. Outstanding reserve = estimate − paid, rounded to $500 / $1,000 / $5,000 (heaping), 0 at close |
| Payments | Paid-to-date follows a slow-then-fast curve (~70% by the last review), with the rest at close, so payments sum exactly to the final cost. Types: medical (injured only), indemnity, expense (higher share when litigated) |
| Loss history | 3-year prior claims per policy, known at the policy start (`as_of_date`). Count ~ Poisson(0.5/yr × hazard × √(employees/20) × 3). Cost = count × $12k × lognormal noise. Correlates ~0.4 with future claim counts |
| Adjuster notes | First notice on the report date, built from true facts (cause, claimant contact = PII, injury or a negation such as "no injuries reported" 60% of the time, ambulance/hospital for 70% of serious injuries, attorney, late report). A review note at each reserve checkpoint (reserve up/down, lawsuit, treatment) and a closing note stating the settlement amount (deliberate leakage). Style: 30% boilerplate, 15% one letter-swap typo, 10% of adjusters always in CAPS |
| Snapshot | Data as seen on `end_date`: claims reported later (IBNR) are excluded. Open claims have no final cost, close date or duration. Reserve and payment rows dated after the snapshot are removed, so incurred = paid to date + latest reserve |
| Mess (default rates) | Missing 3% (industry, premium, cause, adjuster, age, payment type). Informative missing: the attorney flag goes blank at 4× the rate on litigated claims and ½ the rate on others. Disguised missing 1% ("N/A", "unknown", "-", "?", 999999 in state, employee count, phone). Inconsistent labels 5% (caps, Title Case, padding, abbreviations such as "GL"). Mixed formats 5% (dates as 05/01/2023, 01-May-2023, 20230501; money as $12,500.00, 12,500.00, USD 12500). Invalid values 0.2% (negative payments, ages −1/0/150/207, closed before reported). Orphans 0.2% (reserves and payments pointing at missing claims). Duplicates 1% (exact) and 0.5% near (new ID, plus a name tweak for policies and claimants). Cause codes renamed for claims reported from 2023-01-01 (storm + weather merged into WEATHER) |
| Resulting mix | About 42% Low, 51% Medium, 6.5% High (High deliberately rare). About 15% prolonged. About 10% of claims open at the snapshot, rising from ~1% for 2020 losses to ~45% for 2025 |

## 5. Repository layout

```
insurance-claim-severity-prediction/
├── .github/workflows/    # CI: lint + tests on every pull request
├── src/claim_severity/   # installable Python package: all real logic lives here
├── tests/                # pytest test suite
├── notebooks/            # exploration only; imports from src/
├── config/               # YAML settings (row counts, seeds, paths)
├── pyproject.toml        # dependencies, build settings, ruff + pytest config
└── architecture.md       # this document
```

Generated data, models and data-quality reports (`data/`, `models/`, `reports/data_quality/`) are created by the pipeline and are not committed.

Build the dataset (about 15 seconds, about 85 MB):

```bash
python -m claim_severity.data_generation
```

| Output | Contents |
|--------|----------|
| `data/raw/*.csv` | The 7 messy snapshot tables (policies, claims, claimants, reserves, payments, loss_history, notes), like exports from the insurer's systems |
| `data/answer_key/changes.csv` | Every change the mess-maker made (`table, row_id, column, issue, original_value, dirty_value`) |
| `data/answer_key/clean/*.csv` | The same tables before the mess, to grade cleaning against |

Then load the source systems (about 1.5 minutes, mostly writing the note files):

```bash
python -m claim_severity.source_systems
```

| Output | Contents |
|--------|----------|
| `data/claims.db` | SQLite "DB2": policies, claims, claimants, reserves, payments, loss_history, landed as text with `_source_file` and `_loaded_at` |
| `data/documents/notes/YYYY-MM/*.txt` | The document store, standing in for "FileNet": one file per adjuster note |
| `data/documents/index.csv` | The document catalogue: note metadata plus the path to each file |

Then profile the database (about 5 seconds, read-only):

```bash
python -m claim_severity.profiling
```

| Output | Contents |
|--------|----------|
| `reports/data_quality/column_profile.csv` | One row per column: rows, blanks, placeholder words, untrimmed values, distinct values, min/max length |
| `reports/data_quality/checks.csv` | One row per rule: check name, table, the rule in words, rows, failing rows, failing % |

Then read the story in `notebooks/01_data_quality.ipynb`: which rules break, which blanks are expected vs missing vs disguised, label spellings, date and money styles, orphans, and the Phase 3 cleaning to-do list. Notebooks only read reports and query the database read-only; they hold no pipeline logic.
