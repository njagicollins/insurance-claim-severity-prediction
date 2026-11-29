"""Damage the snapshot tables on purpose, like real systems do, and record every change.

Each kind of damage is one small function that returns (damaged table, answer-key rows).
The answer key lets you grade your cleaning later: which rows, which columns, what changed.
Adjuster notes are never touched: their messiness is already built in.
"""

from datetime import date

import numpy as np
import pandas as pd

from claim_severity.config import Messiness

# The column that identifies a row in each table (the answer key points at rows with it).
ID_COLUMNS = {
    "policies": "policy_id",
    "claims": "claim_id",
    "claimants": "claimant_id",
    "reserves": "reserve_id",
    "payments": "payment_id",
    "loss_history": "policy_id",
}
ANSWER_KEY_COLUMNS = ["table", "row_id", "column", "issue", "original_value", "dirty_value"]

# ── Missing values ────────────────────────────────────────────────
RANDOM_MISSING_COLUMNS = {
    "policies": ["industry", "annual_premium"],
    "claims": ["cause_of_loss", "adjuster_id"],
    "claimants": ["age_at_loss"],
    "payments": ["payment_type"],
}
DISGUISED_MISSING_COLUMNS = {
    "policies": ["state", "employee_count"],
    "claimants": ["phone_number"],
}
TEXT_PLACEHOLDERS = ["N/A", "unknown", "-", "?"]  # what old systems type instead of a blank
NUMBER_PLACEHOLDER = 999_999
INFORMATIVE_BOOST = 4.0  # litigated claims lose their attorney flag 4x as often as usual


def add_random_missing(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blank random cells, as if someone skipped a field during data entry."""
    keys = []
    for column in RANDOM_MISSING_COLUMNS.get(table_name, []):
        hit = _pick_cells(table, column, rate, rng)
        keys.append(_record(table, table_name, hit, column, "missing", dirty=None))
        table = table.assign(**{column: table[column].mask(hit)})
    return table, _combine(keys)


def add_informative_missing(
    claims: pd.DataFrame, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blank the attorney flag, far more often on claims that went to court.

    Busy, disputed files are messier, so here the blank itself is a clue.
    """
    chance = np.where(claims["litigated"], rate * INFORMATIVE_BOOST, rate / 2)
    hit = rng.random(len(claims)) < chance
    key = _record(claims, "claims", hit, "attorney_represented", "missing_informative", dirty=None)
    return claims.assign(attorney_represented=claims["attorney_represented"].mask(hit)), key


def add_disguised_missing(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill random cells with fake values that mean "unknown": "N/A", "-", 999999."""
    keys = []
    for column in DISGUISED_MISSING_COLUMNS.get(table_name, []):
        hit = _pick_cells(table, column, rate, rng)
        if pd.api.types.is_numeric_dtype(table[column]):
            placeholders = np.full(hit.sum(), NUMBER_PLACEHOLDER)
        else:
            placeholders = rng.choice(TEXT_PLACEHOLDERS, size=hit.sum())
        keys.append(_record(table, table_name, hit, column, "disguised_missing", placeholders))
        damaged = table[column].copy()
        damaged[hit] = placeholders
        table = table.assign(**{column: damaged})
    return table, _combine(keys)


# ── Duplicates ────────────────────────────────────────────────────
# Near-duplicates get a fresh ID plus a small change to one text column
# (payments get no change: the classic "same payment keyed in twice").
NEAR_DUPLICATE_TWEAKS = {
    "policies": "insured_name",
    "claimants": "full_name",
    "payments": None,
}


def add_duplicates(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy random rows exactly, ID and all, as if a batch was loaded twice."""
    copies = table[rng.random(len(table)) < rate]
    id_column = ID_COLUMNS[table_name]
    ids = copies[id_column].to_numpy()
    key = _link_key(table_name, id_column, ids, ids, "duplicate")
    return _add_rows(table, copies, id_column), key


def add_near_duplicates(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy random rows under a new ID with a tiny change, as if someone re-keyed them."""
    if table_name not in NEAR_DUPLICATE_TWEAKS:
        return table, _combine([])
    id_column = ID_COLUMNS[table_name]
    copies = table[rng.random(len(table)) < rate].copy()
    source_ids = copies[id_column].to_numpy()
    copies[id_column] = _new_ids(table[id_column], len(copies))
    column = NEAR_DUPLICATE_TWEAKS[table_name]
    if column is not None:
        copies[column] = _tweak_text(copies[column], rng)
    key = _link_key(table_name, id_column, copies[id_column], source_ids, "near_duplicate")
    return _add_rows(table, copies, id_column), key


def _tweak_text(text: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Change text the way a second clerk would: caps, a stray space, a full stop."""
    versions = [
        text.str.upper(),
        text + " ",
        text + ".",
        " " + text,
    ]
    return pd.Series(_pick_version(versions, rng), text.index)


def _new_ids(existing: pd.Series, count: int) -> list[str]:
    """Next IDs in the same style, e.g. after POL-020000 come POL-020001, POL-020002, ..."""
    if count == 0:
        return []
    prefix, digits = existing.iloc[0].split("-")
    start = existing.str.split("-").str[1].astype(int).max() + 1
    return [f"{prefix}-{i:0{len(digits)}d}" for i in range(start, start + count)]


def _add_rows(table: pd.DataFrame, copies: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """Add the copies and sort by ID, like a system export (exact copies land beside their twin)."""
    combined = pd.concat([table, copies], ignore_index=True)
    return combined.sort_values(id_column, kind="stable", ignore_index=True)


# ── Inconsistent labels ───────────────────────────────────────────
LABEL_COLUMNS = {
    "policies": ["product_line", "industry"],
    "claims": ["product_line"],
    "claimants": ["claimant_type", "injury_type"],
    "payments": ["payment_type"],
}
# Short forms people type by hand (labels without one get "Title Case" instead).
ABBREVIATIONS = {
    "commercial_auto": "Comm Auto",
    "commercial_property": "Comm Prop",
    "general_liability": "GL",
    "workers_compensation": "Workers Comp",
    "professional_services": "Prof Svcs",
    "soft_tissue": "soft tiss",
    "insured_driver": "ins driver",
    "third_party_driver": "3rd party driver",
}


def add_inconsistent_labels(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write one category several ways: "Comm Auto", "COMMERCIAL_AUTO", " commercial_auto "."""
    keys = []
    for column in LABEL_COLUMNS.get(table_name, []):
        hit = _pick_cells(table, column, rate, rng)
        labels = table.loc[hit, column]
        spaced = labels.str.replace("_", " ").str.title()
        versions = [
            labels.str.upper(),
            spaced,
            " " + labels + " ",
            labels.map(ABBREVIATIONS).fillna(spaced),
        ]
        dirty = _pick_version(versions, rng)
        keys.append(_record(table, table_name, hit, column, "inconsistent_label", dirty))
        table = _overwrite(table, column, hit, dirty)
    return table, _combine(keys)


# ── Mixed formats ─────────────────────────────────────────────────
MIXED_FORMAT_COLUMNS = {
    "policies": ["effective_date", "annual_premium"],
    "claims": ["loss_date", "report_date"],
    "payments": ["payment_date", "amount"],
}
DATE_FORMATS = ["%m/%d/%Y", "%d-%b-%Y", "%Y%m%d"]  # 05/01/2023, 01-May-2023, 20230501
MONEY_FORMATS = ["${:,.2f}", "{:,.2f}", "USD {:.0f}"]  # $12,500.00, 12,500.00, USD 12500


def add_mixed_formats(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn some dates and amounts into text in other styles, as if merged from another system."""
    keys = []
    for column in MIXED_FORMAT_COLUMNS.get(table_name, []):
        hit = _pick_cells(table, column, rate, rng)
        values = table.loc[hit, column]
        if pd.api.types.is_datetime64_any_dtype(values):
            versions = [values.dt.strftime(fmt) for fmt in DATE_FORMATS]
        else:
            versions = [values.map(fmt.format) for fmt in MONEY_FORMATS]
        dirty = _pick_version(versions, rng)
        keys.append(_record(table, table_name, hit, column, "mixed_format", dirty))
        table = _overwrite(table, column, hit, dirty)
    return table, _combine(keys)


# ── Code migration ────────────────────────────────────────────────
# On the migration date the claims system switched to new cause-of-loss codes.
# Two old codes were merged into one (storm + weather -> WEATHER), so you can't map back.
CAUSE_CODE_MIGRATION = {
    "collision": "VEH_COLLISION",
    "cut": "LACERATION",
    "equipment_breakdown": "EQUIP_FAILURE",
    "fall": "FALL_FROM_HEIGHT",
    "fire": "FIRE",
    "machinery": "MACHINE_CONTACT",
    "other": "OTHER",
    "pedestrian": "VEH_PEDESTRIAN",
    "product_defect": "PRODUCT_LIAB",
    "property_damage": "PROP_DAMAGE",
    "rear_end": "VEH_REAR_END",
    "repetitive_motion": "CUMULATIVE_TRAUMA",
    "slip_and_fall": "SLIP_TRIP",
    "storm": "WEATHER",
    "strain": "STRAIN_SPRAIN",
    "struck_by_object": "STRUCK_BY",
    "theft": "THEFT",
    "vandalism": "VANDALISM",
    "water_damage": "WATER",
    "weather": "WEATHER",
}


def add_code_migration(
    claims: pd.DataFrame, migration_date: date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename cause-of-loss codes on claims reported from the migration date onwards."""
    hit = (
        (claims["report_date"] >= pd.Timestamp(migration_date)) & claims["cause_of_loss"].notna()
    ).to_numpy()
    new_codes = claims.loc[hit, "cause_of_loss"].map(CAUSE_CODE_MIGRATION)
    key = _record(claims, "claims", hit, "cause_of_loss", "code_migration", new_codes)
    return _overwrite(claims, "cause_of_loss", hit, new_codes), key


# ── Impossible values ─────────────────────────────────────────────
IMPOSSIBLE_AGES = [-1, 0, 150, 207]  # a minus sign, a skipped field saved as 0, finger slips


def add_invalid_values(
    table: pd.DataFrame, table_name: str, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Break the rules of the world: negative payments, age 150, closed before it was reported."""
    if table_name not in INVALID_RULES:
        return table, _combine([])
    column, make_bad = INVALID_RULES[table_name]
    hit = _pick_cells(table, column, rate, rng)
    bad = make_bad(table[hit], rng)
    key = _record(table, table_name, hit, column, "invalid_value", bad)
    damaged = table[column].copy()  # same type as before: these look like normal values
    damaged[hit] = bad
    return table.assign(**{column: damaged}), key


def _negative_amount(rows: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    return -rows["amount"].to_numpy()


def _impossible_age(rows: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(IMPOSSIBLE_AGES, size=len(rows))


def _closed_before_reported(rows: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    days_early = pd.to_timedelta(rng.integers(1, 31, size=len(rows)), unit="D")
    return rows["report_date"] - days_early


# Which column breaks in each table, and how.
INVALID_RULES = {
    "payments": ("amount", _negative_amount),
    "claimants": ("age_at_loss", _impossible_age),
    "claims": ("close_date", _closed_before_reported),
}


# ── Orphans ───────────────────────────────────────────────────────
ORPHAN_TABLES = ["reserves", "payments"]


def add_orphans(
    table: pd.DataFrame,
    table_name: str,
    claims: pd.DataFrame,
    rate: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point some rows at claims that don't exist, as if the claim was purged or mistyped."""
    if table_name not in ORPHAN_TABLES:
        return table, _combine([])
    hit = _pick_cells(table, "claim_id", rate, rng)
    fake_ids = _new_ids(claims["claim_id"], hit.sum())  # numbers past the last real claim
    key = _record(table, table_name, hit, "claim_id", "orphan", fake_ids)
    damaged = table["claim_id"].copy()
    damaged[hit] = fake_ids
    return table.assign(claim_id=damaged), key


# ── Run everything ────────────────────────────────────────────────
def make_messy(
    tables: dict[str, pd.DataFrame], mess: Messiness, rng: np.random.Generator
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Damage the snapshot tables in a safe order and return (dirty tables, answer key).

    `tables` must hold "claims"; other tables are optional. Tables not in ID_COLUMNS
    (like the adjuster notes) are passed through untouched.
    """
    dirty = dict(tables)  # a new dict, so the caller's dict is not changed
    if not mess.enabled:
        return dirty, _combine([])
    keys = []

    # 1. The system change comes first: it needs real dates and the original codes.
    dirty["claims"], key = add_code_migration(dirty["claims"], mess.code_migration_date)
    keys.append(key)

    # 2. Damage that only one or two tables get.
    dirty["claims"], key = add_informative_missing(dirty["claims"], mess.missing_rate, rng)
    keys.append(key)
    for name in ORPHAN_TABLES:
        if name in dirty:
            dirty[name], key = add_orphans(
                dirty[name], name, tables["claims"], mess.orphan_rate, rng
            )
            keys.append(key)

    # 3. Damage every table can get, in an order where no step breaks the next:
    #    numbers break before they turn into text, and copies are made last so they copy the mess.
    steps = [
        (add_invalid_values, mess.invalid_value_rate),
        (add_random_missing, mess.missing_rate),
        (add_disguised_missing, mess.disguised_missing_rate),
        (add_inconsistent_labels, mess.inconsistent_label_rate),
        (add_mixed_formats, mess.mixed_format_rate),
        (add_duplicates, mess.duplicate_rate),
        (add_near_duplicates, mess.near_duplicate_rate),
    ]
    for name in ID_COLUMNS:
        if name not in dirty:
            continue
        for damage, rate in steps:
            dirty[name], key = damage(dirty[name], name, rate, rng)
            keys.append(key)
    return dirty, _combine(keys)


# ── Helpers ───────────────────────────────────────────────────────
def _pick_cells(
    table: pd.DataFrame, column: str, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Choose about `rate` of the rows, skipping cells that are already blank."""
    return (rng.random(len(table)) < rate) & table[column].notna().to_numpy()


def _record(
    table: pd.DataFrame, table_name: str, hit: np.ndarray, column: str, issue: str, dirty
) -> pd.DataFrame:
    """Answer-key rows for one change: which rows, which column, what it was, what it became."""
    rows = table[hit]
    return pd.DataFrame(
        {
            "table": table_name,
            "row_id": rows[ID_COLUMNS[table_name]].to_numpy(),
            "column": column,
            "issue": issue,
            "original_value": rows[column].astype(str).to_numpy(),
            "dirty_value": dirty if dirty is None else pd.Series(dirty).astype(str).to_numpy(),
        },
        columns=ANSWER_KEY_COLUMNS,
    )


def _combine(keys: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack answer-key pieces into one table (an empty one if nothing changed)."""
    keys = [key for key in keys if not key.empty]  # pandas warns about stackig empty tables
    if not keys:
        return pd.DataFrame(columns=ANSWER_KEY_COLUMNS)
    return pd.concat(keys, ignore_index=True)


def _link_key(table_name: str, id_column: str, row_ids, source_ids, issue: str) -> pd.DataFrame:
    """Answer-key rows for whole-row copies: this row (row_id) is a copy of that one."""
    return pd.DataFrame(
        {
            "table": table_name,
            "row_id": np.asarray(row_ids, dtype=str),
            "column": id_column,
            "issue": issue,
            "original_value": np.asarray(source_ids, dtype=str),
            "dirty_value": np.asarray(row_ids, dtype=str),
        },
        columns=ANSWER_KEY_COLUMNS,
    )


def _pick_version(versions: list[pd.Series], rng: np.random.Generator) -> np.ndarray:
    """For each row, roll a die and keep that row's value from one of the versions."""
    choice = rng.integers(len(versions), size=len(versions[0]))
    return np.select([choice == i for i in range(len(versions))], versions)


def _overwrite(table: pd.DataFrame, column: str, hit: np.ndarray, values) -> pd.DataFrame:
    """A new table where the chosen cells of one column hold new values (mixed types allowed)."""
    if not hit.any():
        return table  # nothing to change: keep the column's type as it was
    values_before = table[column]
    if pd.api.types.is_datetime64_any_dtype(values_before):
        values_before = values_before.dt.strftime("%Y-%m-%d")  # untouched dates stay ISO text
    damaged = values_before.astype(object)
    damaged[hit] = values
    return table.assign(**{column: damaged})
