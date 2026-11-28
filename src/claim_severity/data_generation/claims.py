"""Generate the claims table: what went wrong, when, how much it cost and how long it took.

Built in small steps, one function per part of a claim's story:
    1. assign_claims   who and when (policy, loss date, report date)
    2. add_claim_details   what happened (cause, injury, attorney, adjuster)
    3. add_final_cost   how much (the hidden cost recipe)
    4. add_settlement   how long (litigation, days to close, close date)
    5. take a snapshot   what the insurer's system shows on the snapshot date

This is the clean "truth" version. Real-world messiness is added later by the mess-maker.
"""

import numpy as np
import pandas as pd

from claim_severity.config import DataGeneration
from claim_severity.data_generation.policies import INDUSTRY_HAZARD

MAX_REPORT_LAG_DAYS = 730  # nobody reports an accident more than 2 years late


# What can go wrong in each product line: cause -> (share of claims, chance someone is hurt).
# The shares in each line add up to 1.0.
CAUSES_OF_LOSS = {
    "commercial_auto": {
        "collision": (0.45, 0.35),
        "rear_end": (0.20, 0.30),
        "pedestrian": (0.05, 0.95),
        "weather": (0.12, 0.10),
        "theft": (0.10, 0.00),
        "vandalism": (0.08, 0.00),
    },
    "general_liability": {
        "slip_and_fall": (0.45, 0.90),
        "property_damage": (0.30, 0.02),
        "product_defect": (0.15, 0.40),
        "other": (0.10, 0.10),
    },
    "workers_compensation": {  # a work injury is the whole point of this cover
        "strain": (0.35, 1.00),
        "fall": (0.20, 1.00),
        "struck_by_object": (0.15, 1.00),
        "cut": (0.15, 1.00),
        "machinery": (0.10, 1.00),
        "repetitive_motion": (0.05, 1.00),
    },
    "commercial_property": {
        "water_damage": (0.35, 0.00),
        "storm": (0.25, 0.01),
        "theft": (0.15, 0.00),
        "fire": (0.15, 0.05),
        "equipment_breakdown": (0.10, 0.00),
    },
}

# Each product line has its own team of adjusters (150 people in total).
ADJUSTER_TEAM_SIZE = {
    "commercial_auto": 50,
    "general_liability": 35,
    "workers_compensation": 40,
    "commercial_property": 25,
}
LATE_REPORT_DAYS = 30  # reported more than a month after the loss


# ── Cost recipe (hidden): typical cost, then multipliers ─────────
# Typical cost (USD) of a plain claim: no injury, no lawyer, average risk, in 2020.
BASE_COST = {
    "commercial_auto": 4_000,
    "general_liability": 4_500,
    "workers_compensation": 4_000,
    "commercial_property": 8_000,
}
# Causes that are cheaper or dearer than usual (any cause not listed = 1.0).
CAUSE_COST_FACTOR = {
    "pedestrian": 2.0,
    "theft": 0.6,
    "vandalism": 0.5,
    "product_defect": 1.5,
    "machinery": 1.8,
    "repetitive_motion": 1.4,
    "cut": 0.5,
    "fire": 3.0,
    "storm": 1.5,
    "equipment_breakdown": 0.8,
}
INJURY_FACTOR = 3.0  # someone hurt: medical bills, lost wages
ATTORNEY_FACTOR = 2.5  # a lawyer pushes the settlement up
LATE_REPORT_FACTOR = 1.3  # late reporting: evidence lost, injuries got worse
YEARLY_INFLATION = 0.05  # claims get about 5% dearer every year
CATASTROPHE_RATE = 0.01  # 1 in 100 claims is a rare, very large loss


# ── Duration recipe (hidden): typical days from report to close, then multipliers ──
BASE_DAYS_TO_CLOSE = {
    "commercial_auto": 60,
    "general_liability": 110,
    "workers_compensation": 120,
    "commercial_property": 75,
}
LITIGATION_DELAY = 3.0  # court cases drag on
INJURY_DELAY = 1.5  # waiting for medical treatment to finish
ATTORNEY_DELAY = 1.4  # more back-and-forth negotiation
MAX_DAYS_TO_CLOSE = 3_650  # no claim stays open more than 10 years


def assign_claims(
    policies: pd.DataFrame, gen: DataGeneration, rng: np.random.Generator
) -> pd.DataFrame:
    """Attach each claim to a policy and give it a loss date and a report date.

    Riskier, bigger policies that were active longer in the study window get more claims.
    """
    n = gen.n_claims
    start, end = pd.Timestamp(gen.start_date), pd.Timestamp(gen.end_date)

    # The part of each policy's year that falls inside the study window.
    cover_start = policies["effective_date"].clip(lower=start)
    cover_end = (policies["expiry_date"] - pd.Timedelta(days=1)).clip(upper=end)
    days_covered = ((cover_end - cover_start).dt.days + 1).to_numpy()

    # How likely each policy is to have a claim: risk x size x time on cover.
    hazard = policies["industry"].map(INDUSTRY_HAZARD).to_numpy()
    weight = hazard * np.sqrt(policies["employee_count"].to_numpy()) * days_covered

    # Pick each claim's product line from the settings mix, then a policy from that line.
    mix = gen.product_line_mix
    product_line = rng.choice(list(mix), size=n, p=list(mix.values()))
    policy_row = np.empty(n, dtype=int)
    for line in mix:
        is_line = product_line == line
        candidates = np.flatnonzero(policies["product_line"].to_numpy() == line)
        line_weight = weight[candidates] / weight[candidates].sum()
        policy_row[is_line] = rng.choice(candidates, size=is_line.sum(), p=line_weight)

    # Loss date: a random day while the chosen policy was on cover.
    loss_offset = rng.integers(0, days_covered[policy_row])
    loss_date = cover_start.to_numpy()[policy_row] + pd.to_timedelta(loss_offset, unit="D")

    # Report date: most claims are reported within days, a few months later.
    report_lag = rng.lognormal(mean=np.log(5), sigma=1.2, size=n).round()
    report_date = loss_date + pd.to_timedelta(np.minimum(report_lag, MAX_REPORT_LAG_DAYS), unit="D")

    claims = pd.DataFrame(
        {
            "policy_id": policies["policy_id"].to_numpy()[policy_row],
            "product_line": product_line,
            "loss_date": loss_date,
            "report_date": report_date,
        }
    )

    # Claim numbers are handed out when a claim is reported, so sort by report date first.
    claims = claims.sort_values("report_date", kind="stable", ignore_index=True)
    claims.insert(0, "claim_id", [f"CLM-{i:07d}" for i in range(1, n + 1)])
    return claims


def add_claim_details(claims: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add what happened: cause of loss, injury, attorney at the start, and the adjuster.

    Everything added here is known on day one, so it is safe to use for prediction.
    """
    n = len(claims)
    cause = np.empty(n, dtype=object)
    injury_chance = np.zeros(n)
    adjuster = np.empty(n, dtype=object)
    teams = _adjuster_teams()

    for line, causes in CAUSES_OF_LOSS.items():
        is_line = (claims["product_line"] == line).to_numpy()
        names = np.array(list(causes))
        shares = [share for share, _ in causes.values()]
        hurt_chances = np.array([hurt for _, hurt in causes.values()])

        picked = rng.choice(len(names), size=is_line.sum(), p=shares)
        cause[is_line] = names[picked]
        injury_chance[is_line] = hurt_chances[picked]
        adjuster[is_line] = rng.choice(teams[line], size=is_line.sum())

    injury = rng.random(n) < injury_chance

    # Injured people and people who report late are more likely to have hired a lawyer.
    report_lag = (claims["report_date"] - claims["loss_date"]).dt.days.to_numpy()
    attorney_chance = 0.02 + 0.18 * injury + 0.10 * (report_lag > LATE_REPORT_DAYS)
    attorney = rng.random(n) < attorney_chance

    return claims.assign(
        cause_of_loss=cause,
        injury_involved=injury,
        attorney_represented=attorney,
        adjuster_id=adjuster,
    )


def _adjuster_teams() -> dict[str, list[str]]:
    """Number the adjusters ADJ-001, ADJ-002, ... team by team."""
    teams, next_id = {}, 1
    for line, size in ADJUSTER_TEAM_SIZE.items():
        teams[line] = [f"ADJ-{i:03d}" for i in range(next_id, next_id + size)]
        next_id += size
    return teams


def add_final_cost(
    claims: pd.DataFrame, policies: pd.DataFrame, gen: DataGeneration, rng: np.random.Generator
) -> pd.DataFrame:
    """Add the hidden recipe's answer: what each claim will finally cost (USD).

    Future information: only known once the claim closes. Never a day-one feature.
    """
    n = len(claims)
    policy = claims[["policy_id"]].merge(policies, on="policy_id", how="left")
    hazard = policy["industry"].map(INDUSTRY_HAZARD).to_numpy()
    report_lag = (claims["report_date"] - claims["loss_date"]).dt.days.to_numpy()
    years_in = (claims["loss_date"] - pd.Timestamp(gen.start_date)).dt.days.to_numpy() / 365.25

    # Start from a typical cost, then multiply by everything that makes it bigger or smaller.
    cost = (
        claims["product_line"].map(BASE_COST).to_numpy()
        * claims["cause_of_loss"].map(CAUSE_COST_FACTOR).fillna(1.0).to_numpy()
        * np.where(claims["injury_involved"], INJURY_FACTOR, 1.0)
        * np.where(claims["attorney_represented"], ATTORNEY_FACTOR, 1.0)
        * np.where(report_lag > LATE_REPORT_DAYS, LATE_REPORT_FACTOR, 1.0)
        * hazard
        * (policy["employee_count"].to_numpy() / 20) ** 0.15
        * (1 + YEARLY_INFLATION) ** years_in
        * rng.lognormal(mean=0, sigma=1.0, size=n)  # two similar claims never cost the same
    )

    # A rare few claims blow up (a death, a huge fire): the heavy tail.
    is_catastrophe = rng.random(n) < CATASTROPHE_RATE
    cost = np.where(is_catastrophe, cost * 5 * (1 + rng.pareto(2.0, size=n)), cost)

    # The insurer never pays more than the policy's coverage limit.
    cost = np.minimum(cost, policy["coverage_limit"].to_numpy())

    return claims.assign(final_cost=cost.round(2))


def add_settlement(claims: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add how the claim ends: whether it went to court, how long it took, and when it closed.

    All future information: none of these columns is known on day one.
    """
    n = len(claims)
    has_attorney = claims["attorney_represented"].to_numpy()
    is_injured = claims["injury_involved"].to_numpy()
    cost = claims["final_cost"].to_numpy()

    # Going to court: mostly when a lawyer is already involved, and when a lot of money is at stake.
    litigation_chance = 0.01 + 0.40 * has_attorney + 0.03 * is_injured + 0.10 * (cost >= 100_000)
    litigated = rng.random(n) < litigation_chance

    # Some adjusters are quicker than others: each one gets a personal speed factor.
    adjusters = np.sort(claims["adjuster_id"].unique())
    speed_factors = rng.lognormal(mean=0, sigma=0.25, size=len(adjusters))
    speed = dict(zip(adjusters, speed_factors, strict=True))

    # Same idea as the cost recipe: a typical duration, then multipliers.
    days = (
        claims["product_line"].map(BASE_DAYS_TO_CLOSE).to_numpy()
        * np.where(litigated, LITIGATION_DELAY, 1.0)
        * np.where(is_injured, INJURY_DELAY, 1.0)
        * np.where(has_attorney, ATTORNEY_DELAY, 1.0)
        * (cost / 10_000) ** 0.25  # bigger claims take longer to agree
        * claims["adjuster_id"].map(speed).to_numpy()
        * rng.lognormal(mean=0, sigma=0.6, size=n)
    )
    days_to_close = np.clip(days.round(), 1, MAX_DAYS_TO_CLOSE).astype(int)

    return claims.assign(
        litigated=litigated,
        days_to_close=days_to_close,
        close_date=claims["report_date"] + pd.to_timedelta(days_to_close, unit="D"),
    )


def take_snapshot(claims: pd.DataFrame, gen: DataGeneration) -> pd.DataFrame:
    """Show the claims as the insurer's system saw them on the snapshot date (end_date).

    - Claims not reported yet (IBNR) are left out: the insurer doesn't know about them.
    - Claims still open have no final cost, close date or days to close yet.

    The full truth passed in is not changed, so it can be kept for the answer key.
    """
    snapshot = pd.Timestamp(gen.end_date)
    seen = claims[claims["report_date"] <= snapshot].copy()
    is_open = seen["close_date"] > snapshot

    # Blank out the future for open claims. mask() puts a blank wherever is_open is True.
    seen["final_cost"] = seen["final_cost"].mask(is_open)
    seen["close_date"] = seen["close_date"].mask(is_open)
    seen["days_to_close"] = seen["days_to_close"].astype("Int64").mask(is_open)
    seen["status"] = np.where(is_open, "open", "closed")
    return seen
