"""Generate the money trail of each claim: reserves (estimates) and payments (cash paid).

Both tables come from the same checkpoints in a claim's life:

    reported ──── review ──── review ──── closed
    (first guess)  (better guesses, payments)  (final payment, reserve -> 0)

Built from the full claims truth. Rows dated after the snapshot are removed later.
"""

import numpy as np
import pandas as pd

from claim_severity.config import DataGeneration

REVIEW_EVERY_DAYS = 120  # an adjuster reviews an open claim about every four months
MAX_REVIEWS = 3  # long claims still get at most 3 reviews between report and close
FIRST_GUESS_NOISE = 0.7  # how far off the day-one estimate can be; shrinks to 0 by the close
PAID_BEFORE_CLOSE = 0.7  # by the last review, up to ~70% of the cost has been paid


# What each payment is for, by (someone injured?, went to court?): type -> share.
# medical = doctors and hospitals, indemnity = compensation, expense = lawyers and experts.
PAYMENT_TYPE_SHARES = {
    (True, True): {"medical": 0.40, "indemnity": 0.30, "expense": 0.30},
    (True, False): {"medical": 0.55, "indemnity": 0.35, "expense": 0.10},
    (False, True): {"indemnity": 0.60, "expense": 0.40},
    (False, False): {"indemnity": 0.90, "expense": 0.10},
}


def build_checkpoints(claims: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One row per moment the claim is looked at: reported, a few reviews, and closed.

    progress goes from 0 (reported) to 1 (closed). At each checkpoint we record the
    adjuster's estimate of the total cost and how much has been paid so far.
    """
    days_to_close = claims["days_to_close"].to_numpy()
    n_reviews = np.minimum(days_to_close // REVIEW_EVERY_DAYS, MAX_REVIEWS)
    n_points = n_reviews + 2  # reported + reviews + closed

    # Repeat each claim once per checkpoint, then number the checkpoints 0, 1, 2, ...
    claim_row = np.repeat(np.arange(len(claims)), n_points)
    first_row_of_claim = np.repeat(np.cumsum(n_points) - n_points, n_points)
    step = np.arange(len(claim_row)) - first_row_of_claim
    progress = step / (n_points[claim_row] - 1)

    days_in = (progress * days_to_close[claim_row]).round()
    event_date = claims["report_date"].to_numpy()[claim_row] + pd.to_timedelta(days_in, unit="D")
    true_cost = claims["final_cost"].to_numpy()[claim_row]

    # Early estimates are rough; they get more accurate as the claim matures.
    estimate = true_cost * rng.lognormal(mean=0, sigma=FIRST_GUESS_NOISE * (1 - progress))

    # Payments start slowly and speed up; the rest is paid on the day the claim closes.
    paid_to_date = np.where(progress == 1, true_cost, true_cost * PAID_BEFORE_CLOSE * progress**1.5)

    return pd.DataFrame(
        {
            "claim_id": claims["claim_id"].to_numpy()[claim_row],
            "event_date": event_date,
            "progress": progress,
            "estimate": estimate,
            "paid_to_date": paid_to_date,
        }
    )


def generate_reserves(checkpoints: pd.DataFrame) -> pd.DataFrame:
    """One row per reserve change: the money the adjuster still expects to pay.

    reserve = estimated total cost - paid so far (never below 0), in round numbers.
    It drops to 0 when the claim closes.
    """
    outstanding = np.maximum(checkpoints["estimate"] - checkpoints["paid_to_date"], 0)
    outstanding = np.where(checkpoints["progress"] == 1, 0, _round_like_an_adjuster(outstanding))
    n = len(checkpoints)
    return pd.DataFrame(
        {
            "reserve_id": [f"RSV-{i:07d}" for i in range(1, n + 1)],
            "claim_id": checkpoints["claim_id"].to_numpy(),
            "reserve_date": checkpoints["event_date"].to_numpy(),
            "outstanding_reserve": outstanding,
        }
    )


def _round_like_an_adjuster(amount: np.ndarray) -> np.ndarray:
    """People set reserves in round numbers: nearest $500, $1,000 or $5,000 by size."""
    step = np.select([amount < 10_000, amount < 100_000], [500, 1_000], default=5_000)
    return (np.round(amount / step) * step).astype(float)


def generate_payments(
    checkpoints: pd.DataFrame, claims: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """One row per payment: the cash paid out between one checkpoint and the next.

    For a closed claim, its payments add up exactly to its final cost.
    """
    # Each payment = increase in "paid so far" since the claim's previous checkpoint.
    paid = checkpoints["paid_to_date"].round(2)
    amount = (paid - paid.shift(1)).where(checkpoints["progress"] > 0, 0).round(2)
    payments = checkpoints.assign(amount=amount)[amount > 0]

    # What the money was for depends on the claim: medical only if someone was hurt.
    details = claims.set_index("claim_id").loc[payments["claim_id"]]
    payment_type = np.empty(len(payments), dtype=object)
    for (injured, litigated), shares in PAYMENT_TYPE_SHARES.items():
        rows = (details["injury_involved"].to_numpy() == injured) & (
            details["litigated"].to_numpy() == litigated
        )
        payment_type[rows] = rng.choice(list(shares), size=rows.sum(), p=list(shares.values()))

    n = len(payments)
    return pd.DataFrame(
        {
            "payment_id": [f"PAY-{i:07d}" for i in range(1, n + 1)],
            "claim_id": payments["claim_id"].to_numpy(),
            "payment_date": payments["event_date"].to_numpy(),
            "amount": payments["amount"].to_numpy(),
            "payment_type": payment_type,
        }
    )


def snapshot_financials(
    reserves: pd.DataFrame, payments: pd.DataFrame, gen: DataGeneration
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only the money rows the system had recorded by the snapshot date (end_date).

    Claims not reported yet (IBNR) lose all their rows, because all of them come later.
    """
    snapshot = pd.Timestamp(gen.end_date)
    reserves_seen = reserves[reserves["reserve_date"] <= snapshot].reset_index(drop=True)
    payments_seen = payments[payments["payment_date"] <= snapshot].reset_index(drop=True)
    return reserves_seen, payments_seen
