"""Generate the loss history table: each policy's claims record from before it started.

Underwriters ask for the last 3 years of claims (a "loss run") before they sell a policy.
It is known on the policy's start date, so it is safe day-one information.
"""

import numpy as np
import pandas as pd

from claim_severity.data_generation.policies import INDUSTRY_HAZARD

HISTORY_YEARS = 3
BASE_CLAIMS_PER_YEAR = 0.5  # for an average-risk business with 20 employees
TYPICAL_PRIOR_CLAIM_COST = 12_000  # USD


def generate_loss_history(policies: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return one row per policy: claim count and total cost in the 3 years before it started.

    Riskier and bigger businesses have more past claims: the same drivers as future claims.
    """
    hazard = policies["industry"].map(INDUSTRY_HAZARD).to_numpy()
    size = policies["employee_count"].to_numpy()
    expected_claims = BASE_CLAIMS_PER_YEAR * hazard * np.sqrt(size / 20) * HISTORY_YEARS

    # Poisson: the classic way to count random events (0, 1, 2, ...) around an expected number.
    prior_count = rng.poisson(expected_claims)
    prior_cost = prior_count * TYPICAL_PRIOR_CLAIM_COST * rng.lognormal(0, 0.8, size=len(policies))

    return pd.DataFrame(
        {
            "policy_id": policies["policy_id"].to_numpy(),
            "as_of_date": policies["effective_date"].to_numpy(),
            "prior_claim_count_3yr": prior_count,
            "prior_incurred_3yr": prior_cost.round(2),
        }
    )
