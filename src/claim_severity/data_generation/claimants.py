"""Generate the claimants table: the person or business asking to be paid on each claim.

One claimant per claim. Built from the full truth (it needs the final cost), so it covers
every claim. The pipeline keeps only the claimants of claims visible in the snapshot.
"""

import numpy as np
import pandas as pd
from faker import Faker

# Who the claimant usually is, by product line: type -> share (shares add up to 1.0).
CLAIMANT_TYPES = {
    "commercial_auto": {"third_party_driver": 0.65, "insured_driver": 0.35},
    "general_liability": {"customer": 0.70, "member_of_public": 0.30},
    "workers_compensation": {"employee": 1.00},
    "commercial_property": {"insured_business": 1.00},
}
# Some causes decide who the claimant is, whatever the product line.
CLAIMANT_BY_CAUSE = {
    "pedestrian": "pedestrian",
    "theft": "insured_business",  # the business claims for its own stolen goods
    "vandalism": "insured_business",
}
SERIOUS_CLAIM_COST = 30_000  # above this, serious injuries become much more likely

# Injury types: (share for smaller claims, share for serious claims). Each column adds up to 1.0.
INJURY_TYPES = {
    "soft_tissue": (0.45, 0.15),
    "back": (0.25, 0.20),
    "fracture": (0.15, 0.25),
    "head": (0.05, 0.20),
    "burn": (0.05, 0.10),
    "other": (0.05, 0.10),
}


def generate_claimants(claims: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return one claimant per claim: who they are, their age, contact number and injury."""
    n = len(claims)
    fake = Faker("en_US")
    fake.seed_instance(int(rng.integers(0, 2**32)))

    claimant_type = np.empty(n, dtype=object)
    for line, types in CLAIMANT_TYPES.items():
        is_line = (claims["product_line"] == line).to_numpy()
        claimant_type[is_line] = rng.choice(list(types), size=is_line.sum(), p=list(types.values()))
    for cause, who in CLAIMANT_BY_CAUSE.items():
        claimant_type[(claims["cause_of_loss"] == cause).to_numpy()] = who
    is_business = claimant_type == "insured_business"

    # People get a person's name and an age. A business has a company name and no age.
    full_name = [fake.company() if biz else fake.name() for biz in is_business]
    age = rng.normal(loc=42, scale=13, size=n).round().clip(16, 85)
    age_at_loss = pd.Series(age, dtype="Int64").mask(is_business)

    # Injury type only exists when someone was hurt. Expensive claims had worse injuries.
    injury_type = np.full(n, None, dtype=object)
    is_serious = (claims["final_cost"] >= SERIOUS_CLAIM_COST).to_numpy()
    is_injured = claims["injury_involved"].to_numpy()
    names = list(INJURY_TYPES)
    for serious, column in [(False, 0), (True, 1)]:
        rows = is_injured & (is_serious == serious)
        shares = [pair[column] for pair in INJURY_TYPES.values()]
        injury_type[rows] = rng.choice(names, size=rows.sum(), p=shares)

    return pd.DataFrame(
        {
            "claimant_id": [f"CLT-{i:07d}" for i in range(1, n + 1)],
            "claim_id": claims["claim_id"].to_numpy(),
            "claimant_type": claimant_type,
            "full_name": full_name,
            "age_at_loss": age_at_loss,
            "phone_number": [fake.phone_number() for _ in range(n)],
            "injury_type": injury_type,
        }
    )
