"""Generate adjuster notes: the free text adjusters type into the claims system.

Each claim gets notes at different moments:
    1. first notice   written on the report date: safe day-one text
    2. reviews        written while the claim is open: future information
    3. closing        written on the close date: pure leakage ("settled for $X")

The words come from the claim's true facts, so the text carries real signal.
Shorthand, negation ("no injuries reported") and personal data are there on purpose.
"""

import numpy as np
import pandas as pd

from claim_severity.config import DataGeneration
from claim_severity.data_generation.claimants import SERIOUS_CLAIM_COST
from claim_severity.data_generation.claims import LATE_REPORT_DAYS

# ── Phrase banks: each fact has a few ways an adjuster might write it ──
OPENINGS = ["FNOL:", "First notice:", "Initial report:", "New claim:"]

CAUSE_PHRASES = {
    "collision": [
        "insd vehicle collided w/ another vehicle at intersection",
        "MVA, insd hit other car changing lanes",
    ],
    "rear_end": ["insd vehicle rear-ended at red light", "rear end collision in heavy traffic"],
    "pedestrian": ["pedestrian struck by insd vehicle", "insd driver hit pedestrian in crosswalk"],
    "weather": ["vehicle slid on icy road", "hail damage to insd vehicle"],
    "theft": ["break-in reported, items stolen", "theft of insd property overnight"],
    "vandalism": ["vehicle vandalized overnight", "windows smashed, vandalism reported"],
    "slip_and_fall": [
        "clmt slipped on wet floor in store",
        "trip and fall on uneven floor at premises",
    ],
    "property_damage": [
        "insd damaged neighbour property during work",
        "third party property damaged by insd",
    ],
    "product_defect": [
        "clmt alleges defective product caused harm",
        "product malfunction reported by customer",
    ],
    "other": ["incident at insd premises", "general liability incident reported"],
    "strain": ["ee strained back lifting boxes", "employee pulled muscle moving stock"],
    "fall": ["ee fell from ladder", "employee fell on stairs at work"],
    "struck_by_object": ["ee struck by falling object", "employee hit by swinging door"],
    "cut": ["ee cut hand on blade", "laceration from sharp tool"],
    "machinery": ["ee hand caught in machinery", "injury from press machine"],
    "repetitive_motion": [
        "ee reports wrist pain from repetitive work",
        "carpal tunnel symptoms reported",
    ],
    "water_damage": ["burst pipe flooded premises", "water leak damaged stock"],
    "storm": ["roof damaged in storm", "wind damage to building"],
    "fire": ["fire in kitchen area of premises", "electrical fire damaged warehouse"],
    "equipment_breakdown": ["boiler breakdown", "compressor failure, equipment down"],
}

INJURY_PHRASES = {
    "soft_tissue": ["c/o neck pain", "soft tissue inj to shoulder"],
    "back": ["c/o lower back pain", "back inj reported"],
    "fracture": ["possible fx left arm", "fx confirmed by xray"],
    "head": ["head inj, possible concussion", "hit head, dizzy at scene"],
    "burn": ["burns to hands", "2nd degree burns reported"],
    "other": ["minor inj reported", "bruising reported"],
}
# Negation trap: these mention "injury" but mean there was NO injury.
NO_INJURY_PHRASES = ["no injuries reported", "clmt denies injury", "no inj at scene"]
SERIOUS_PHRASES = ["transported by ambulance", "hospitalized overnight", "surgery recommended"]
ATTORNEY_PHRASES = [
    "atty involved per clmt",
    "clmt represented by counsel",
    "rec'd letter of rep from atty",
]
CONTACT_FORMATS = [
    "clmt {name} ph {phone}",
    "contact: {name}, {phone}",
    "spoke w/ {name} at {phone}",
]


# Later notes: written after day one, so using them at day one is leakage.
REVIEW_OPENINGS = ["Review:", "File review:", "Status update:", "Diary:"]
TREATMENT_PHRASES = ["clmt still treating", "IME scheduled", "PT ongoing", "awaiting med records"]
CLOSING_FORMATS = [
    "claim settled for {amount}, file closed.",
    "final pymt issued, total paid {amount}. closing file.",
    "closed, paid {amount}.",
]

# Writing style: how real notes differ from tidy sentences.
BOILERPLATE = ["Coverage confirmed.", "Will f/u in 30 days.", "Diary set.", "Pls see file."]
ADD_BOILERPLATE = 0.3  # share of notes with copy-paste filler
TYPO_RATE = 0.15  # share of notes with one typo
CAPS_ADJUSTER_SHARE = 0.1  # share of adjusters who type in ALL CAPS

MENTION_NO_INJURY = 0.6  # adjusters often note "no injuries", but not always
MENTION_SERIOUS = 0.7  # most serious injuries are already clear on day one


def generate_first_notes(
    claims: pd.DataFrame, claimants: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Write one first-notice note per claim, on its report date, from the claim's facts."""
    n = len(claims)
    people = claimants.set_index("claim_id").loc[claims["claim_id"]]
    is_injured = claims["injury_involved"].to_numpy()
    is_serious = (claims["final_cost"] >= SERIOUS_CLAIM_COST).to_numpy()
    report_lag = (claims["report_date"] - claims["loss_date"]).dt.days.to_numpy()

    # One piece of text per fact; "" means "nothing to say about this".
    what_happened = _phrase_for_each(claims["cause_of_loss"].to_numpy(), CAUSE_PHRASES, rng)
    contact = [
        rng.choice(CONTACT_FORMATS).format(name=name, phone=phone)
        for name, phone in zip(people["full_name"], people["phone_number"], strict=True)
    ]
    injury = np.where(
        is_injured,
        _phrase_for_each(people["injury_type"].to_numpy(), INJURY_PHRASES, rng),
        _sometimes(rng.choice(NO_INJURY_PHRASES, size=n), MENTION_NO_INJURY, rng),
    )
    serious = np.where(
        is_injured & is_serious,
        _sometimes(rng.choice(SERIOUS_PHRASES, size=n), MENTION_SERIOUS, rng),
        "",
    )
    attorney = np.where(claims["attorney_represented"], rng.choice(ATTORNEY_PHRASES, size=n), "")
    late = np.where(
        report_lag > LATE_REPORT_DAYS, [f"rptd {d} days after loss" for d in report_lag], ""
    )

    opening = rng.choice(OPENINGS, size=n)
    parts = zip(what_happened, contact, injury, serious, attorney, late, strict=True)
    text = [
        f"{start} " + ". ".join(p for p in row if p) + "."
        for start, row in zip(opening, parts, strict=True)
    ]

    return pd.DataFrame(
        {
            "claim_id": claims["claim_id"].to_numpy(),
            "note_date": claims["report_date"].to_numpy(),
            "adjuster_id": claims["adjuster_id"].to_numpy(),
            "note_type": "first_notice",
            "note_text": text,
        }
    )


def _phrase_for_each(
    keys: np.ndarray, phrase_bank: dict[str, list[str]], rng: np.random.Generator
) -> np.ndarray:
    """For each row, pick one phrase from the list that belongs to that row's key ("" if none)."""
    picked = np.full(len(keys), "", dtype=object)
    for key, options in phrase_bank.items():
        rows = keys == key
        picked[rows] = rng.choice(options, size=rows.sum())
    return picked


def _sometimes(phrases: np.ndarray, chance: float, rng: np.random.Generator) -> np.ndarray:
    """Keep each phrase with the given chance, otherwise leave it out ("")."""
    return np.where(rng.random(len(phrases)) < chance, phrases, "")


def generate_later_notes(
    checkpoints: pd.DataFrame, claims: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Write a note at every review and at the close. All of it is future information.

    Reviews say how the claim is going (reserve up or down, lawsuit, treatment).
    The closing note states the settlement amount: the answer itself.
    """
    later = checkpoints[checkpoints["progress"] > 0].copy()
    facts = claims.set_index("claim_id").loc[later["claim_id"]]
    n = len(later)
    is_close = (later["progress"] == 1).to_numpy()
    is_litigated = facts["litigated"].to_numpy()
    is_injured = facts["injury_involved"].to_numpy()

    # Did the adjuster's estimate go up or down since the previous checkpoint of the same claim?
    previous_estimate = checkpoints["estimate"].shift(1).loc[later.index].to_numpy()
    went_up = later["estimate"].to_numpy() > previous_estimate
    reserve = np.where(went_up, "reserve increased", "reserve reduced")

    # The lawsuit appears in the first review; later reviews say it is still going.
    review_number = checkpoints.groupby("claim_id", sort=False).cumcount().loc[later.index]
    first_review = (review_number == 1).to_numpy()
    lawsuit = np.select(
        [is_litigated & first_review, is_litigated],
        ["suit filed by clmt atty", "litigation ongoing, defense counsel assigned"],
        default="",
    )
    treatment = np.where(is_injured, rng.choice(TREATMENT_PHRASES, size=n), "")

    opening = rng.choice(REVIEW_OPENINGS, size=n)
    parts = zip(reserve, lawsuit, treatment, strict=True)
    review_text = [
        f"{start} " + ". ".join(p for p in row if p) + "."
        for start, row in zip(opening, parts, strict=True)
    ]

    # The closing note gives away the final cost.
    settled_for = [f"${cost:,.0f}" for cost in facts["final_cost"]]
    closing_template = np.where(
        is_litigated,
        "case settled at mediation for {amount}. file closed.",
        rng.choice(CLOSING_FORMATS, size=n),
    )
    closing_text = [t.format(amount=a) for t, a in zip(closing_template, settled_for, strict=True)]

    return pd.DataFrame(
        {
            "claim_id": later["claim_id"].to_numpy(),
            "note_date": later["event_date"].to_numpy(),
            "adjuster_id": facts["adjuster_id"].to_numpy(),
            "note_type": np.where(is_close, "closing", "review"),
            "note_text": np.where(is_close, closing_text, review_text),
        }
    )


def apply_writing_style(notes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Make notes read like real ones: copy-paste filler, the odd typo, some adjusters in CAPS."""
    n = len(notes)
    text = notes["note_text"].tolist()

    # Boilerplate: stock phrases pasted onto many notes. They carry no meaning.
    add_filler = rng.random(n) < ADD_BOILERPLATE
    filler = rng.choice(BOILERPLATE, size=n)
    text = [f"{t} {f}" if add else t for t, f, add in zip(text, filler, add_filler, strict=True)]

    # Typos: fast typing swaps two letters in a word.
    has_typo = rng.random(n) < TYPO_RATE
    text = [
        _swap_two_letters(t, rng) if typo else t for t, typo in zip(text, has_typo, strict=True)
    ]

    # Habit: a few adjusters write everything in capital letters.
    adjusters = np.sort(notes["adjuster_id"].unique())
    n_shouting = round(len(adjusters) * CAPS_ADJUSTER_SHARE)
    shouting = set(rng.choice(adjusters, size=n_shouting, replace=False))
    in_caps = notes["adjuster_id"].isin(shouting).to_numpy()
    text = [t.upper() if caps else t for t, caps in zip(text, in_caps, strict=True)]

    return notes.assign(note_text=text)


def _swap_two_letters(text: str, rng: np.random.Generator) -> str:
    """Swap two neighbouring letters in one random word of 4+ letters ("injury" -> "injruy")."""
    words = text.split(" ")
    candidates = [i for i, word in enumerate(words) if len(word) >= 4 and word.isalpha()]
    if not candidates:
        return text
    i = candidates[rng.integers(len(candidates))]
    word = words[i]
    j = rng.integers(len(word) - 1)
    words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
    return " ".join(words)


def generate_notes(
    claims: pd.DataFrame,
    claimants: pd.DataFrame,
    checkpoints: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """All notes for all claims, in writing style, numbered in the order they were written."""
    first = generate_first_notes(claims, claimants, rng)
    later = generate_later_notes(checkpoints, claims, rng)
    notes = apply_writing_style(pd.concat([first, later], ignore_index=True), rng)

    notes = notes.sort_values(["note_date", "claim_id"], kind="stable", ignore_index=True)
    notes.insert(0, "note_id", [f"NTE-{i:07d}" for i in range(1, len(notes) + 1)])
    return notes


def snapshot_notes(notes: pd.DataFrame, gen: DataGeneration) -> pd.DataFrame:
    """Keep only the notes already written on the snapshot date (end_date)."""
    return notes[notes["note_date"] <= pd.Timestamp(gen.end_date)].reset_index(drop=True)
