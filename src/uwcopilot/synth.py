"""Synthetic broker submission generator.

Produces messy, realistic broker emails paired with the gold JSON the
extractor should output. Everything is fictional and seeded, so the dataset
is reproducible and contains no client data.

Output (mlx-lm chat format):
    data/processed/train.jsonl   {"messages": [system, user, assistant]}
    data/processed/valid.jsonl
    data/processed/test.jsonl
    data/processed/test_gold.jsonl  email + gold submission + gold decision
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .prompts import EXTRACTION_SYSTEM, extraction_user
from .schema import RISK_FACTORS, Submission

SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}
CCY_WORD = {"GBP": "pounds", "USD": "dollars", "EUR": "euros"}

NAME_A = [
    "Harbourline", "Northgate", "Bluewater", "Kestrel", "Ashford", "Meridian", "Granite",
    "Silverbirch", "Oakridge", "Halcyon", "Redwood", "Portman", "Cobalt", "Fenwick",
    "Larkspur", "Thamesview", "Brightmoor", "Corrigan", "Westfield", "Saltmarsh",
]
NAME_B = {
    "cyber": ["Digital", "Payments", "Health Tech", "Data Services", "Software", "Retail Online"],
    "property": ["Estates", "Warehousing", "Manufacturing", "Hotels", "Retail Parks", "Cold Storage"],
    "marine_cargo": ["Logistics", "Freight", "Trading", "Imports", "Shipping", "Distribution"],
    "professional_indemnity": ["Engineers", "Architects", "Consulting", "Surveyors", "Advisory", "Legal"],
}
SUFFIX = ["Ltd", "Limited", "plc", "LLP", "Group Ltd", "BV", "GmbH", "Inc"]
BROKERS = [
    "Aldgate Specialty Partners", "Fenchurch Risk Brokers", "Leadenhall Placement Co",
    "Minories Wholesale", "Eastcheap Insurance Brokers", "Cornhill Specialty",
    "Bishopsgate Risk Solutions", "Monument Broking",
]
BROKER_PEOPLE = ["Sarah", "Tom", "Priyanka", "James", "Olu", "Marta", "Kenji", "Aisha", "Liam", "Chloe"]
TERRITORIES = [
    "United Kingdom", "Ireland", "Netherlands", "Germany", "France", "United States",
    "Canada", "Singapore", "United Arab Emirates", "Australia",
]
LOB_WORDS = {
    "cyber": ["cyber", "cyber liability", "cyber / data breach cover", "Cyber"],
    "property": ["commercial property", "property damage & BI", "property", "PD/BI"],
    "marine_cargo": ["marine cargo", "cargo / stock throughput", "cargo", "marine cargo open cover"],
    "professional_indemnity": ["PI", "professional indemnity", "E&O", "professional indemnity (PI)"],
}
LIMIT_RANGE = {
    "cyber": (1_000_000, 20_000_000),
    "property": (2_000_000, 40_000_000),
    "marine_cargo": (1_000_000, 25_000_000),
    "professional_indemnity": (1_000_000, 15_000_000),
}
FACTOR_PHRASES = {
    "no_mfa": [
        "MFA is not yet in place for remote access",
        "they have no multi-factor authentication on VPN or email",
        "MFA rollout hasn't started",
    ],
    "prior_ransomware": [
        "they suffered a ransomware attack last year",
        "there was a ransomware incident in 2025, fully remediated",
        "note: previous ransomware event (encrypted file servers)",
    ],
    "unpatched_systems": [
        "some legacy servers are out of vendor support and unpatched",
        "patching is behind on a number of on-prem systems",
        "they still run end-of-life Windows Server boxes",
    ],
    "large_pii_volume": [
        "they hold personal data on roughly 3 million customers",
        "large volume of PII (c. 2m records)",
        "the client stores customer PII at scale",
    ],
    "flood_zone": [
        "the main site sits in a designated flood zone",
        "the warehouse is in an EA flood risk area",
        "location is flood-exposed (river adjacent)",
    ],
    "vacant_premises": [
        "one of the buildings is currently vacant",
        "the second unit has been unoccupied since spring",
        "part of the portfolio is vacant pending re-let",
    ],
    "unsprinklered": [
        "the buildings are not sprinklered",
        "no sprinkler protection on site",
        "sprinklers: none",
    ],
    "timber_frame": [
        "construction is timber frame",
        "the hotel is timber-framed",
        "mainly timber construction",
    ],
    "red_sea_transit": [
        "shipments routinely transit the Red Sea",
        "routing goes via Suez and the Gulf of Aden",
        "some voyages pass through the Red Sea",
    ],
    "sanctioned_destination": [
        "a small share of cargo is bound for a sanctioned destination",
        "some consignments go to a sanctioned country",
        "client has asked about cover for shipments to a sanctioned jurisdiction",
    ],
    "high_value_electronics": [
        "cargo is mainly high value electronics (laptops, phones)",
        "they ship consumer electronics of high value",
        "goods: high-value electronic components",
    ],
    "temperature_sensitive": [
        "goods are temperature sensitive (pharma, reefer containers)",
        "they move chilled and frozen food",
        "cargo requires temperature control",
    ],
    "us_exposure": [
        "they have clients in the US",
        "around 20% of fees come from US projects",
        "some work is performed for US based clients",
    ],
    "prior_regulatory_action": [
        "the firm had a regulatory investigation two years ago",
        "there was a past regulator fine",
        "note a previous regulatory action against the firm",
    ],
    "no_quality_management": [
        "they have no formal quality management system",
        "contract review procedures are informal",
        "no ISO 9001 or equivalent QMS",
    ],
}
# Reassuring statements that should NOT produce a risk factor (hard negatives).
POSITIVE_PHRASES = {
    "cyber": ["MFA is enforced across all accounts", "patching is within 14 days", "offline backups tested quarterly"],
    "property": ["fully sprinklered", "site is outside any flood zone", "all units are occupied"],
    "marine_cargo": ["no Red Sea routing this year", "cargo is general merchandise", "packing surveyed and approved"],
    "professional_indemnity": ["UK clients only", "ISO 9001 certified", "no regulatory issues"],
}
NUM_WORDS = ["no", "one", "two", "three", "four", "five", "six"]


def _round(v: int, step: int) -> int:
    return max(step, int(round(v / step)) * step)


def fmt_amount(v: int, ccy: str, rng: random.Random) -> str:
    sym = SYMBOL[ccy]
    if v >= 1_000_000 and v % 10_000 == 0:
        m = v / 1_000_000
        ms = f"{m:g}"
        styles = [f"{ccy} {v:,}", f"{sym}{ms}m", f"{ms}m {ccy}", f"{sym}{ms}M", f"{ccy}{ms}m",
                  f"{ms} million {CCY_WORD[ccy]}", f"{sym}{v:,}"]
    elif v >= 1_000 and v % 1_000 == 0:
        k = v // 1_000
        styles = [f"{ccy} {v:,}", f"{sym}{k}k", f"{k}k {ccy}", f"{sym}{v:,}", f"{ccy}{k}k"]
    else:
        styles = [f"{ccy} {v:,}", f"{sym}{v:,}"]
    return rng.choice(styles)


def fmt_date(d: date, rng: random.Random) -> str:
    day = d.day
    suf = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return rng.choice([
        d.isoformat(),
        d.strftime("%d/%m/%Y"),
        f"{day}{suf} {d.strftime('%B %Y')}",
        f"{d.strftime('%B')} {day}, {d.year}",
        f"{day} {d.strftime('%b')} {d.year}",
    ])


def random_submission(rng: random.Random) -> Submission:
    lob = rng.choice(list(RISK_FACTORS))
    ccy = rng.choices(["GBP", "USD", "EUR"], weights=[5, 3, 2])[0]
    lo, hi = LIMIT_RANGE[lob]
    limit = _round(rng.randint(lo, hi), 250_000)
    n_claims = rng.choices([0, 1, 2, 3, 4], weights=[45, 25, 15, 10, 5])[0]
    claims_amt = 0 if n_claims == 0 else _round(sum(rng.randint(20_000, 600_000) for _ in range(n_claims)), 5_000)
    factors = [f for f in RISK_FACTORS[lob] if rng.random() < 0.22]
    name = f"{rng.choice(NAME_A)} {rng.choice(NAME_B[lob])} {rng.choice(SUFFIX)}"
    return Submission(
        insured_name=name,
        broker=rng.choice(BROKERS),
        line_of_business=lob,
        territory=rng.choice(TERRITORIES),
        currency=ccy,
        limit_requested=limit,
        deductible=_round(rng.randint(10_000, 250_000), 5_000),
        annual_revenue=_round(rng.randint(5_000_000, 400_000_000), 1_000_000),
        inception_date=date(2027, 1, 1) + timedelta(days=rng.randint(0, 364)),
        claims_last_5y=n_claims,
        claims_amount_last_5y=claims_amt,
        risk_factors=factors,
    )


def render_email(s: Submission, rng: random.Random) -> str:
    ccy = s.currency
    amt = lambda v: fmt_amount(v, ccy, rng)  # noqa: E731
    lobw = rng.choice(LOB_WORDS[s.line_of_business])
    person = rng.choice(BROKER_PEOPLE)
    limit_word = "sum insured" if s.line_of_business == "property" else "limit"
    rev_word = "fee income" if s.line_of_business == "professional_indemnity" else rng.choice(["turnover", "annual revenue", "revenue"])

    if s.claims_last_5y == 0:
        claims = rng.choice(["Clean loss record for the past five years.", "No claims in last 5 yrs.", "Loss history: nil (5 years)."])
    else:
        n = s.claims_last_5y
        claims = rng.choice([
            f"{n} claim{'s' if n > 1 else ''} in the last five years totalling {amt(s.claims_amount_last_5y)}.",
            f"5yr losses: {n} claim{'s' if n > 1 else ''}, {amt(s.claims_amount_last_5y)} paid.",
            f"They've had {NUM_WORDS[n]} loss{'es' if n > 1 else ''} over the past five years ({amt(s.claims_amount_last_5y)} in total).",
        ])

    facts = [
        rng.choice([f"{limit_word.capitalize()} required: {amt(s.limit_requested)}", f"Looking for a {amt(s.limit_requested)} {limit_word}", f"{limit_word} of {amt(s.limit_requested)}"]),
        rng.choice([f"deductible {amt(s.deductible)}", f"{amt(s.deductible)} each and every loss deductible", f"excess of {amt(s.deductible)}"]),
        rng.choice([f"{rev_word} approx {amt(s.annual_revenue)}", f"{rev_word}: {amt(s.annual_revenue)}"]),
        rng.choice([f"inception {fmt_date(s.inception_date, rng)}", f"incepting {fmt_date(s.inception_date, rng)}", f"start date {fmt_date(s.inception_date, rng)}"]),
        rng.choice([f"based in {s.territory}", f"territory: {s.territory}", f"domiciled in {s.territory}"]),
    ]
    risk_bits = [rng.choice(FACTOR_PHRASES[f]) for f in s.risk_factors]
    risk_bits += rng.sample(
        [p for p in POSITIVE_PHRASES[s.line_of_business]],
        k=rng.randint(0, 1),
    )
    # A positive phrase must never contradict a stated factor.
    contradictions = {
        "no_mfa": "MFA is enforced", "unpatched_systems": "patching is within", "flood_zone": "outside any flood",
        "vacant_premises": "all units are occupied", "unsprinklered": "fully sprinklered", "red_sea_transit": "no Red Sea",
        "us_exposure": "UK clients only", "prior_regulatory_action": "no regulatory", "no_quality_management": "ISO 9001 certified",
        "high_value_electronics": "general merchandise",
    }
    risk_bits = [b for b in risk_bits if not any(f in s.risk_factors and c in b for f, c in contradictions.items())]
    rng.shuffle(facts)
    rng.shuffle(risk_bits)

    greeting = rng.choice(["Hi team,", "Morning all,", "Dear Underwriter,", "Hi,", "Hello"])
    intro = rng.choice([
        f"Please find below a new {lobw} submission for {s.insured_name}.",
        f"We'd like to present {s.insured_name} for {lobw}.",
        f"New business: {s.insured_name}, {lobw}.",
        f"Could you take a look at {s.insured_name}? They need {lobw} cover.",
    ])
    sign = rng.choice([f"Thanks,\n{person}\n{s.broker}", f"Kind regards\n{person} | {s.broker}", f"Best,\n{person}\n{s.broker}\nSent from my iPhone"])
    noise = rng.choice(["", "Apologies for the late submission.", "Quote needed by Friday please.", "Happy to jump on a call.", "Incumbent is not renewing."])

    style = rng.randint(0, 2)
    if style == 0:  # narrative
        body = intro + " " + ", ".join(facts) + ". " + claims
        if risk_bits:
            body += " Also worth noting " + "; ".join(risk_bits) + "."
    elif style == 1:  # bullets
        body = intro + "\n\nKey details:\n" + "\n".join(f"- {f}" for f in facts) + f"\n- {claims}"
        if risk_bits:
            body += "\n\nRisk notes:\n" + "\n".join(f"* {b}" for b in risk_bits)
    else:  # terse forwarded note
        body = f"FW: {s.insured_name} / {lobw}\n\n" + intro + " " + " | ".join(facts) + " | " + claims
        if risk_bits:
            body += " | " + " | ".join(risk_bits)
    parts = [greeting, "", body]
    if noise:
        parts += ["", noise]
    parts += ["", sign]
    return "\n".join(parts)


@dataclass
class Example:
    email: str
    submission: Submission

    def chat(self) -> dict:
        target = json.dumps(self.submission.to_target_dict(), separators=(", ", ": "))
        return {"messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": extraction_user(self.email)},
            {"role": "assistant", "content": target},
        ]}


def generate(n: int, seed: int = 7) -> list[Example]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = random_submission(rng)
        out.append(Example(render_email(s, rng), s))
    return out


def write_dataset(out_dir: Path, n_train: int = 800, n_valid: int = 100, n_test: int = 100, seed: int = 7) -> dict:
    from .rules import evaluate  # local import avoids a cycle

    out_dir.mkdir(parents=True, exist_ok=True)
    examples = generate(n_train + n_valid + n_test, seed)
    splits = {
        "train": examples[:n_train],
        "valid": examples[n_train:n_train + n_valid],
        "test": examples[n_train + n_valid:],
    }
    for name, exs in splits.items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for e in exs:
                f.write(json.dumps(e.chat()) + "\n")
    with open(out_dir / "test_gold.jsonl", "w") as f:
        for e in splits["test"]:
            outcome = evaluate(e.submission)
            f.write(json.dumps({
                "email": e.email,
                "gold": e.submission.to_target_dict(),
                "decision": outcome.decision.value,
                "triggered": [t.clause_id for t in outcome.triggered],
            }) + "\n")
    return {k: len(v) for k, v in splits.items()}
