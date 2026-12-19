"""A harder, held-out test set.

The standard test set comes from the same generator, templates and phrase pools
as the training set, so a fine-tuned model can score well by learning the
templates rather than the task. This set is built to catch that:

* unseen wording for every risk factor and line of business
* unseen names, brokers and countries
* unseen amount and date formats ("2.5mn", "13.01.2027", "the 13th of January 2027")
* unseen layouts: reply chains, key/value tables, lower case text messages
* distractors: an expiring limit or a sent date that must NOT be extracted
* reassuring statements that must NOT become risk factors

Every example carries `tags` naming the difficulties it contains, so the
evaluation can report accuracy per difficulty. Nothing here is used for training.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

from .rules import evaluate
from .schema import RISK_FACTORS, Submission

SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}
CCY_LONG = {"GBP": "sterling", "USD": "US dollars", "EUR": "euro"}

NAME_A = ["Juniper", "Alder", "Tidewater", "Falconbridge", "Morrow", "Quayside", "Pennant",
          "Elmstead", "Hollis", "Wexford", "Calder", "Stanmore", "Rookwood", "Ingram"]
NAME_B = {
    "cyber": ["Cloud Systems", "Fintech", "Analytics", "Telehealth", "E-commerce"],
    "property": ["Developments", "Logistics Parks", "Mills", "Student Housing", "Foods Processing"],
    "marine_cargo": ["Commodities", "Forwarding", "Agri Exports", "Wholesale", "Supply Chain"],
    "professional_indemnity": ["Quantity Surveyors", "Planning Consultants", "Actuaries", "Design Partners", "IT Consultancy"],
}
SUFFIX = ["Ltd", "SA", "AG", "Pty Ltd", "SAS", "AB"]
BROKERS = ["Lime Street Placements", "Gracechurch Partners", "Old Broad Street Risk", "Mincing Lane Brokers",
           "Fenchurch Avenue Wholesale"]
PEOPLE = ["Dev", "Ines", "Hamza", "Freya", "Tobias", "Grace", "Ravi"]
TERRITORIES = ["Belgium", "Spain", "Norway", "Japan", "South Africa", "Denmark", "Poland", "Switzerland"]

LOB_WORDS = {
    "cyber": ["network security & privacy", "cyber insurance", "data breach and cyber extortion cover"],
    "property": ["material damage and business interruption", "buildings and contents", "MD/BI"],
    "marine_cargo": ["goods in transit (marine)", "cargo open policy", "transit cover for their cargo"],
    "professional_indemnity": ["errors and omissions", "professional negligence cover", "professional liability"],
}

# Unseen paraphrases: none of these strings appear in synth.FACTOR_PHRASES.
FACTOR_PHRASES = {
    "no_mfa": ["remote staff log in with a password only, no second factor",
               "2FA isn't switched on for their email or remote desktop"],
    "prior_ransomware": ["files were encrypted by a criminal gang 18 months ago and they paid nothing",
                         "they had a LockBit style extortion event in 2025"],
    "unpatched_systems": ["several servers no longer receive security updates",
                          "their ERP sits on an operating system Microsoft stopped supporting"],
    "large_pii_volume": ["their database holds about four million customer profiles",
                         "they process personal data for millions of consumers"],
    "flood_zone": ["the site flooded in 2020 and is in a high flood risk postcode",
                   "the depot is on a flood plain next to the river"],
    "vacant_premises": ["the third floor has been empty since the tenant left",
                        "one unit is unoccupied and awaiting a new tenant"],
    "unsprinklered": ["there is no automatic fire suppression system",
                      "the warehouse lacks a sprinkler installation"],
    "timber_frame": ["the student blocks are built with a wooden frame",
                     "structure: cross laminated timber"],
    "red_sea_transit": ["containers move from Jeddah through Bab el Mandeb",
                        "the Asia to Europe route goes via the Suez Canal and the Red Sea"],
    "sanctioned_destination": ["one buyer is located in a country under UK and EU sanctions",
                               "a few shipments are destined for an embargoed country"],
    "high_value_electronics": ["they ship graphics cards and smartphones",
                               "cargo is mostly premium laptops and tablets"],
    "temperature_sensitive": ["they export frozen seafood in reefers",
                              "goods are vaccines that must stay between 2 and 8 degrees"],
    "us_exposure": ["a third of their projects are in Texas and New York",
                    "they advise American clients as well"],
    "prior_regulatory_action": ["their regulator censured them in 2024",
                                "they paid a penalty after a professional body inquiry"],
    "no_quality_management": ["there is no documented peer review process",
                              "they don't operate any QA framework"],
}
# Reassuring statements that mention a risk topic but must NOT produce a factor.
HARD_NEGATIVES = {
    "cyber": ["two factor authentication is enforced everywhere", "they have never had a ransomware incident",
              "all servers are on supported, patched versions"],
    "property": ["the site is well outside any flood zone", "every unit is fully let and occupied",
                 "the building is fully sprinklered to LPC rules"],
    "marine_cargo": ["they avoid the Red Sea and route via the Cape", "no shipments go to sanctioned countries",
                     "cargo is ambient, no temperature control needed"],
    "professional_indemnity": ["they have no US clients or projects", "never subject to regulatory action",
                               "ISO 9001 accredited with documented peer review"],
}
NEGATION_FOR = {  # which factor each hard negative rules out
    "two factor authentication is enforced everywhere": "no_mfa",
    "they have never had a ransomware incident": "prior_ransomware",
    "all servers are on supported, patched versions": "unpatched_systems",
    "the site is well outside any flood zone": "flood_zone",
    "every unit is fully let and occupied": "vacant_premises",
    "the building is fully sprinklered to LPC rules": "unsprinklered",
    "they avoid the Red Sea and route via the Cape": "red_sea_transit",
    "no shipments go to sanctioned countries": "sanctioned_destination",
    "cargo is ambient, no temperature control needed": "temperature_sensitive",
    "they have no US clients or projects": "us_exposure",
    "never subject to regulatory action": "prior_regulatory_action",
    "ISO 9001 accredited with documented peer review": "no_quality_management",
}
LIMIT_RANGE = {"cyber": (1_000_000, 20_000_000), "property": (2_000_000, 40_000_000),
               "marine_cargo": (1_000_000, 25_000_000), "professional_indemnity": (1_000_000, 15_000_000)}
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 21: "21st", 22: "22nd", 23: "23rd", 31: "31st"}


def _round(v: int, step: int) -> int:
    return max(step, int(round(v / step)) * step)


def amount(v: int, ccy: str, rng: random.Random) -> str:
    """Amount formats the training set never uses."""
    sym = SYMBOL[ccy]
    if v >= 1_000_000 and v % 100_000 == 0:
        m = f"{v / 1_000_000:g}"
        return rng.choice([f"{ccy} {m}mn", f"{sym}{v // 1000:,}k", f"{m} mio {ccy}", f"{ccy}{m}MM",
                           f"{m} million {CCY_LONG[ccy]}"])
    if v >= 1_000 and v % 1_000 == 0:
        return rng.choice([f"{ccy} {v // 1000}K", f"{v // 1000} thousand {CCY_LONG[ccy]}", f"{sym} {v:,}.00"])
    return f"{ccy} {v:,}.00"


def when(d: date, rng: random.Random) -> str:
    """Date formats the training set never uses (all unambiguous, day first)."""
    o = ORDINAL.get(d.day, f"{d.day}th")
    return rng.choice([d.strftime("%d.%m.%Y"), d.strftime("%d-%b-%y"), f"{d.strftime('%b')} {o} {d.year}",
                       f"the {o} of {d.strftime('%B')} {d.year}", d.strftime("%Y/%m/%d")])


def submission(rng: random.Random) -> Submission:
    lob = rng.choice(list(RISK_FACTORS))
    ccy = rng.choice(["GBP", "USD", "EUR"])
    lo, hi = LIMIT_RANGE[lob]
    n = rng.choices([0, 1, 2, 3, 4, 5], weights=[35, 25, 15, 12, 8, 5])[0]
    return Submission(
        insured_name=f"{rng.choice(NAME_A)} {rng.choice(NAME_B[lob])} {rng.choice(SUFFIX)}",
        broker=rng.choice(BROKERS), line_of_business=lob, territory=rng.choice(TERRITORIES), currency=ccy,
        limit_requested=_round(rng.randint(lo, hi), 500_000),
        deductible=_round(rng.randint(10_000, 250_000), 5_000),
        annual_revenue=_round(rng.randint(5_000_000, 400_000_000), 1_000_000),
        inception_date=date(2027, 1, 1) + timedelta(days=rng.randint(0, 364)),
        claims_last_5y=n,
        claims_amount_last_5y=0 if n == 0 else _round(sum(rng.randint(20_000, 600_000) for _ in range(n)), 5_000),
        risk_factors=[f for f in RISK_FACTORS[lob] if rng.random() < 0.3],
    )


def render(s: Submission, rng: random.Random) -> tuple[str, list[str]]:
    tags: list[str] = ["unseen_wording"]
    a = lambda v: amount(v, s.currency, rng)  # noqa: E731
    lobw = rng.choice(LOB_WORDS[s.line_of_business])
    person = rng.choice(PEOPLE)
    n = s.claims_last_5y
    claims = ("no losses reported in five years" if n == 0 else
              f"{n} loss{'es' if n > 1 else ''} in five years, {a(s.claims_amount_last_5y)} incurred")
    facts = {
        "Insured": s.insured_name, "Cover": lobw, "Country": s.territory,
        "Limit": a(s.limit_requested), "Deductible": a(s.deductible),
        "Turnover": a(s.annual_revenue), "Inception": when(s.inception_date, rng), "Losses": claims,
    }
    risks = [rng.choice(FACTOR_PHRASES[f]) for f in s.risk_factors]
    negs = [n for n in HARD_NEGATIVES[s.line_of_business] if NEGATION_FOR[n] not in s.risk_factors]
    if negs and rng.random() < 0.6:
        risks.append(rng.choice(negs))
        tags.append("hard_negative")
    rng.shuffle(risks)

    layout = rng.choice(["reply_chain", "table", "texting", "narrative"])
    tags.append(layout)
    if layout == "table":
        body = (f"Submission from {s.broker}\n\n" + "\n".join(f"| {k} | {v} |" for k, v in facts.items())
                + ("\n| Notes | " + "; ".join(risks) + " |" if risks else ""))
    elif layout == "texting":
        body = (f"hi, quick one from {person} at {s.broker.lower()}. {s.insured_name.lower()} need {lobw.lower()}, "
                f"{s.territory.lower()}, limit {facts['Limit']}, ded {facts['Deductible']}, turnover {facts['Turnover']}, "
                f"start {facts['Inception']}, {claims}. " + (". ".join(risks).lower() + "." if risks else "") + " thx")
    else:
        body = (f"{s.broker} would like terms on {s.insured_name} for {lobw}. They are based in {s.territory} and want a "
                f"limit of {facts['Limit']} with a {facts['Deductible']} deductible, from {facts['Inception']}. Turnover is "
                f"{facts['Turnover']}, with {claims}. " + (" ".join(r[0].upper() + r[1:] + "." for r in risks)))

    if layout == "reply_chain" or rng.random() < 0.3:  # distractors: a different limit and a different date
        expiring = _round(int(s.limit_requested * rng.choice([0.5, 0.6, 0.75])), 500_000)
        sent = date(2026, 12, rng.randint(1, 18))
        body += (f"\n\n> On {sent.strftime('%d %B %Y')} {person} wrote:\n> Expiring programme was {a(expiring)} "
                 f"with the incumbent, renewal date to be confirmed.")
        tags.append("distractor")
    sign = f"\n\nRegards,\n{person}\n{s.broker}" if layout != "texting" else ""
    return body + sign, tags


def write_hard_set(out_dir: Path, n: int = 300, seed: int = 2027) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _ in range(n):
        s = submission(rng)
        email, tags = render(s, rng)
        o = evaluate(s)
        rows.append({"email": email, "gold": s.to_target_dict(), "decision": o.decision.value,
                     "triggered": [t.clause_id for t in o.triggered], "tags": tags})
    path = out_dir / "test_hard_gold.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts: dict[str, int] = {}
    for r in rows:
        for t in r["tags"]:
            counts[t] = counts.get(t, 0) + 1
    return {"n": n, "path": str(path), "tags": counts}
