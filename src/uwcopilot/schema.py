"""Data contracts for the underwriting copilot.

The extraction model must produce JSON that validates against `Submission`.
Keeping the schema strict (closed vocabularies, integers, ISO dates) is what
makes the fine-tune measurable: every field can be scored exactly.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator

LINES_OF_BUSINESS = ["cyber", "property", "marine_cargo", "professional_indemnity"]
CURRENCIES = ["GBP", "USD", "EUR"]

# Closed vocabulary of risk factors, per line of business.
RISK_FACTORS: dict[str, list[str]] = {
    "cyber": ["no_mfa", "prior_ransomware", "unpatched_systems", "large_pii_volume"],
    "property": ["flood_zone", "vacant_premises", "unsprinklered", "timber_frame"],
    "marine_cargo": [
        "red_sea_transit",
        "sanctioned_destination",
        "high_value_electronics",
        "temperature_sensitive",
    ],
    "professional_indemnity": [
        "us_exposure",
        "prior_regulatory_action",
        "no_quality_management",
    ],
}
ALL_RISK_FACTORS = sorted({f for fs in RISK_FACTORS.values() for f in fs})

# Field order used when serialising targets. A stable order helps the model.
FIELD_ORDER = [
    "insured_name",
    "broker",
    "line_of_business",
    "territory",
    "currency",
    "limit_requested",
    "deductible",
    "annual_revenue",
    "inception_date",
    "claims_last_5y",
    "claims_amount_last_5y",
    "risk_factors",
]


class Decision(str, Enum):
    ACCEPT = "ACCEPT"
    REFER = "REFER"
    DECLINE = "DECLINE"


class Submission(BaseModel):
    insured_name: str = Field(min_length=1)
    broker: str = Field(min_length=1)
    line_of_business: str
    territory: str = Field(min_length=1)
    currency: str
    limit_requested: int = Field(gt=0)
    deductible: int = Field(ge=0)
    annual_revenue: int = Field(ge=0)
    inception_date: date
    claims_last_5y: int = Field(ge=0)
    claims_amount_last_5y: int = Field(ge=0)
    risk_factors: list[str] = Field(default_factory=list)

    @field_validator("line_of_business")
    @classmethod
    def _lob(cls, v: str) -> str:
        if v not in LINES_OF_BUSINESS:
            raise ValueError(f"line_of_business must be one of {LINES_OF_BUSINESS}")
        return v

    @field_validator("currency")
    @classmethod
    def _ccy(cls, v: str) -> str:
        if v not in CURRENCIES:
            raise ValueError(f"currency must be one of {CURRENCIES}")
        return v

    @field_validator("risk_factors")
    @classmethod
    def _factors(cls, v: list[str]) -> list[str]:
        bad = [f for f in v if f not in ALL_RISK_FACTORS]
        if bad:
            raise ValueError(f"unknown risk factors {bad}; allowed: {ALL_RISK_FACTORS}")
        return sorted(set(v))

    def to_target_dict(self) -> dict:
        d = self.model_dump(mode="json")
        return {k: d[k] for k in FIELD_ORDER}


class TriggeredRule(BaseModel):
    clause_id: str
    effect: Decision
    message: str


class RuleOutcome(BaseModel):
    decision: Decision
    triggered: list[TriggeredRule]
    limit_gbp: int
