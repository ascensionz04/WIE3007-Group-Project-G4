"""Generate a reproducible, entirely synthetic Malaysian SME loan dataset.

Design and language templates were co-developed with GenAI; individual rows
are procedurally sampled. No real borrower data or external API is used.

To reproduce the final dataset, run both scripts in order from the
repository root:

    python scripts/generate_sme_dataset.py
    python scripts/revise_member2_dataset.py

The first script generates the original dataset using seed 20261119.
The second script updates the text fields and renames 'debt_service_ratio'
to 'debt_to_revenue_ratio' without changing financial values or labels.
"""


from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20261119
N_RECORDS = 1500
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "sme_loan_applications_synthetic.csv"

FIELDS = [
    "application_id", "application_date", "industry", "state",
    "years_in_business", "employee_count", "annual_revenue_myr",
    "profit_margin_pct", "monthly_net_cash_flow_myr",
    "existing_monthly_debt_payment_myr", "debt_service_ratio",
    "credit_score", "late_payments_12m", "requested_loan_myr",
    "loan_term_months", "collateral_available", "loan_purpose",
    "owner_statement", "customer_feedback", "default_within_12m",
]

INDUSTRIES = {
    "Retail": {"weight": 19, "margin": -1.5, "risk": 0.10},
    "Food and Beverage": {"weight": 16, "margin": -1.0, "risk": 0.18},
    "Manufacturing": {"weight": 13, "margin": 2.0, "risk": 0.02},
    "Professional Services": {"weight": 13, "margin": 5.0, "risk": -0.15},
    "Logistics": {"weight": 10, "margin": 0.0, "risk": 0.11},
    "E-commerce": {"weight": 12, "margin": 0.0, "risk": 0.07},
    "Construction": {"weight": 9, "margin": -0.5, "risk": 0.17},
    "Agriculture": {"weight": 5, "margin": -1.0, "risk": 0.16},
    "Healthcare Services": {"weight": 3, "margin": 3.5, "risk": -0.06},
}

STATES = [
    "Johor", "Selangor", "Kuala Lumpur", "Penang", "Perak",
    "Negeri Sembilan", "Melaka", "Kedah", "Pahang", "Kelantan",
    "Terengganu", "Sabah", "Sarawak",
]
STATE_WEIGHTS = [15, 22, 13, 11, 8, 5, 4, 5, 4, 3, 2, 4, 4]
PURPOSES = [
    "Working Capital", "Business Expansion", "Equipment Purchase",
    "Inventory Purchase", "Digital Transformation", "Marketing", "Debt Refinancing",
]
PURPOSE_WEIGHTS = [30, 21, 17, 14, 9, 5, 4]

INDUSTRY_CONTEXT = {
    "Retail": ("shop footfall", "in-store stock replenishment"),
    "Food and Beverage": ("weekend dining demand", "ingredient purchasing"),
    "Manufacturing": ("factory orders", "raw material procurement"),
    "Professional Services": ("client contracts", "project staffing"),
    "Logistics": ("delivery contracts", "vehicle maintenance"),
    "E-commerce": ("online order volume", "fulfilment capacity"),
    "Construction": ("project milestones", "subcontractor payments"),
    "Agriculture": ("seasonal harvest orders", "farm equipment"),
    "Healthcare Services": ("patient appointments", "clinical equipment"),
}

GOOD_FINANCIAL = [
    "Cash collections have been consistent and supplier bills are generally settled on schedule.",
    "The business has kept a cash buffer while maintaining regular repayments.",
    "Revenue from repeat clients has been steady over recent months.",
    "Management reports stable margins and predictable operating costs.",
    "Monthly cash inflows have supported payroll and routine debt commitments.",
]
MIXED_FINANCIAL = [
    "Cash receipts vary by month, although core customers continue to place orders.",
    "Operating expenses increased recently and the team is adjusting its purchasing schedule.",
    "The company has some seasonal fluctuations in receipts and inventory needs.",
    "A few invoices have required reminders, but trading activity remains active.",
    "Cash is managed carefully when customer payments arrive later than expected.",
]
STRESSED_FINANCIAL = [
    "Several receivables are overdue and working capital is tight this quarter.",
    "Repayment commitments have become harder to manage during slower trading weeks.",
    "Supplier payment terms are stretched and management is reviewing expenses.",
    "Unpredictable customer collections have put pressure on monthly cash reserves.",
    "Recent cost increases have reduced the cash available for regular obligations.",
]
PURPOSE_EXPLANATIONS = {
    "Working Capital": "The requested financing would cover short-term operating expenses.",
    "Business Expansion": "The owner plans to expand capacity in an existing market.",
    "Equipment Purchase": "The financing would support the replacement or purchase of equipment.",
    "Inventory Purchase": "The business plans to build stock ahead of expected orders.",
    "Digital Transformation": "The owner intends to upgrade operational software and online processes.",
    "Marketing": "The requested funds would be used for a customer acquisition campaign.",
    "Debt Refinancing": "The owner intends to consolidate eligible existing business obligations.",
}

GOOD_CUSTOMER = [
    "Customers praise the team's responsiveness and reliable service.",
    "Recent feedback highlights good product quality and helpful staff.",
    "Repeat buyers say the service is convenient and consistent.",
    "Customer comments are generally positive about value and turnaround time.",
    "Reviews often mention clear communication and dependable delivery.",
]
MIXED_CUSTOMER = [
    "Buyers appreciate the products, though some report occasional delays.",
    "Reviews are mixed: service is friendly but peak-hour response can be slow.",
    "Customers like the pricing but have asked for more consistent availability.",
    "Feedback mentions good quality with intermittent scheduling problems.",
    "Several clients are satisfied, while others ask for faster follow-up.",
]
BAD_CUSTOMER = [
    "Recent reviews complain about long waiting times and slow responses.",
    "Some customers report missed delivery estimates and unresolved requests.",
    "Feedback has included concerns over product availability and inconsistent service.",
    "Multiple buyers describe delays and difficulty reaching support.",
    "Customer comments point to recurring fulfilment and communication problems.",
]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def generate_rows(seed: int = SEED, n: int = N_RECORDS) -> list[dict]:
    rng = random.Random(seed)
    industry_names = list(INDUSTRIES)
    industry_weights = [INDUSTRIES[name]["weight"] for name in industry_names]
    start = date(2024, 7, 1)
    end = date(2025, 7, 31)
    days = (end - start).days
    rows = []

    for index in range(1, n + 1):
        industry = rng.choices(industry_names, weights=industry_weights, k=1)[0]
        state = rng.choices(STATES, weights=STATE_WEIGHTS, k=1)[0]
        application_date = start + timedelta(days=rng.randint(0, days))
        years = int(clamp(round(rng.gammavariate(2.2, 3.5)), 1, 30))
        health = rng.gauss(0, 1)
        revenue = round(clamp(rng.lognormvariate(math.log(1_000_000), 0.85), 120_000, 10_000_000), 2)
        monthly_revenue = revenue / 12
        employee_count = int(clamp(round((revenue / 115_000) * rng.uniform(0.6, 1.8)), 2, 180))
        sector = INDUSTRIES[industry]

        margin = round(clamp(12.0 + sector["margin"] + 6.3 * health + rng.gauss(0, 5.1), -22, 38), 2)
        # Debt-service ratio uses MONTHLY REVENUE as denominator (documented in dictionary).
        dsr = round(clamp(0.165 - 0.048 * health + rng.gauss(0, 0.073), 0.015, 0.58), 3)
        monthly_debt = round(monthly_revenue * dsr, 2)
        cash_flow = round(monthly_revenue * (margin / 100) * rng.uniform(0.70, 1.25)
                          - rng.gauss(0, monthly_revenue * 0.025), 2)

        late_lambda = clamp(1.15 - 0.48 * health + sector["risk"] * 0.65, 0.08, 4.4)
        # Simple count-valued overdispersed approximation (nonnegative).
        late_payments = int(clamp(round(rng.expovariate(1 / late_lambda) + rng.uniform(-0.5, 0.5)), 0, 9))
        score = int(clamp(round(685 + 52 * health - 11 * late_payments
                                + rng.gauss(0, 39)), 360, 850))
        collateral = rng.random() < sigmoid(-0.15 + 0.22 * (years / 5) + 0.25 * health)
        purpose = rng.choices(PURPOSES, weights=PURPOSE_WEIGHTS, k=1)[0]
        amount = round(clamp(revenue * rng.uniform(0.05, 0.27) + rng.gauss(0, 8500),
                             10_000, 1_300_000), 2)
        term = rng.choices([12, 24, 36, 48, 60], weights=[12, 19, 34, 22, 13], k=1)[0]

        # Pre-outcome business signal drives language; target is NOT used to write notes.
        stress = (0.032 * (640 - score) + 0.43 * late_payments
                  + 5.4 * (dsr - 0.18) - 0.045 * (margin - 12)
                  + rng.gauss(0, 0.5))
        if stress < -0.35:
            finance_pool, customer_pool = GOOD_FINANCIAL, GOOD_CUSTOMER
        elif stress < 1.30:
            finance_pool, customer_pool = MIXED_FINANCIAL, MIXED_CUSTOMER
        else:
            finance_pool, customer_pool = STRESSED_FINANCIAL, BAD_CUSTOMER
        operational_factor, expense_factor = INDUSTRY_CONTEXT[industry]
        owner_statement = (f"The business monitors {operational_factor} and budgets for "
                           f"{expense_factor}. {rng.choice(finance_pool)} "
                           f"{PURPOSE_EXPLANATIONS[purpose]}")
        customer_feedback = rng.choice(customer_pool)
        if rng.random() < 0.28:
            customer_feedback += " " + rng.choice([
                "A number of clients have requested more flexible payment options.",
                "Several regular customers say they would recommend the business.",
                "Online feedback volume has increased during the latest quarter.",
                "The company is collecting suggestions to improve the customer experience.",
            ])

        # A probabilistic SYNTHETIC 12-month default label. No real outcomes or observed rates.
        log_odds = (-1.72 + 0.010 * (670 - score) + 0.33 * late_payments
                    + 3.3 * (dsr - 0.18) - 0.052 * (margin - 12)
                    + 0.31 * (cash_flow < 0) + sector["risk"]
                    + (0.13 if purpose == "Debt Refinancing" else 0)
                    - (0.18 if collateral else 0) + rng.gauss(0, 0.38))
        default_probability = sigmoid(log_odds)
        default = int(rng.random() < default_probability)
        rows.append({
            "application_id": f"SME{index:06d}",
            "application_date": application_date.isoformat(),
            "industry": industry,
            "state": state,
            "years_in_business": years,
            "employee_count": employee_count,
            "annual_revenue_myr": revenue,
            "profit_margin_pct": margin,
            "monthly_net_cash_flow_myr": cash_flow,
            "existing_monthly_debt_payment_myr": monthly_debt,
            "debt_service_ratio": dsr,
            "credit_score": score,
            "late_payments_12m": late_payments,
            "requested_loan_myr": amount,
            "loan_term_months": term,
            "collateral_available": "Yes" if collateral else "No",
            "loan_purpose": purpose,
            "owner_statement": owner_statement,
            "customer_feedback": customer_feedback,
            "default_within_12m": default,
        })
    return rows


def save_rows(rows: list[dict], output: Path = OUTPUT) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def verify_rows(rows: list[dict]) -> None:
    assert len(rows) >= 1000
    assert all(list(row) == FIELDS for row in rows)
    assert len({r["application_id"] for r in rows}) == len(rows)
    assert all(r["owner_statement"] and r["customer_feedback"] for r in rows)
    assert {r["default_within_12m"] for r in rows} == {0, 1}
    assert all(360 <= r["credit_score"] <= 850 for r in rows)
    assert all(abs(r["existing_monthly_debt_payment_myr"] / (r["annual_revenue_myr"] / 12)
                   - r["debt_service_ratio"]) < 0.000001 for r in rows)
    assert all(r["application_date"] <= "2025-07-31" for r in rows)


if __name__ == "__main__":
    records = generate_rows()
    verify_rows(records)
    save_rows(records)
    defaults = sum(record["default_within_12m"] for record in records)
    print(f"Created {len(records):,} synthetic SME applications at {OUTPUT}")
    print(f"Columns: {len(FIELDS)} | target defaults: {defaults} ({defaults / len(records):.1%})")
