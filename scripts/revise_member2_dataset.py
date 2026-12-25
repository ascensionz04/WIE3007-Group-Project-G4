"""Revise Member 2's synthetic SME dataset text fields and terminology.

Design and language templates were co-developed with GenAI.
Dataset generation and revision are performed deterministically using Python.

This script updates the text fields and renames 'debt_service_ratio'
to 'debt_to_revenue_ratio' without changing financial values or labels.

Run from the repository root:
    python scripts/revise_member2_dataset.py

The transformation is idempotent.
"""



import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20261119
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "sme_loan_applications_synthetic.csv"

SECTOR_CONTEXT = {
    "Retail": [
        "Our neighbourhood shop has been balancing walk-in demand with stock availability.",
        "We manage a retail outlet where replenishment decisions depend on weekly foot traffic.",
        "Our store relies on repeat local shoppers and careful purchasing from wholesalers.",
    ],
    "Food and Beverage": [
        "We operate a food outlet where weekend orders and ingredient costs shift through the month.",
        "Our small catering and dining business plans purchases around advance bookings.",
        "We manage a food-service team and closely monitor daily covers and food waste.",
    ],
    "Manufacturing": [
        "Our workshop schedules production around customer orders and supplier lead times.",
        "We manufacture components for recurring clients and purchase materials in batches.",
        "Our production line needs predictable raw-material arrivals to meet order deadlines.",
    ],
    "Professional Services": [
        "We deliver professional projects and schedule staff around signed client assignments.",
        "Our consultancy manages multiple service contracts with different billing cycles.",
        "We support business clients through project-based engagements and recurring retainers.",
    ],
    "Logistics": [
        "We coordinate local deliveries and maintain vehicles used for contracted routes.",
        "Our logistics operation manages dispatch schedules and fuel-related overhead.",
        "We handle distribution work where route demand and vehicle servicing affect expenses.",
    ],
    "E-commerce": [
        "We fulfil online orders while managing marketplace fees and warehouse stock.",
        "Our digital storefront plans purchasing around promotions and delivery demand.",
        "We sell through online channels and closely track order cancellations and fulfilment costs.",
    ],
    "Construction": [
        "We coordinate site activity, subcontractors and milestone-based client billing.",
        "Our contracting business buys materials ahead of scheduled project stages.",
        "We operate a construction team that must cover wages before some progress claims are paid.",
    ],
    "Agriculture": [
        "We supply agricultural products and plan spending around seasonal harvest cycles.",
        "Our farm-related business manages equipment costs and changing crop demand.",
        "We work with seasonal agricultural orders and monitor input prices carefully.",
    ],
    "Healthcare Services": [
        "We run a healthcare service where appointment volumes guide staffing needs.",
        "Our clinic-related operation budgets for equipment upkeep and regular supplies.",
        "We deliver patient services while maintaining regulated equipment and consumables.",
    ],
}

OWNER_FINANCIAL = {
    "stable": [
        "Collections from established clients have generally arrived on schedule, supporting routine expenses.",
        "The last few months have been manageable, and we have retained some room in the operating budget.",
        "Our recurring customers provide a fairly dependable sales base, even when orders fluctuate.",
        "Supplier accounts are mostly current, which gives us more flexibility when planning purchases.",
        "We have continued meeting regular obligations while keeping a modest reserve for interruptions.",
        "Cash receipts have been reasonably predictable, so we can plan staffing and purchases ahead.",
        "Profitability is holding up, although management still watches cost changes closely.",
        "We have avoided major collection problems and can usually settle recurring bills when due.",
        "Our main clients have kept ordering, allowing the team to plan spending with some confidence.",
        "We are focused on measured growth rather than stretching existing repayment capacity.",
    ],
    "mixed": [
        "Trading remains active, but uneven payment timing creates occasional cash-flow gaps.",
        "A few customers have requested longer payment terms, so working capital needs closer monitoring.",
        "Sales are broadly steady, although input costs have risen faster than anticipated.",
        "Some weeks are stronger than others, and we are adjusting purchases to match actual orders.",
        "Several invoices took longer to settle, making expense timing more important this quarter.",
        "We still have repeat demand but are being cautious about discretionary spending.",
        "Margins vary between contracts, so management is reviewing the mix of products and services.",
        "The team has needed to balance supplier payments against slower customer collections.",
        "Demand has not disappeared, but the timing of receipts has become less predictable.",
        "We are trying to smooth operating cash flow while maintaining ordinary business activity.",
    ],
    "strained": [
        "Delayed customer receipts have tightened our working capital over recent weeks.",
        "Rising operating costs have left less cash available after essential payments.",
        "We have had to prioritise payroll and key suppliers because collections are inconsistent.",
        "The business is trading, but meeting every scheduled payment has become more difficult.",
        "Several outstanding invoices have affected our ability to maintain a comfortable cash buffer.",
        "We are reviewing expenses and negotiating payment schedules to manage short-term pressure.",
        "Recent margin compression has made it harder to absorb unexpected operating costs.",
        "Supplier bills have required closer scheduling while customer payments remain delayed.",
        "Monthly obligations are taking a larger share of available receipts than we would prefer.",
        "We are seeking to stabilise liquidity rather than assume a rapid increase in demand.",
    ],
}

LOAN_PURPOSE = {
    "Working Capital": [
        "The requested funds would help cover payroll, supplier invoices and other operating expenses.",
        "We want a short-term liquidity buffer while customer payments are collected.",
        "The financing would support daily trading expenses without interrupting existing orders.",
    ],
    "Business Expansion": [
        "We plan to expand operating capacity gradually to serve existing demand.",
        "The loan would support an additional service location or production capacity.",
        "We intend to invest in measured business expansion rather than immediate large-scale growth.",
    ],
    "Equipment Purchase": [
        "The financing is intended for equipment replacement and more reliable operations.",
        "We would use the loan to upgrade tools that are becoming costly to maintain.",
        "We plan to purchase equipment needed to meet current service or production requirements.",
    ],
    "Inventory Purchase": [
        "We plan to purchase additional stock for confirmed or reasonably anticipated orders.",
        "The requested loan would improve inventory availability during busy periods.",
        "We want to build a more dependable stock buffer without exhausting cash reserves.",
    ],
    "Digital Transformation": [
        "We plan to modernise software used for operations, billing and customer records.",
        "The loan would fund system improvements and more efficient online workflows.",
        "We want to replace manual processes with better integrated digital tools.",
    ],
    "Marketing": [
        "The funds would support a targeted campaign to attract and retain customers.",
        "We intend to test new marketing channels while tracking acquisition costs.",
        "The requested financing is for promotional activities and customer outreach.",
    ],
    "Debt Refinancing": [
        "We would use the financing to restructure eligible existing business repayments.",
        "The proposal is to consolidate certain obligations into a more manageable schedule.",
        "We hope to simplify repayment timing by refinancing some existing business debt.",
    ],
}

CUSTOMER_FEEDBACK = {
    "positive": [
        "Customers mention that orders are usually handled carefully and questions receive clear replies.",
        "Several regular buyers say product quality has been consistent across repeat purchases.",
        "Feedback highlights helpful staff and reliable updates when deliveries are arranged.",
        "Customers appreciate the practical advice given before they commit to a purchase.",
        "Recent reviewers describe the service as dependable and easy to deal with.",
        "Repeat customers report that agreed delivery or service dates are usually met.",
        "Buyers value transparent pricing and straightforward communication from the team.",
        "Comments frequently praise the staff for resolving small issues promptly.",
        "Clients say the business is responsive when requirements change at short notice.",
        "Reviewers recognise good after-sales follow-up and consistent service standards.",
    ],
    "mixed": [
        "Buyers like the products, though some say responses slow down at busy times.",
        "Several reviewers praise the staff but want more accurate delivery estimates.",
        "Customers generally value the service while noting occasional stock shortages.",
        "Feedback is positive on quality but mixed on waiting times and follow-up.",
        "Clients find pricing reasonable, although scheduling has sometimes been inconvenient.",
        "Comments show repeat demand alongside requests for quicker issue resolution.",
        "Some buyers recommend the business, while others report inconsistent turnaround.",
        "Customers appreciate friendly support but ask for better progress updates.",
        "Feedback mentions satisfactory outcomes with occasional booking or ordering problems.",
        "Reviewers see good value but would prefer a more predictable service experience.",
    ],
    "negative": [
        "Several customers describe repeat delays in receiving their orders or appointments.",
        "Recent comments mention unanswered enquiries and uncertainty over delivery dates.",
        "Reviewers report difficulty obtaining updates after a service issue was raised.",
        "Some buyers say stock availability did not match the information given initially.",
        "Customers complain that promised callbacks have not always taken place.",
        "A number of reviewers mention inconsistent service during busy periods.",
        "Several clients report that delays were resolved only after multiple follow-ups.",
        "Feedback raises concerns about missed time estimates and unclear communication.",
        "Some regular customers say the level of responsiveness has declined recently.",
        "Reviewers highlight recurring problems with order fulfilment and support availability.",
    ],
}

EXTRA_CONTEXT = [
    "Customers also asked for clearer status notifications.",
    "The team has started reviewing the comments in its weekly operations meeting.",
    "Several customers said they would consider ordering again.",
    "Feedback volume was higher than usual during the last campaign.",
    "The business has noted the suggestions for future service changes.",
    "Reviewers also mentioned the importance of predictable response times.",
]


def assign_risk_tier(row):
    """Pre-application financial signals only; never reads target label."""
    credit = int(row["credit_score"])
    late = int(row["late_payments_12m"])
    ratio = float(row.get("debt_to_revenue_ratio", row.get("debt_service_ratio")))
    margin = float(row["profit_margin_pct"])
    cash = float(row["monthly_net_cash_flow_myr"])
    stress = (0.031 * (650 - credit) + 0.50 * late + 4.2 * (ratio - 0.18)
              - 0.033 * (margin - 10) + (0.55 if cash < 0 else 0))
    return "stable" if stress < 0.1 else "mixed" if stress < 1.6 else "strained"


def revise(rows):
    revised = []
    for row in rows:
        row = dict(row)
        index = int(row["application_id"].removeprefix("SME"))
        rng = random.Random(SEED * 17 + index * 1789)
        tier = assign_risk_tier(row)
        industry = row["industry"]
        purpose = row["loan_purpose"]
        row["owner_statement"] = " ".join([
            rng.choice(SECTOR_CONTEXT[industry]),
            rng.choice(OWNER_FINANCIAL[tier]),
            rng.choice(LOAN_PURPOSE[purpose]),
        ])
        review_band_weights = {
            "stable": (0.78, 0.20, 0.02),
            "mixed": (0.26, 0.65, 0.09),
            "strained": (0.07, 0.34, 0.59),
        }
        band = rng.choices(["positive", "mixed", "negative"],
                           weights=review_band_weights[tier], k=1)[0]
        review_day = date.fromisoformat(row["application_date"]) - timedelta(days=rng.randint(7, 90))
        # The date is an artificial review observation date, not a post-loan signal.
        message = rng.choice(CUSTOMER_FEEDBACK[band])
        if rng.random() < 0.34:
            message += " " + rng.choice(EXTRA_CONTEXT)
        row["customer_feedback"] = (
            f"Customer review summary recorded {review_day.isoformat()}: {message}")
        # Rename is semantically accurate, since denominator is gross revenue.
        if "debt_service_ratio" in row:
            value = row.pop("debt_service_ratio")
            row["debt_to_revenue_ratio"] = value
        revised.append(row)
    return revised


def main():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        old_fields = reader.fieldnames
        rows = list(reader)
    if not old_fields or len(rows) != 1500:
        raise ValueError("Expected the original 1,500-row CSV with a header.")
    if "debt_service_ratio" in old_fields:
        fields = ["debt_to_revenue_ratio" if c == "debt_service_ratio" else c for c in old_fields]
    else:
        fields = list(old_fields)
    updated = revise(rows)
    if set(fields) != set(updated[0]):
        raise ValueError("Unexpected field mismatch during text regeneration.")
    if len({r["application_id"] for r in updated}) != 1500:
        raise ValueError("Application IDs must remain unique.")
    if not all(float(r["debt_to_revenue_ratio"]) >= 0 for r in updated):
        raise ValueError("Invalid debt-to-revenue ratio.")
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(updated)
    print(f"Revised {len(updated)} rows: renamed ratio + regenerated both text fields (fixed seed {SEED}).")


if __name__ == "__main__":
    main()
