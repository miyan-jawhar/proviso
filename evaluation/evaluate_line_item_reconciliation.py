"""Evaluate deterministic line-item reconciliation vs. naive flat retainer alerts.

Quantifies false-positive breach elimination across contract-authorized overtime
hours, expense pass-throughs, milestone/deposit allowances, per-recipient
multipliers, and cumulative aggregate ceilings using ``obligation_engine``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.obligation_engine import reconcile_contract_ledger  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "recon_great_lakes_overtime",
        "name": "Great Lakes Dredge & Dock — Base + Overtime + Expenses",
        "contract": {
            "effective_date": "2023-01-01",
            "expiry_date": "2024-12-31",
            "monthly_cap": 12864,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {
                "overtime_hours_threshold": 48,
                "overtime_hourly_rate": 268.0,
                "reimbursable_expenses": True,
                "reimbursement_cap": 5000.0,
            },
        },
        "invoices": [
            {"invoice_id": 1, "invoice_date": "2023-05-15", "amount_due": 16744.0},
            {"invoice_id": 2, "invoice_date": "2023-06-15", "amount_due": 16864.0},
        ],
        "line_items": [
            {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "RETAINER", "quantity": 1, "unit_rate": 12864, "amount": 12864},
            {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 268, "amount": 2680},
            {"invoice_id": 1, "invoice_date": "2023-05-15", "category": "EXPENSE_REIMBURSEMENT", "quantity": 1, "unit_rate": 1200, "amount": 1200},
            {"invoice_id": 2, "invoice_date": "2023-06-15", "category": "RETAINER", "quantity": 1, "unit_rate": 12864, "amount": 12864},
            {"invoice_id": 2, "invoice_date": "2023-06-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 400, "amount": 4000},
        ],
        "expected_naive_breaches": 2,
        "expected_reconciled_breaches": 1,
        "expected_fp_eliminated": 1,
    },
    {
        "id": "recon_caredx_milestone_aggregate",
        "name": "CareDx — Milestone Allowance & Cumulative $70,000 Aggregate Ceiling",
        "contract": {
            "effective_date": "2022-05-01",
            "expiry_date": "2022-10-31",
            "monthly_cap": 10000,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {
                "milestone_bonus": 10000,
                "reimbursable_expenses": True,
                "aggregate_cap": 70000,
            },
        },
        "invoices": [
            {"invoice_id": 10, "invoice_date": "2022-06-15", "amount_due": 21500.0},
            {"invoice_id": 11, "invoice_date": "2022-07-15", "amount_due": 55000.0},
        ],
        "line_items": [
            {"invoice_id": 10, "invoice_date": "2022-06-15", "category": "RETAINER", "amount": 10000},
            {"invoice_id": 10, "invoice_date": "2022-06-15", "category": "MILESTONE", "amount": 10000},
            {"invoice_id": 10, "invoice_date": "2022-06-15", "category": "EXPENSE_REIMBURSEMENT", "amount": 1500},
            {"invoice_id": 11, "invoice_date": "2022-07-15", "category": "RETAINER", "amount": 10000},
            {"invoice_id": 11, "invoice_date": "2022-07-15", "category": "FIXED_FEE", "amount": 45000},
        ],
        "expected_naive_breaches": 2,
        "expected_reconciled_breaches": 1,
        "expected_fp_eliminated": 1,
    },
    {
        "id": "recon_applife_three_founders",
        "name": "Applife Digital Solutions — Stepped Tiers x 3 Founders",
        "contract": {
            "effective_date": "2023-08-09",
            "expiry_date": "2025-07-29",
            "monthly_cap": 5555,
            "obligation_type": "stepped_schedule",
            "cap_tiers": [
                {"period_start": "2023-08-09", "period_end": "2024-08-08", "monthly_cap": 2777},
                {"period_start": "2024-08-09", "period_end": "2025-07-29", "monthly_cap": 5555},
            ],
            "contract_modifiers": {"per_recipient_multiplier": 3},
        },
        "invoices": [
            {"invoice_id": 20, "invoice_date": "2023-11-15", "amount_due": 8331.0},
            {"invoice_id": 21, "invoice_date": "2024-11-15", "amount_due": 16665.0},
        ],
        "line_items": [
            {"invoice_id": 20, "invoice_date": "2023-11-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder 1"},
            {"invoice_id": 20, "invoice_date": "2023-11-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder 2"},
            {"invoice_id": 20, "invoice_date": "2023-11-15", "category": "RETAINER", "amount": 2777, "recipient_name": "Founder 3"},
            {"invoice_id": 21, "invoice_date": "2024-11-15", "category": "RETAINER", "amount": 5555, "recipient_name": "Founder 1"},
            {"invoice_id": 21, "invoice_date": "2024-11-15", "category": "RETAINER", "amount": 5555, "recipient_name": "Founder 2"},
            {"invoice_id": 21, "invoice_date": "2024-11-15", "category": "RETAINER", "amount": 5555, "recipient_name": "Founder 3"},
        ],
        "expected_naive_breaches": 2,
        "expected_reconciled_breaches": 0,
        "expected_fp_eliminated": 2,
    },
    {
        "id": "recon_ibotta_legal_expenses",
        "name": "Ibotta — Monthly Retainer + $5,500 Reimbursable Cap",
        "contract": {
            "effective_date": "2025-04-28",
            "expiry_date": "2025-10-25",
            "monthly_cap": 500,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {"reimbursable_expenses": True, "reimbursement_cap": 5500.0},
        },
        "invoices": [
            {"invoice_id": 30, "invoice_date": "2025-05-15", "amount_due": 4000.0},
            {"invoice_id": 31, "invoice_date": "2025-06-15", "amount_due": 3500.0},
        ],
        "line_items": [
            {"invoice_id": 30, "invoice_date": "2025-05-15", "category": "RETAINER", "amount": 500},
            {"invoice_id": 30, "invoice_date": "2025-05-15", "category": "EXPENSE_REIMBURSEMENT", "amount": 3500},
            # Second month adds $3,000 expense -> total expenses $6,500 > $5,500 cap ($1,000 unauthorized excess)
            {"invoice_id": 31, "invoice_date": "2025-06-15", "category": "RETAINER", "amount": 500},
            {"invoice_id": 31, "invoice_date": "2025-06-15", "category": "EXPENSE_REIMBURSEMENT", "amount": 3000},
        ],
        "expected_naive_breaches": 2,
        "expected_reconciled_breaches": 1,
        "expected_fp_eliminated": 1,
    },
    {
        "id": "recon_overtime_threshold_shortfall",
        "name": "Great Lakes Overtime Threshold — Rejects OT Before 48h Base Hours Met",
        "contract": {
            "effective_date": "2023-01-01",
            "expiry_date": "2024-12-31",
            "monthly_cap": 12864,
            "obligation_type": "fixed_retainer",
            "contract_modifiers": {
                "overtime_hours_threshold": 48,
                "overtime_hourly_rate": 268.0,
            },
        },
        "invoices": [
            {"invoice_id": 40, "invoice_date": "2023-08-15", "amount_due": 15544.0},
            {"invoice_id": 41, "invoice_date": "2023-09-15", "amount_due": 10720.0},
        ],
        "line_items": [
            # Month 1: 48 base hours met -> $2,680 overtime authorized cleanly
            {"invoice_id": 40, "invoice_date": "2023-08-15", "category": "RETAINER", "quantity": 48, "unit_rate": 268, "amount": 12864},
            {"invoice_id": 40, "invoice_date": "2023-08-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 268, "amount": 2680},
            # Month 2: only 30 base hours logged (< 48h threshold) -> overtime rejected even under gross monthly cap
            {"invoice_id": 41, "invoice_date": "2023-09-15", "category": "RETAINER", "quantity": 30, "unit_rate": 268, "amount": 8040},
            {"invoice_id": 41, "invoice_date": "2023-09-15", "category": "OVERTIME_HOURS", "quantity": 10, "unit_rate": 268, "amount": 2680},
        ],
        "expected_naive_breaches": 1,
        "expected_reconciled_breaches": 1,
        "expected_fp_eliminated": 1,
    },
]


def run_suite() -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    total_naive = 0
    total_reconciled = 0
    total_fp_eliminated = 0

    for sc in SCENARIOS:
        res = reconcile_contract_ledger(sc["contract"], sc["invoices"], sc["line_items"])
        passed = (
            res["naive_breach_months"] == sc["expected_naive_breaches"]
            and res["reconciled_breach_months"] == sc["expected_reconciled_breaches"]
            and res["false_positives_eliminated"] == sc["expected_fp_eliminated"]
        )
        total_naive += res["naive_breach_months"]
        total_reconciled += res["reconciled_breach_months"]
        total_fp_eliminated += res["false_positives_eliminated"]
        results.append({
            "id": sc["id"],
            "name": sc["name"],
            "passed": passed,
            "naive_breach_months": res["naive_breach_months"],
            "reconciled_breach_months": res["reconciled_breach_months"],
            "false_positives_eliminated": res["false_positives_eliminated"],
            "aggregate_breach": res["aggregate_breach"],
        })

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "total_naive_breach_months": total_naive,
        "total_reconciled_breach_months": total_reconciled,
        "false_positives_eliminated": total_fp_eliminated,
        "false_positive_reduction_rate": round(total_fp_eliminated / max(total_naive, 1), 4),
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({"scenario_count": len(SCENARIOS)}, indent=2))
        return

    report = run_suite()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"line-item-reconciliation-{report['timestamp']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": report, "result_file": str(out)}, indent=2))
    if report["passed"] != report["total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
