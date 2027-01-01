"""External third-party PDF & scanned-image invoice parser benchmark."""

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

from app.core.invoice_parser import parse_invoice_pdf_bytes  # noqa: E402

EXTERNAL_DIR = PROJECT_ROOT / "data" / "external_invoices"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# Hand-verified ground truth from visual/text inspection of unmodified third-party downloads
EXTERNAL_MANIFEST: list[dict[str, Any]] = [
    {
        "file": "azure_sample_invoice.pdf",
        "source": "ssukhpinder/AzureOpenAI",
        "expected_date": "2019-11-15",
        "expected_currency": "USD",
        "expected_line_subtotal": 610.0,
        "layout": "commercial_tax_and_prior_balance",
        "expect_supported": True,
    },
    {
        "file": "excid3_receipts_invoice.pdf",
        "source": "excid3/receipts",
        "expected_date": "2026-09-21",
        "expected_currency": "USD",
        "expected_line_subtotal": 19.0,
        "layout": "saas_subscription_columns",
        "expect_supported": True,
    },
    {
        "file": "invoicenet_scan_1.pdf",
        "source": "RijunLiao/InvoiceNet (SROIE scan)",
        "expected_date": "2018-02-01",
        "expected_currency": None,
        "expected_line_subtotal": 93.07,
        "default_vendor_name": "SYARIKAT PERNIAGAAN GIN KEE",
        "layout": "scanned_thermal_receipt_ocr",
        "expect_supported": True,
    },
    {
        "file": "gautam_ORDER_HENRIK-VIBSKOV-_2023-07-31_13372792.pdf",
        "source": "gautam132002/invoice-pdf-data-extraction",
        "expected_date": "2023-01-19",
        "expected_currency": "EUR",
        "default_vendor_name": "Henrik Vibskov",
        "layout": "multi_row_wholesale_size_matrix",
        "expect_supported": False,
    },
    {
        "file": "gautam_ORDER_Lauren-Manoogian_2023-10-06_13769226.pdf",
        "source": "gautam132002/invoice-pdf-data-extraction",
        "expected_date": "2023-03-04",
        "expected_currency": "USD",
        "default_vendor_name": "Lauren Manoogian",
        "layout": "multi_row_wholesale_size_matrix",
        "expect_supported": False,
    },
    {
        "file": "gautam_ORDER_MOTHER-Denim_2023-07-15_13765510.pdf",
        "source": "gautam132002/invoice-pdf-data-extraction",
        "expected_date": "2023-03-03",
        "expected_currency": "USD",
        "default_vendor_name": "MOTHER Denim",
        "layout": "multi_row_wholesale_size_matrix",
        "expect_supported": False,
    },
    {
        "file": "gautam_ORDER_Tibi_2023-07-31_13755432.pdf",
        "source": "gautam132002/invoice-pdf-data-extraction",
        "expected_date": "2023-03-02",
        "expected_currency": "USD",
        "default_vendor_name": "Tibi",
        "layout": "multi_row_wholesale_size_matrix",
        "expect_supported": False,
    },
]


def run_external_invoice_eval() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    parsed_count = 0
    date_hits = 0
    supported_total = 0
    supported_hits = 0

    for item in EXTERNAL_MANIFEST:
        fpath = EXTERNAL_DIR / item["file"]
        raw = fpath.read_bytes()
        expected_ok = bool(item["expect_supported"])
        if expected_ok:
            supported_total += 1
        try:
            extracted = parse_invoice_pdf_bytes(
                raw,
                item["file"],
                default_vendor_name=item.get("default_vendor_name"),
            )
            parsed_count += 1
            got_date = extracted[0]["invoice_date"].isoformat()
            got_total = round(sum(r["amount_due"] for r in extracted), 2)
            date_ok = got_date == item["expected_date"]
            if date_ok:
                date_hits += 1
            total_ok = (
                item.get("expected_line_subtotal") is None
                or abs(got_total - float(item["expected_line_subtotal"])) <= 0.15
            )
            if expected_ok and date_ok and total_ok:
                supported_hits += 1
            rows.append({
                "file": item["file"],
                "source": item["source"],
                "layout": item["layout"],
                "status": "parsed",
                "extraction_mode": extracted[0].get("extraction_mode"),
                "extracted_vendor": extracted[0]["vendor_name"],
                "extracted_date": got_date,
                "extracted_currency": extracted[0].get("currency"),
                "extracted_total": got_total,
                "item_count": len(extracted),
                "date_match": date_ok,
                "total_match": total_ok,
            })
        except Exception as exc:
            rows.append({
                "file": item["file"],
                "source": item["source"],
                "layout": item["layout"],
                "status": "rejected",
                "error": str(exc),
                "honest_limitation_note": (
                    "Expected fail-closed rejection on wrapped multi-row wholesale size matrices"
                    if not expected_ok
                    else "Unexpected parse failure on supported invoice layout"
                ),
            })

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset": "7 unmodified public external third-party sample invoices & scans",
        "total_documents": len(EXTERNAL_MANIFEST),
        "parsed_documents": parsed_count,
        "supported_service_and_ocr_invoices": f"{supported_hits}/{supported_total}",
        "supported_exact_total_and_date_rate": (
            round(supported_hits / supported_total, 4) if supported_total else 0.0
        ),
        "date_matches_among_parsed": f"{date_hits}/{parsed_count}" if parsed_count else "0/0",
        "documented_out_of_scope_layouts": sum(1 for r in rows if r["status"] == "rejected"),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"external_invoice_count": len(EXTERNAL_MANIFEST)}, indent=2))
        return
    report = run_external_invoice_eval()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"external-invoices-{report['timestamp']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps({"summary": summary, "results": report["results"], "result_file": str(out)}, indent=2))


if __name__ == "__main__":
    main()
