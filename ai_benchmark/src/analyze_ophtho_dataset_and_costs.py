#!/usr/bin/env python3
"""
Analyze the 100-case Ophtho-SDBench dataset (arXiv:2510.22414) and compute the
ground-truth clinical workup costs across all 10 ophthalmic subspecialties
using the Ophthalmology-Tailored CPT & Exam Costing engine (`ophtho_cpt`).
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SDBENCH_ROOT = PROJECT_ROOT / "sdbench"
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SDBENCH_ROOT))
sys.path.insert(0, str(SRC_ROOT))
os.environ["SDBENCH_DATA_PATH"] = str(SDBENCH_ROOT / "data")

from sdbench import config as sdbench_config
from sdbench.costing import costing
import ophtho_rubric_judge


def main() -> None:
    enriched_map = ophtho_rubric_judge.load_enriched_cases()
    cfg = sdbench_config.get_sdbench_config("ophtho", "ophtho")
    cost_cfg = sdbench_config.CostingConfig.from_sdbench_config(cfg)

    subspecialty_stats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_frequency: Counter[str] = Counter()
    cpt_frequency: Counter[str] = Counter()

    all_total_costs: list[float] = []
    all_ancillary_costs: list[float] = []
    all_bundled_counts: list[int] = []
    all_ancillary_counts: list[int] = []

    for cid, case in sorted(enriched_map.items(), key=lambda kv: int(kv[0])):
        sub = case["subspecialty"]
        doc_tests = [t["name"] for t in case.get("tests", [])]
        for t in doc_tests:
            test_frequency[t] += 1

        est = costing.estimate_costs(doc_tests, num_rounds=1, config=cost_cfg)
        tot_cost = float(est["totals"]["total_with_visits"])
        anc_cost = float(est["totals"]["tests_only"])
        details = est.get("cost_details", [])
        n_bundled = sum(1 for d in details if (d.get("cost") or 0.0) == 0.0)
        n_anc = sum(1 for d in details if (d.get("cost") or 0.0) > 0.0)

        for d in details:
            cpts = (d.get("cpt_estimate") or {}).get("cpt_codes", [])
            for c in cpts:
                cpt_frequency[f"{c} ({d['test_name']})"] += 1

        all_total_costs.append(tot_cost)
        all_ancillary_costs.append(anc_cost)
        all_bundled_counts.append(n_bundled)
        all_ancillary_counts.append(n_anc)

        subspecialty_stats[sub].append(
            {
                "case_id": cid,
                "diagnosis": case["final_diagnosis"],
                "split": case["case_sets"][0],
                "total_cost": tot_cost,
                "ancillary_cost": anc_cost,
                "n_bundled_exams": n_bundled,
                "n_ancillary_tests": n_anc,
            }
        )

    report: dict[str, Any] = {
        "dataset": "ophtho (arXiv:2510.22414 adapted for SDBench)",
        "total_cases": len(enriched_map),
        "splits": {"validation": 20, "test": 80, "validationandtest": 100},
        "base_ophthalmic_visit_fee_usd": cost_cfg.clinician_cost,
        "overall_ground_truth_workup": {
            "mean_total_cost_usd": float(np.mean(all_total_costs)),
            "median_total_cost_usd": float(np.median(all_total_costs)),
            "min_total_cost_usd": float(np.min(all_total_costs)),
            "max_total_cost_usd": float(np.max(all_total_costs)),
            "mean_ancillary_cpt_cost_usd": float(np.mean(all_ancillary_costs)),
            "mean_bundled_exam_components_per_case": float(np.mean(all_bundled_counts)),
            "mean_billable_ancillary_tests_per_case": float(np.mean(all_ancillary_counts)),
        },
        "by_subspecialty": {},
        "most_common_documented_exams_and_tests": test_frequency.most_common(25),
    }

    for sub, items in sorted(subspecialty_stats.items(), key=lambda kv: -len(kv[1])):
        n_val = sum(1 for x in items if x["split"] == "validation")
        n_test = sum(1 for x in items if x["split"] == "test")
        published = ophtho_rubric_judge.ARXIV_2510_22414_BENCHMARKS["by_subspecialty_top1"].get(sub, {})
        report["by_subspecialty"][sub] = {
            "n_cases": len(items),
            "n_validation": n_val,
            "n_test": n_test,
            "mean_total_workup_cost_usd": round(float(np.mean([x["total_cost"] for x in items])), 2),
            "mean_ancillary_cpt_cost_usd": round(float(np.mean([x["ancillary_cost"] for x in items])), 2),
            "mean_bundled_exams": round(float(np.mean([x["n_bundled_exams"] for x in items])), 2),
            "mean_ancillary_tests": round(float(np.mean([x["n_ancillary_tests"] for x in items])), 2),
            "published_arxiv_2510_22414_top1_pct": published,
        }

    out_path = PROJECT_ROOT / "data" / "ophtho_dataset_workup_cost_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Saved dataset & CPT workup audit to: {out_path}")
    print("\n=== Ophtho-SDBench Ground-Truth Workup & Subspecialty Summary ===")
    print(f"Total Cases: {report['total_cases']} (20 Validation / 80 Test)")
    ov = report["overall_ground_truth_workup"]
    print(
        f"Ground-Truth Vignette Workup Cost: Mean ${ov['mean_total_cost_usd']:.2f} "
        f"(Base Visit $185.00 + Mean Ancillary CPT ${ov['mean_ancillary_cpt_cost_usd']:.2f}; "
        f"Range ${ov['min_total_cost_usd']:.0f}–${ov['max_total_cost_usd']:.0f})"
    )
    print(
        f"Mean Documented Maneuvers per Vignette: {ov['mean_bundled_exam_components_per_case']:.2f} bundled exams + "
        f"{ov['mean_billable_ancillary_tests_per_case']:.2f} billable ancillary CPT tests\n"
    )
    for sub, st in report["by_subspecialty"].items():
        print(
            f"- {sub:45s} | n={st['n_cases']:2d} (val={st['n_validation']}, test={st['n_test']:2d}) | "
            f"Mean Workup: ${st['mean_total_workup_cost_usd']:6.2f} (Ancillary CPT: ${st['mean_ancillary_cpt_cost_usd']:6.2f})"
        )


if __name__ == "__main__":
    main()
