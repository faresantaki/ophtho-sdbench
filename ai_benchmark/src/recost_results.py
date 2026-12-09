#!/usr/bin/env python3
"""
Post-hoc re-costing utility for completed SDBench result folders.

Recomputes `cost_analysis_ophtho_cpt` and updates `ophtho_joint_evaluation.json`
in-place from saved `requested_tests_only` logs without re-running any diagnostic
agent, Gatekeeper, or Judge LLM calls.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SDBENCH_ROOT = REPO_ROOT / "sdbench"
sys.path.insert(0, str(SDBENCH_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from sdbench import config as sdbench_config, models as sdbench_models
from sdbench.costing import cache as cost_cache, costing
import ophtho_rubric_judge


def recost_result_dir(result_dir: Path) -> dict:
    cfg = sdbench_config.get_sdbench_config("ophtho", "ophtho")
    cost_cfg = sdbench_config.CostingConfig.from_sdbench_config(cfg)
    enriched_cases = ophtho_rubric_judge.load_enriched_cases()

    json_files = sorted(glob.glob(str(result_dir / "json" / "case_k*.json")))
    if not json_files:
        raise FileNotFoundError(f"No case JSON files found in {result_dir / 'json'}")

    results = []
    for jp in json_files:
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)
        req_tests = data.get("requested_tests_only", [])
        est = costing.estimate_costs(req_tests, num_rounds=1, config=cost_cfg)
        data["cost_analysis_ophtho_cpt"] = est
        if not data.get("api_compute_cost") or data["api_compute_cost"].get("source") != "live_api_usage":
            data["api_compute_cost"] = sdbench_models.estimate_usage_from_message_logs(
                data,
                agent_model=str(data.get("model") or "gpt-4o"),
                gatekeeper_model=str(cfg.gatekeeper_model),
                judge_model=str(cfg.judge_model),
            )
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        results.append(data)

    summary = ophtho_rubric_judge.summarize_ophtho_run(results, enriched_cases)
    out_path = result_dir / "ophtho_joint_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute costs on existing SDBench result directories.")
    parser.add_argument("result_dirs", nargs="+", help="Result directories to re-cost")
    args = parser.parse_args()

    for rd in args.result_dirs:
        p = Path(rd)
        summary = recost_result_dir(p)
        m = summary["sdbench_metrics"]
        api = summary["api_compute_metrics"]
        print(
            f"[{p.name}] Accuracy={m['accuracy_pct']['mean']:.1f}% | "
            f"Mean Test Cost=${m['ancillary_test_cost_usd']['mean']:.2f} | "
            f"Mean Total Clinical Cost=${m['total_workup_cost_usd']['mean']:.2f} | "
            f"Mean Agent API Cost=${api['agent_api_cost_usd']['mean']:.4f}/case "
            f"({api['agent_total_tokens_per_case']['mean']:.0f} tokens, "
            f"{api['agent_llm_calls_per_case']['mean']:.1f} calls)"
        )


if __name__ == "__main__":
    main()
