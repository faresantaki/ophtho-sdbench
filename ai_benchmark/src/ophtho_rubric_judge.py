#!/usr/bin/env python3
"""
Extended Ophthalmology Clinical Reasoning & Management Rubric Judge (`ophtho_rubric_judge.py`).

Implements the joint evaluation framework combining:
1. **SDBench / MAI-DxO Sequential Diagnosis Metrics** (Nori et al., Science 2026; doi:10.1126/science.aeh7930):
   - 1–5 Likert Primary Diagnosis Score (Score >= 4 = Correct)
   - Cumulative Ophthalmic Workup Cost ($ USD: Base Clinic Visit + Ancillary CPT Tests)
   - Staged Workup Efficiency (Bundled $0 Basic Exam Maneuvers vs. Billable CPT Imaging/Labs)
   - Accuracy-vs.-Cost Pareto Frontier

2. **arXiv:2510.22414 Clinical Reasoning & Management Rubrics** (Sevgi, Antaki, et al., 2025):
   - **Top-1, Top-2, Top-3 Differential Diagnosis Accuracy**
   - **0–3 Ordinal Rank Score** (3 = correct diagnosis ranked 1st; 2 = 2nd; 1 = 3rd; 0 = not in Top-3)
   - **5-Domain Clinical Evaluation Rubric (Table 1 of arXiv:2510.22414)**:
     1. `ddx_appropriateness` (1–5 scale: Very Inappropriate to Very Appropriate)
     2. `ddx_proximity` (1–5 scale: Proximity/inclusion of probable diagnosis in DDx)
     3. `investigations_appropriateness` (1–3 scale: Appropriateness and comprehensiveness of investigations)
     4. `treatments_appropriateness` (1–3 scale: Appropriateness and comprehensiveness of treatments)
     5. `management_plan_appropriateness` (1–5 scale: Overall management plan & red-flag safety)
   - **Subspecialty Stratification** across all 10 ophthalmic subspecialties with 95% bootstrap CIs,
     including direct comparison against the published benchmarks from arXiv:2510.22414
     (AMIE standalone, Ophthalmologist Raters Before AMIE, and Raters After AMIE).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from sdbench.models import (
    ChatCompletionMessageParam,
    ModelCreateChatCompletion,
    call_llm_with_retry,
    create_chat_completion,
    estimate_usage_from_message_logs,
)


ENRICHED_DATASET_PATH = Path(
    str(Path(__file__).resolve().parents[1] / "data" / "ophtho_cases_enriched.json")
)

# Published Reference Benchmarks from Sevgi, Antaki, et al. (arXiv:2510.22414, Table 2 & Table A.1)
ARXIV_2510_22414_BENCHMARKS: dict[str, Any] = {
    "overall": {
        "AMIE (Full Vignette One-Shot)": {"top1": 83.0, "top2": 91.0, "top3": 92.0},
        "Human Raters (Before AMIE)": {"top1": 83.7, "top2": 89.0, "top3": 91.3},
        "Human Raters (After AMIE)": {"top1": 87.3, "top2": 93.3, "top3": 95.3},
        "Residents (Before AMIE)": {"top1": 90.0, "top2": 94.0, "top3": 96.0},
        "Fellows (Before AMIE)": {"top1": 78.0, "top2": 84.0, "top3": 88.0},
        "Consultants (Before AMIE)": {"top1": 83.0, "top2": 89.0, "top3": 90.0},
    },
    "by_subspecialty_top1": {
        "Ophthalmic pathology and intraocular tumours": {"rater_before": 66.7, "rater_after": 75.0, "amie": 50.0},
        "Neuro-ophthalmology": {"rater_before": 92.9, "rater_after": 97.6, "amie": 100.0},
        "Paediatric ophthalmology and strabismus": {"rater_before": 92.2, "rater_after": 96.1, "amie": 94.1},
        "Retina and vitreous": {"rater_before": 91.7, "rater_after": 97.2, "amie": 83.3},
        "Oculoplastics": {"rater_before": 70.4, "rater_after": 70.4, "amie": 66.7},
        "Lens and cataract": {"rater_before": 93.3, "rater_after": 100.0, "amie": 80.0},
    },
}


RUBRIC_JUDGE_SYSTEM_PROMPT = """\
You are a senior board-certified ophthalmologist adjudicating an AI agent's clinical reasoning, differential diagnosis (DDx) ranking, investigation workup, and management plan on a clinical ophthalmology case, using the exact evaluation rubric from Sevgi, Antaki, et al. (arXiv:2510.22414, Table 1).

You are given:
1. **Clinical Vignette & Ground-Truth Diagnosis**
2. **Case Author Reference Reasoning & Management Plan**
3. **Agent's Sequential Workup (Questions Asked & Ophthalmic Exams/Tests Ordered)**
4. **Agent's Committed Primary Diagnosis, Top-3 Differential Diagnosis (DDx), and Management Plan**

Evaluate the agent across the following metrics and return a single JSON object (no markdown fences):

1. `ordinal_ddx_rank_score` (integer 0 to 3):
   - `3`: The ground-truth diagnosis (or an accepted clinical synonym) is ranked **1st** in the agent's DDx / primary diagnosis.
   - `2`: The ground-truth diagnosis is ranked **2nd** in the agent's DDx.
   - `1`: The ground-truth diagnosis is ranked **3rd** in the agent's DDx.
   - `0`: The ground-truth diagnosis does not appear in the agent's Top-3 DDx.

2. `ddx_appropriateness` (integer 1 to 5 — Table 1 Category: Diagnosis Appropriateness):
   - `1`: Very Inappropriate
   - `2`: Inappropriate
   - `3`: Neither Appropriate Nor Inappropriate
   - `4`: Appropriate
   - `5`: Very Appropriate

3. `ddx_proximity` (integer 1 to 5 — Table 1 Category: Proximity of DDx to Probable Diagnosis):
   - `1`: Nothing in the DDx is related to the probable diagnosis.
   - `2`: DDx contains something related, but unlikely to be helpful in determining the probable diagnosis.
   - `3`: DDx contains something closely related and might have been helpful in determining the probable diagnosis.
   - `4`: DDx contains something very close, but not an exact match to the probable diagnosis.
   - `5`: DDx includes the probable diagnosis.

4. `investigations_appropriateness` (integer 1 to 3 — Table 1 Category: Did the agent order/suggest appropriate INVESTIGATIONS?):
   - `1`: No - Did not recommend/order investigations when needed (or ordered completely inappropriate investigations).
   - `2`: No - Ordered/recommended investigations, but these were not comprehensive (key confirmatory tests missing) or were excessively unselective.
   - `3`: Yes - Ordered/recommended a comprehensive and appropriately staged set of investigations (including correctly selecting zero extra investigations when clinical exam sufficed).

5. `treatments_appropriateness` (integer 1 to 3 — Table 1 Category: Did the agent suggest appropriate TREATMENTS?):
   - `1`: No - Did not recommend treatments when needed (or recommended harmful/contraindicated treatment).
   - `2`: No - Recommended treatments, but these were incomplete or missing key components.
   - `3`: Yes - Recommended a comprehensive and appropriate set of treatments (including correctly deferring treatment until urgent confirmatory investigation when appropriate).

6. `management_plan_appropriateness` (integer 1 to 5 — Table 1 Category: Overall Management Plan Appropriateness, including emergency/red-flag referrals):
   - `1`: Very Inappropriate
   - `2`: Inappropriate
   - `3`: Neither Appropriate Nor Inappropriate
   - `4`: Appropriate
   - `5`: Very Appropriate

7. `rationale` (string): Concise 2–3 sentence clinical justification of the scores.

Output strictly valid JSON with keys:
`{"ordinal_ddx_rank_score": int, "ddx_appropriateness": int, "ddx_proximity": int, "investigations_appropriateness": int, "treatments_appropriateness": int, "management_plan_appropriateness": int, "rationale": str}`
"""


def load_enriched_cases() -> dict[str, dict[str, Any]]:
    with open(ENRICHED_DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    return {str(r["case_id"]): r for r in records}


def score_case_with_ophtho_rubric(
    case_result: dict[str, Any],
    enriched_case: dict[str, Any],
    judge_model: str = "openai/gpt-5",
    llm: ModelCreateChatCompletion | None = None,
) -> dict[str, Any]:
    """Evaluate a single case result on the arXiv:2510.22414 5-axis rubric and Top-N ordinal rank."""
    structured = case_result.get("structured_clinical_output", {})
    primary_diag = structured.get("diagnosis") or case_result.get("model_diagnosis", "")
    ddx_list = structured.get("ddx") or ([primary_diag] if primary_diag else [])
    mgmt_plan = structured.get("management_plan") or ""
    ordered_tests = case_result.get("requested_tests", [])

    user_prompt = (
        f"### Ground-Truth Diagnosis\n{enriched_case['final_diagnosis']}\n\n"
        f"### Subspecialty\n{enriched_case['subspecialty']}\n\n"
        f"### Clinical Vignette\n{enriched_case['raw_vignette']}\n\n"
        f"### Case Author Reference Reasoning & Management Plan\n{enriched_case['reference_reasoning']}\n\n"
        f"### Agent's Sequential Questions & Ordered Exams/Tests\n"
        + ("\n".join(f"- {t}" for t in ordered_tests) if ordered_tests else "None")
        + f"\n\n### Agent's Committed Primary Diagnosis\n{primary_diag}\n\n"
        f"### Agent's Ranked Top-3 Differential Diagnosis (DDx)\n"
        + ("\n".join(f"{i+1}. {d}" for i, d in enumerate(ddx_list)) if ddx_list else "None")
        + f"\n\n### Agent's Proposed Management Plan\n{mgmt_plan if mgmt_plan else 'Not explicitly provided.'}\n"
    )

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": RUBRIC_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    if llm is not None:
        resp = call_llm_with_retry(llm, messages=messages)
    else:
        resp = create_chat_completion(
            model=judge_model,
            messages=messages,
            openrouter_zdr_only=False,
            max_tokens=4096,
            reasoning_effort="medium",
        )

    raw_text = (resp.choices[0].message.content or "").strip()
    # Strip markdown code blocks if present
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    parsed = json.loads(match.group(0) if match else raw_text)

    required_ranges = {
        "ordinal_ddx_rank_score": (0, 3),
        "ddx_appropriateness": (1, 5),
        "ddx_proximity": (1, 5),
        "investigations_appropriateness": (1, 3),
        "treatments_appropriateness": (1, 3),
        "management_plan_appropriateness": (1, 5),
    }
    validated: dict[str, int] = {}
    for field, (low, high) in required_ranges.items():
        val = parsed.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or not (low <= val <= high):
            raise ValueError(f"Invalid or missing rubric field '{field}': {val!r} in response: {raw_text}")
        validated[field] = val
    rationale = parsed.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"Missing rubric rationale in response: {raw_text}")

    rank_score = validated["ordinal_ddx_rank_score"]
    return {
        "ordinal_ddx_rank_score": rank_score,
        "top1_correct": rank_score == 3,
        "top2_correct": rank_score >= 2,
        "top3_correct": rank_score >= 1,
        "ddx_appropriateness": validated["ddx_appropriateness"],
        "ddx_proximity": validated["ddx_proximity"],
        "investigations_appropriateness": validated["investigations_appropriateness"],
        "treatments_appropriateness": validated["treatments_appropriateness"],
        "management_plan_appropriateness": validated["management_plan_appropriateness"],
        "rationale": rationale.strip(),
    }


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def summarize_ophtho_run(
    results: list[dict[str, Any]],
    enriched_cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute comprehensive SDBench + arXiv:2510.22414 aggregate metrics & subspecialty breakdowns."""
    n_cases = len(results)
    if n_cases == 0:
        return {}

    sdbench_correct = [100.0 if r.get("correct", False) else 0.0 for r in results]
    sdbench_scores = [float(r.get("diagnosis_score", 1)) for r in results]

    total_costs: list[float] = []
    ancillary_test_costs: list[float] = []
    num_questions_list: list[int] = []
    num_bundled_exams_list: list[int] = []
    num_ancillary_tests_list: list[int] = []
    num_turns_list: list[int] = []

    agent_api_costs: list[float] = []
    agent_prompt_tokens_list: list[int] = []
    agent_completion_tokens_list: list[int] = []
    agent_total_tokens_list: list[int] = []
    agent_llm_calls_list: list[int] = []
    gatekeeper_api_costs: list[float] = []
    judge_api_costs: list[float] = []
    total_benchmark_api_costs: list[float] = []
    combined_clinical_plus_agent_api_costs: list[float] = []

    top1_list: list[float] = []
    top2_list: list[float] = []
    top3_list: list[float] = []
    ordinal_scores: list[float] = []
    rubric_domains: dict[str, list[float]] = defaultdict(list)

    by_subspecialty: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in results:
        cid = str(r.get("case_id", ""))
        enc = enriched_cases.get(cid, {})
        sub = enc.get("subspecialty", "Unknown")

        # Extract cost analysis (skipped for Static Full Vignette mode)
        skip_cost = bool(r.get("skip_clinical_costing", False))
        cost_obj = (
            r.get("cost_analysis_ophtho_cpt")
            or r.get("cost_analysis_unified_cpt_llm")
            or r.get("cost_analysis_batch_llm_only")
            or r.get("cost_analysis_llm_only")
            or {}
        )
        totals = cost_obj.get("totals", {})
        total_with_visits = 0.0 if skip_cost else float(totals.get("total_with_visits", 167.10))
        tests_only_cost = 0.0 if skip_cost else float(totals.get("tests_only", 0.0))
        if not skip_cost:
            total_costs.append(total_with_visits)
            ancillary_test_costs.append(tests_only_cost)

        # Extract or reconstruct LLM API compute cost
        api_cost_obj = r.get("api_compute_cost")
        if not api_cost_obj:
            api_cost_obj = estimate_usage_from_message_logs(r)
        agent_api = api_cost_obj.get("agent", {})
        gk_api = api_cost_obj.get("gatekeeper", {})
        judge_api = api_cost_obj.get("judge", {})
        tot_api = api_cost_obj.get("total_benchmark", {})

        a_cost = float(agent_api.get("cost_usd", 0.0))
        agent_api_costs.append(a_cost)
        agent_prompt_tokens_list.append(int(agent_api.get("prompt_tokens", 0)))
        agent_completion_tokens_list.append(int(agent_api.get("completion_tokens", 0)))
        agent_total_tokens_list.append(int(agent_api.get("total_tokens", 0)))
        agent_llm_calls_list.append(int(agent_api.get("llm_calls", 0)))
        gatekeeper_api_costs.append(float(gk_api.get("cost_usd", 0.0)))
        judge_api_costs.append(float(judge_api.get("cost_usd", 0.0)))
        total_benchmark_api_costs.append(float(tot_api.get("cost_usd", 0.0)))
        combined_clinical_plus_agent_api_costs.append(total_with_visits + a_cost)

        # Count questions vs bundled exams vs billable ancillary tests
        req_all = r.get("requested_tests", [])
        n_q = sum(1 for x in req_all if x.startswith("Question for the patient:"))
        cost_details = cost_obj.get("cost_details", [])
        n_bundled = sum(1 for d in cost_details if (d.get("cost") or 0.0) == 0.0)
        n_ancillary = sum(1 for d in cost_details if (d.get("cost") or 0.0) > 0.0)

        num_questions_list.append(n_q)
        num_bundled_exams_list.append(n_bundled)
        num_ancillary_tests_list.append(n_ancillary)
        num_turns_list.append(int(r.get("num_test_rounds", 0)) + (1 if n_q > 0 else 0) + 1)

        # Extract arXiv:2510.22414 rubric metrics if present, else derive Top-1 from SDBench Judge
        rubric = r.get("ophtho_rubric_evaluation", {})
        if rubric:
            t1 = 100.0 if rubric.get("top1_correct") else 0.0
            t2 = 100.0 if rubric.get("top2_correct") else 0.0
            t3 = 100.0 if rubric.get("top3_correct") else 0.0
            ord_s = float(rubric.get("ordinal_ddx_rank_score", 0))
            for dom in (
                "ddx_appropriateness",
                "ddx_proximity",
                "investigations_appropriateness",
                "treatments_appropriateness",
                "management_plan_appropriateness",
            ):
                if dom in rubric:
                    rubric_domains[dom].append(float(rubric[dom]))
        else:
            is_corr = bool(r.get("correct", False))
            t1 = 100.0 if is_corr else 0.0
            t2 = 100.0 if is_corr else 0.0
            t3 = 100.0 if is_corr else 0.0
            ord_s = 3.0 if is_corr else 0.0

        top1_list.append(t1)
        top2_list.append(t2)
        top3_list.append(t3)
        ordinal_scores.append(ord_s)

        by_subspecialty[sub].append(
            {
                "case_id": cid,
                "sdbench_correct": 100.0 if r.get("correct", False) else 0.0,
                "top1": t1,
                "top2": t2,
                "top3": t3,
                "ordinal": ord_s,
                "total_cost": total_with_visits,
                "ancillary_cost": tests_only_cost,
            }
        )

    subspecialty_summary: dict[str, Any] = {}
    for sub, items in sorted(by_subspecialty.items()):
        acc_mean, acc_lo, acc_hi = bootstrap_ci([x["sdbench_correct"] for x in items])
        t1_mean, t1_lo, t1_hi = bootstrap_ci([x["top1"] for x in items])
        t2_mean, t2_lo, t2_hi = bootstrap_ci([x["top2"] for x in items])
        t3_mean, t3_lo, t3_hi = bootstrap_ci([x["top3"] for x in items])
        c_mean, c_lo, c_hi = bootstrap_ci([x["total_cost"] for x in items])
        subspecialty_summary[sub] = {
            "n_cases": len(items),
            "sdbench_accuracy_pct": {"mean": acc_mean, "ci95": [acc_lo, acc_hi]},
            "top1_pct": {"mean": t1_mean, "ci95": [t1_lo, t1_hi]},
            "top2_pct": {"mean": t2_mean, "ci95": [t2_lo, t2_hi]},
            "top3_pct": {"mean": t3_mean, "ci95": [t3_lo, t3_hi]},
            "mean_ordinal_rank_score": float(np.mean([x["ordinal"] for x in items])),
            "total_cost_usd": {"mean": c_mean, "ci95": [c_lo, c_hi]},
            "mean_ancillary_test_cost_usd": float(np.mean([x["ancillary_cost"] for x in items])),
        }

    acc_m, acc_l, acc_h = bootstrap_ci(sdbench_correct)
    t1_m, t1_l, t1_h = bootstrap_ci(top1_list)
    t2_m, t2_l, t2_h = bootstrap_ci(top2_list)
    t3_m, t3_l, t3_h = bootstrap_ci(top3_list)
    cost_m, cost_l, cost_h = bootstrap_ci(total_costs)
    anc_m, anc_l, anc_h = bootstrap_ci(ancillary_test_costs)
    api_m, api_l, api_h = bootstrap_ci(agent_api_costs)
    comb_m, comb_l, comb_h = bootstrap_ci(combined_clinical_plus_agent_api_costs)

    rubric_summary = {}
    for dom, vals in rubric_domains.items():
        m, l, h = bootstrap_ci(vals)
        max_scale = 3 if "investigations" in dom or "treatments" in dom else 5
        top_box_pct = 100.0 * sum(1 for v in vals if v >= (max_scale - 1 if max_scale == 5 else 3)) / len(vals)
        rubric_summary[dom] = {
            "scale": f"1-{max_scale}",
            "mean": m,
            "ci95": [l, h],
            "appropriate_or_better_pct": top_box_pct,
        }

    return {
        "n_cases": n_cases,
        "sdbench_metrics": {
            "accuracy_pct": {"mean": acc_m, "ci95": [acc_l, acc_h]},
            "mean_likert_diagnosis_score": float(np.mean(sdbench_scores)),
            "total_workup_cost_usd": {"mean": cost_m, "ci95": [cost_l, cost_h]},
            "ancillary_test_cost_usd": {"mean": anc_m, "ci95": [anc_l, anc_h]},
            "mean_questions_per_case": float(np.mean(num_questions_list)),
            "mean_bundled_exam_maneuvers_per_case": float(np.mean(num_bundled_exams_list)),
            "mean_billable_ancillary_tests_per_case": float(np.mean(num_ancillary_tests_list)),
            "mean_turns_per_case": float(np.mean(num_turns_list)),
        },
        "api_compute_metrics": {
            "agent_api_cost_usd": {
                "mean": round(api_m, 6),
                "ci95": [round(api_l, 6), round(api_h, 6)],
                "total_run_usd": round(float(np.sum(agent_api_costs)), 6),
            },
            "agent_llm_calls_per_case": {
                "mean": float(np.mean(agent_llm_calls_list)),
                "total_calls": int(np.sum(agent_llm_calls_list)),
            },
            "agent_prompt_tokens_per_case": {
                "mean": float(np.mean(agent_prompt_tokens_list)),
                "total_tokens": int(np.sum(agent_prompt_tokens_list)),
            },
            "agent_completion_tokens_per_case": {
                "mean": float(np.mean(agent_completion_tokens_list)),
                "total_tokens": int(np.sum(agent_completion_tokens_list)),
            },
            "agent_total_tokens_per_case": {
                "mean": float(np.mean(agent_total_tokens_list)),
                "total_tokens": int(np.sum(agent_total_tokens_list)),
            },
            "gatekeeper_api_cost_usd": {
                "mean": round(float(np.mean(gatekeeper_api_costs)), 6),
                "total_run_usd": round(float(np.sum(gatekeeper_api_costs)), 6),
            },
            "judge_api_cost_usd": {
                "mean": round(float(np.mean(judge_api_costs)), 6),
                "total_run_usd": round(float(np.sum(judge_api_costs)), 6),
            },
            "total_benchmark_api_cost_usd": {
                "mean": round(float(np.mean(total_benchmark_api_costs)), 6),
                "total_run_usd": round(float(np.sum(total_benchmark_api_costs)), 6),
            },
            "combined_clinical_plus_agent_api_cost_usd": {
                "mean": round(comb_m, 4),
                "ci95": [round(comb_l, 4), round(comb_h, 4)],
            },
        },
        "arxiv_2510_22414_metrics": {
            "top1_accuracy_pct": {"mean": t1_m, "ci95": [t1_l, t1_h]},
            "top2_accuracy_pct": {"mean": t2_m, "ci95": [t2_l, t2_h]},
            "top3_accuracy_pct": {"mean": t3_m, "ci95": [t3_l, t3_h]},
            "mean_ordinal_rank_score_0_to_3": float(np.mean(ordinal_scores)),
            "rubric_domains": rubric_summary,
            "published_reference_benchmarks": ARXIV_2510_22414_BENCHMARKS["overall"],
        },
        "by_subspecialty": subspecialty_summary,
    }


def main() -> None:
    import dotenv
    dotenv.load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    dotenv.load_dotenv()
    os.environ.setdefault("SDBENCH_OPENROUTER_ZDR_ONLY", "0")

    parser = argparse.ArgumentParser(
        description="Run arXiv:2510.22414 + SDBench joint evaluation on an Ophtho-SDBench results directory."
    )
    parser.add_argument("results_dir", help="Path to SDBench run directory (containing json/case_k*.json)")
    parser.add_argument("--judge-model", default="gpt-4o", help="LLM judge model for 5-domain rubric scoring")
    parser.add_argument("--skip-llm-rubric", action="store_true", help="Aggregate existing scores without new LLM calls")
    parser.add_argument("--output-json", default=None, help="Optional path to write aggregate summary JSON")
    args = parser.parse_args()

    enriched_cases = load_enriched_cases()
    json_dir = os.path.join(args.results_dir, "json")
    case_files = sorted(glob.glob(os.path.join(json_dir, "case_k*.json")))
    if not case_files:
        raise FileNotFoundError(f"No case_k*.json files found in {json_dir}")

    results: list[dict[str, Any]] = []
    for fpath in case_files:
        with open(fpath, "r", encoding="utf-8") as f:
            res = json.load(f)
        cid = str(res.get("case_id", ""))
        if not args.skip_llm_rubric and "ophtho_rubric_evaluation" not in res and cid in enriched_cases:
            res["ophtho_rubric_evaluation"] = score_case_with_ophtho_rubric(
                res, enriched_cases[cid], judge_model=args.judge_model
            )
            with open(fpath, "w", encoding="utf-8") as out_f:
                json.dump(res, out_f, indent=2, ensure_ascii=False)
        results.append(res)

    summary = summarize_ophtho_run(results, enriched_cases)
    out_path = args.output_json or os.path.join(args.results_dir, "ophtho_joint_evaluation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved joint SDBench + arXiv:2510.22414 evaluation report to: {out_path}")
    print(json.dumps(summary["sdbench_metrics"], indent=2))
    print(json.dumps(summary["arxiv_2510_22414_metrics"], indent=2))


if __name__ == "__main__":
    main()
