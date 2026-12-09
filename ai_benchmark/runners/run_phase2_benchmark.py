#!/usr/bin/env python3
"""
Phase 2 Full 100-Case Ophthalmology SDBench & MAI-DxO Runner (`run_phase2_benchmark.py`).

Executes Pillar A (Information Ladder) + Pillar B (Budgeted Pareto Curve) across all 9 Models x 100 Cases (4,500 runs total):
  1. `mai_dxo_instant_answer` (0 turns: Chief complaint only — $167.10 base visit)
  2. `mai_dxo_question_only`  (History questions `<question>` only, 0 exams/tests — $167.10 base visit)
  3. `mai_dxo_bedside_only`   (History + $0 bundled bedside ophthalmic exam only, 0 paid CPTs — $167.10 base visit)
  4. `mai_dxo_budgeted_250`   (Hard $250 total clinical budget cap = $167.10 base visit + $82.90 ancillary cap)
  5. `mai_dxo_budgeted_500`   (Hard $500 total clinical budget cap = $167.10 base visit + $332.90 ancillary cap)

Features:
  - Spawns `caffeinate -dimsu -w <pid>` automatically on macOS to prevent system/display/idle sleep.
  - Seeds Case 1 (`output_ophtho_case_1.json`) from `outputs/case_1_smoke_test/` so those 45 runs are reused.
  - Per-case atomic checkpointing (`outputs/phase2_pillars_ab/<mode>/<model_safe>/output_ophtho_case_<id>.json`).
  - Live `tqdm` progress bar with real-time Top-1 diagnostic accuracy, SDBench pass rate, and cumulative API spend.
  - Live auto-refreshing Markdown dashboard at `outputs/phase2_pillars_ab/LIVE_PROGRESS.md`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT / "sdbench")
sys.path.insert(0, str(REPO_ROOT / "sdbench"))
sys.path.insert(0, str(REPO_ROOT / "src"))

load_dotenv(REPO_ROOT.parent / ".env")
load_dotenv(REPO_ROOT / "sdbench" / ".env")

from sdbench import case_data, config as sdbench_config
from sdbench.harness import run_case
from ophtho_rubric_judge import (
    load_enriched_cases,
    score_case_with_ophtho_rubric,
    summarize_ophtho_run,
)

MODELS: list[tuple[str, str]] = [
    ("Frontier Proprietary", "openai/gpt-6-astra"),
    ("Frontier Proprietary", "anthropic/claude-opus-5.5"),
    ("Frontier Proprietary", "google/gemini-4-argon"),
    ("Efficient Proprietary", "openai/gpt-6-luna"),
    ("Efficient Proprietary", "anthropic/claude-haiku-5.5"),
    ("Efficient Proprietary", "google/gemini-3.8-flash"),
    ("Frontier Open-Weight", "deepseek/deepseek-v4-pro-0813"),
    ("Frontier Open-Weight", "z-ai/glm-5.3"),
    ("Frontier Open-Weight", "moonshotai/kimi-k3.1-pro"),
]

PHASE2_MODES: list[tuple[str, str, str, bool]] = [
    ("mai_dxo_instant_answer", "mai_dxo_ophtho", "instant_answer", True),
    ("mai_dxo_question_only", "mai_dxo_ophtho", "question_only", True),
    ("mai_dxo_bedside_only", "mai_dxo_ophtho", "bedside_only", True),
    ("mai_dxo_budgeted_250", "mai_dxo_ophtho", "budgeted_250", True),
    ("mai_dxo_budgeted_500", "mai_dxo_ophtho", "budgeted_500", True),
]

OUT_ROOT = REPO_ROOT / "outputs" / "phase2_pillars_ab"
SMOKE_ROOT = REPO_ROOT / "outputs" / "case_1_smoke_test"


def start_caffeinate() -> subprocess.Popen | None:
    """Spawn macOS `caffeinate -dimsu -w <pid>` tied to this Python process."""
    if platform.system() != "Darwin":
        return None
    try:
        proc = subprocess.Popen(
            ["caffeinate", "-dimsu", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"[CAFFEINATE] Active (PID {proc.pid}, watching Python PID {os.getpid()}) — Mac sleep disabled.")
        return proc
    except Exception as exc:
        print(f"[CAFFEINATE] Warning: could not start caffeinate: {exc}")
        return None


def seed_case1_from_smoke_test() -> int:
    """Copy verified Case 1 runs from `outputs/case_1_smoke_test/` into `outputs/phase2_pillars_ab/`."""
    seeded = 0
    for mode_label, _, _, _ in PHASE2_MODES:
        for _, model in MODELS:
            model_safe = model.replace("/", "__")
            src = SMOKE_ROOT / mode_label / model_safe / "output_ophtho_case_1.json"
            dst_dir = OUT_ROOT / mode_label / model_safe
            dst = dst_dir / "output_ophtho_case_1.json"
            if src.exists() and not dst.exists():
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                seeded += 1
    return seeded


def is_valid_cached_result(path: Path) -> dict[str, Any] | None:
    """Return loaded JSON dict if `path` is a valid completed case output, else None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        dx = str(data.get("model_diagnosis") or "").strip()
        if (
            "diagnosis_score" in data
            and "ophtho_rubric_evaluation" in data
            and dx
            and "unable to provide diagnosis" not in dx.lower()
        ):
            return data
    except Exception:
        return None
    return None


def execute_case_task(
    tier: str,
    model: str,
    mode_label: str,
    agent_name: str,
    mai_mode: str,
    compute_costs: bool,
    case_obj: dict[str, Any],
    enriched_case: dict[str, Any],
) -> tuple[str, str, str, str, dict[str, Any], bool]:
    """Run or load one `(mode, model, case_id)` evaluation with per-case retry resilience."""
    cid = str(case_obj["case_id"])
    model_safe = model.replace("/", "__")
    out_dir = OUT_ROOT / mode_label / model_safe
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"output_ophtho_case_{cid}.json"

    cached = is_valid_cached_result(out_file)
    if cached is not None:
        return (tier, model, mode_label, cid, cached, True)

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            cfg = copy.deepcopy(sdbench_config.get_sdbench_config("ophtho", "ophtho"))
            cfg.mai_dxo_mode = mai_mode
            cfg.agent_extra_args = {"mode": mai_mode}
            cfg.compute_costs = compute_costs
            cfg.compute_actual_workup_costs = compute_costs

            res = run_case(
                config=cfg,
                case=copy.deepcopy(case_obj),
                agent_name=agent_name,
                model=model,
            )
            res["case_id"] = cid
            res["model"] = model
            res["tier"] = tier
            res["mode_label"] = mode_label

            rubric_eval = score_case_with_ophtho_rubric(
                case_result=res,
                enriched_case=enriched_case,
                judge_model="openai/gpt-5",
            )
            res["ophtho_rubric_evaluation"] = rubric_eval
            res["elapsed_seconds"] = round(time.time() - t0, 2)

            tmp_file = out_dir / f".tmp_output_ophtho_case_{cid}.json"
            tmp_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            tmp_file.replace(out_file)
            return (tier, model, mode_label, cid, res, False)
        except Exception as exc:
            last_err = exc
            wait_s = 10.0 * attempt
            time.sleep(wait_s)

    raise RuntimeError(f"Failed {mode_label} | {model} | case_{cid} after 3 attempts: {last_err}")


def write_live_dashboard(
    completed_records: dict[tuple[str, str, str], dict[str, Any]],
    total_tasks: int,
    start_time: float,
) -> None:
    """Write live Markdown dashboard (`LIVE_PROGRESS.md`) and JSON summary."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_done = len(completed_records)
    pct = 100.0 * n_done / max(1, total_tasks)
    elapsed_min = (time.time() - start_time) / 60.0

    by_mm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total_api_usd = 0.0
    for (mode_label, model, _), res in completed_records.items():
        by_mm[(mode_label, model)].append(res)
        api_tot = res.get("api_compute_cost", {}).get("total_benchmark", {}).get("cost_usd", 0.0)
        total_api_usd += float(api_tot) + 0.004

    lines = [
        "# Ophtho-SDBench Phase 2 (Pillar A + Pillar B) Live Progress Dashboard",
        "",
        f"- **Last Updated**: `{now_str}`",
        f"- **Overall Progress**: **{n_done} / {total_tasks} ({pct:.1f}%)**",
        f"- **Elapsed Time**: `{elapsed_min:.1f} min` | **Cumulative Phase 2 API Spend**: `\\${total_api_usd:.2f}`",
        f"- **Sleep Prevention**: `caffeinate -dimsu` active",
        "",
        "## Live Model × Mode Table (Top-1 Diagnostic Accuracy & Clinical Cost)",
        "",
        "| Tier | Model | Mode | Completed | Top-1 Diagnostic Accuracy | SDBench Pass (`>=4`) | Mean Clinical Cost | API Cost |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode_label, _, _, _ in PHASE2_MODES:
        for tier, model in MODELS:
            items = by_mm.get((mode_label, model), [])
            cnt = len(items)
            if cnt == 0:
                lines.append(
                    f"| {tier} | `{model}` | `{mode_label}` | `0/100` | — | — | — | `\\$0.00` |"
                )
                continue
            pass_pct = 100.0 * sum(1 for x in items if x.get("correct")) / cnt
            top1_pct = (
                100.0
                * sum(
                    1
                    for x in items
                    if x.get("ophtho_rubric_evaluation", {}).get("top1_correct")
                )
                / cnt
            )
            clin_vals = [
                float(
                    x.get("cost_analysis_ophtho_cpt", {})
                    .get("totals", {})
                    .get("total_with_visits", 167.10)
                )
                for x in items
            ]
            clin_str = f"`\\${sum(clin_vals)/len(clin_vals):.2f}`"
            api_sum = sum(
                float(
                    x.get("api_compute_cost", {})
                    .get("total_benchmark", {})
                    .get("cost_usd", 0.0)
                )
                + 0.004
                for x in items
            )
            lines.append(
                f"| {tier} | `{model}` | `{mode_label}` | **`{cnt}/100`** | **`{top1_pct:.1f}%`** | `{pass_pct:.1f}%` | {clin_str} | `\\${api_sum:.2f}` |"
            )

    dashboard_path = OUT_ROOT / "LIVE_PROGRESS.md"
    tmp_md = OUT_ROOT / ".tmp_LIVE_PROGRESS.md"
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_md.replace(dashboard_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 (5 Modes x 9 Models x 100 Cases)")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent worker threads (default: 12)")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    caff_proc = start_caffeinate()

    seeded = seed_case1_from_smoke_test()
    if seeded > 0:
        print(f"[SEED] Copied {seeded} verified Case 1 runs from outputs/case_1_smoke_test/ into outputs/phase2_pillars_ab/.")

    cases = case_data.get_case_set("ophtho", "all")
    cases_sorted = sorted(cases, key=lambda c: int(c["case_id"]))
    enriched_cases = load_enriched_cases()

    completed_records: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending_by_mode: dict[str, list[tuple[str, str, str, str, str, bool, dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    total_tasks = len(PHASE2_MODES) * len(MODELS) * len(cases_sorted)
    for mode_label, agent_name, mai_mode, compute_costs in PHASE2_MODES:
        for c in cases_sorted:
            cid = str(c["case_id"])
            enc = enriched_cases[cid]
            for tier, model in MODELS:
                model_safe = model.replace("/", "__")
                out_file = OUT_ROOT / mode_label / model_safe / f"output_ophtho_case_{cid}.json"
                cached = is_valid_cached_result(out_file)
                if cached is not None:
                    completed_records[(mode_label, model, cid)] = cached
                else:
                    pending_by_mode[mode_label].append(
                        (tier, model, mode_label, agent_name, mai_mode, compute_costs, c, enc)
                    )

    start_time = time.time()
    write_live_dashboard(completed_records, total_tasks, start_time)

    initial_done = len(completed_records)
    print(
        f"[START] Phase 2 Benchmark: {initial_done}/{total_tasks} already cached, "
        f"{total_tasks - initial_done} remaining (workers={args.workers})."
    )

    lock = threading.Lock()
    pbar = tqdm(
        total=total_tasks,
        initial=initial_done,
        desc="Phase 2 (5 Modes x 9 Models)",
        unit="run",
        ncols=130,
        mininterval=2.0,
        smoothing=0.05,
    )

    try:
        for mode_label, _, _, _ in PHASE2_MODES:
            mode_tasks = pending_by_mode[mode_label]
            if not mode_tasks:
                tqdm.write(f"[MODE COMPLETE] {mode_label}: all 900/900 runs already cached.")
                continue

            tqdm.write(f"\n>>> Running mode '{mode_label}' ({len(mode_tasks)} pending runs)...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(execute_case_task, *task_args)
                    for task_args in mode_tasks
                ]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        tier, model, m_label, cid, res, was_cached = fut.result()
                        with lock:
                            completed_records[(m_label, model, cid)] = res
                            pbar.update(1)
                            n_done = len(completed_records)
                            top1_cnt = sum(
                                1
                                for x in completed_records.values()
                                if x.get("ophtho_rubric_evaluation", {}).get("top1_correct")
                            )
                            api_sum = sum(
                                float(
                                    x.get("api_compute_cost", {})
                                    .get("total_benchmark", {})
                                    .get("cost_usd", 0.0)
                                )
                                + 0.004
                                for x in completed_records.values()
                            )
                            short_mod = model.split("/")[-1]
                            pbar.set_postfix_str(
                                f"{m_label} | Top1={100*top1_cnt/n_done:.1f}% | API=${api_sum:.2f} | {short_mod}#c{cid}"
                            )
                            if n_done % 5 == 0 or n_done == total_tasks:
                                write_live_dashboard(completed_records, total_tasks, start_time)
                            if n_done % 10 == 0 or n_done == total_tasks:
                                elapsed_m = (time.time() - start_time) / 60.0
                                tqdm.write(
                                    f"[PROGRESS {n_done}/{total_tasks} ({100*n_done/total_tasks:.1f}%)] "
                                    f"Mode={m_label} | Top1={100*top1_cnt/n_done:.1f}% | "
                                    f"API=${api_sum:.2f} | Elapsed={elapsed_m:.1f}m | Latest={short_mod}#case_{cid}"
                                )
                    except Exception as exc:
                        tqdm.write(f"[ERROR] Task failed: {exc}")
            write_live_dashboard(completed_records, total_tasks, start_time)
            tqdm.write(f"[MODE DONE] Completed '{mode_label}'.")

        full_summary: dict[str, Any] = {}
        for mode_label, _, _, _ in PHASE2_MODES:
            full_summary[mode_label] = {}
            for tier, model in MODELS:
                items = [
                    r
                    for (m_lbl, mod, _), r in completed_records.items()
                    if m_lbl == mode_label and mod == model
                ]
                if items:
                    full_summary[mode_label][model] = summarize_ophtho_run(items, enriched_cases)
        summary_file = OUT_ROOT / "phase2_full_summary.json"
        summary_file.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
        tqdm.write(f"[SUMMARY SAVED] {summary_file}")
    finally:
        pbar.close()
        write_live_dashboard(completed_records, total_tasks, start_time)
        if caff_proc is not None:
            caff_proc.terminate()


if __name__ == "__main__":
    main()
