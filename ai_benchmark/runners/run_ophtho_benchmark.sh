#!/usr/bin/env bash
# ==============================================================================
# Ophtho-SDBench & MAI-DxO Ophthalmology Benchmark Runner
# Adapts Microsoft SDBench (Science 2026, doi:10.1126/science.aeh7930)
# to the 100-vignette Ophthalmology Clinical Reasoning Benchmark (arXiv:2510.22414)
#
# Supported Modes (MODES env var or 3rd positional arg):
#   full_vignette, baseline, instant_answer, question_only, bedside_only,
#   budgeted_250, budgeted_500, budgeted_1000, no_budget, ensemble, or "all_modes"
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDBENCH_DIR="${SCRIPT_DIR}/sdbench"
PYTHON_BIN="${SDBENCH_DIR}/.venv/bin/python"

MODEL="${1:-openai/gpt-6-astra}"
CASE_SET="${2:-validation}"
MODE_SELECTION="${3:-all_modes}"
NUM_CASES="${4:--1}"
MAX_WORKERS="${5:-5}"
GATEKEEPER_MODEL="${6:-openai/gpt-5}"
JUDGE_MODEL="${7:-openai/gpt-5}"

# Canonical 9-Model Benchmark Panel (3 Frontier Proprietary, 3 Efficient Proprietary, 3 Frontier Open-Weight)
ALL_BENCHMARK_MODELS=(
  "openai/gpt-6-astra"
  "anthropic/claude-opus-5.5"
  "google/gemini-4-argon"
  "openai/gpt-6-luna"
  "anthropic/claude-haiku-5.5"
  "google/gemini-3.8-flash"
  "deepseek/deepseek-v4-pro-0813"
  "z-ai/glm-5.3"
  "moonshotai/kimi-k3.1-pro"
)

echo "=================================================================="
echo "Ophtho-SDBench Evaluation"
echo "  Agent Model      : ${MODEL} (default temp / native reasoning)"
echo "  Gatekeeper Model : ${GATEKEEPER_MODEL} (temperature=0.0, v1_ophtho)"
echo "  Judge Model      : ${JUDGE_MODEL} (temperature=0.0, v1_ophtho_reasoning)"
echo "  Costing Schedule : 2024 CMS Medicare (CPT 99204 = \$167.10)"
echo "  Case Set         : ${CASE_SET} (num_cases=${NUM_CASES})"
echo "  Mode Selection   : ${MODE_SELECTION}"
echo "  Max Workers      : ${MAX_WORKERS}"
echo "=================================================================="

cd "${SDBENCH_DIR}"

run_single_mode() {
  local mode_name="$1"
  if [[ "${mode_name}" == "full_vignette" || "${mode_name}" == "static_vignette" ]]; then
    echo ">>> Running Mode: full_vignette (Static Full-Vignette Comparator, No Clinical Costing)..."
    "${PYTHON_BIN}" -m sdbench.cli.harness \
      --dataset ophtho \
      --sdbench-config ophtho \
      --case-set "${CASE_SET}" \
      --num-cases "${NUM_CASES}" \
      --agent ophtho_baseline \
      --agent-arg "mode=full_vignette" \
      --no-compute-costs \
      --label "ophtho_full_vignette" \
      --model "${MODEL}" \
      --gatekeeper-model "${GATEKEEPER_MODEL}" \
      --judge-model "${JUDGE_MODEL}" \
      --max-workers "${MAX_WORKERS}"
  elif [[ "${mode_name}" == "baseline" || "${mode_name}" == "ophtho_baseline" ]]; then
    echo ">>> Running Mode: ophtho_baseline (Single-Agent Sequential Baseline)..."
    "${PYTHON_BIN}" -m sdbench.cli.harness \
      --dataset ophtho \
      --sdbench-config ophtho \
      --case-set "${CASE_SET}" \
      --num-cases "${NUM_CASES}" \
      --agent ophtho_baseline \
      --label "ophtho_baseline" \
      --model "${MODEL}" \
      --gatekeeper-model "${GATEKEEPER_MODEL}" \
      --judge-model "${JUDGE_MODEL}" \
      --max-workers "${MAX_WORKERS}"
  else
    echo ">>> Running Mode: mai_dxo_ophtho (${mode_name})..."
    "${PYTHON_BIN}" -m sdbench.cli.harness \
      --dataset ophtho \
      --sdbench-config ophtho \
      --case-set "${CASE_SET}" \
      --num-cases "${NUM_CASES}" \
      --agent mai_dxo_ophtho \
      --label "mai_dxo_${mode_name}" \
      --agent-arg "mode=${mode_name}" \
      --model "${MODEL}" \
      --gatekeeper-model "${GATEKEEPER_MODEL}" \
      --judge-model "${JUDGE_MODEL}" \
      --max-workers "${MAX_WORKERS}"
  fi
}

if [[ "${MODE_SELECTION}" == "all_modes" ]]; then
  for m in full_vignette baseline instant_answer question_only bedside_only budgeted_250 budgeted_500 budgeted_1000 no_budget ensemble; do
    run_single_mode "${m}"
  done
else
  run_single_mode "${MODE_SELECTION}"
fi

echo "Done! Results saved under ${SDBENCH_DIR}/results/"
