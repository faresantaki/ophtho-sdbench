# Ophthalmology SDBench: Sequential Reasoning in Ophthalmology

Public reproducibility repository accompanying **"Sequential Reasoning in Ophthalmology using Large Language Models."**

This repository releases the complete **Ophthalmology SDBench AI evaluation harness** (adapted from Microsoft's [SDBench](https://github.com/microsoft/sdbench)), including the single-agent and role-structured MAI-DxO agents, frozen ophthalmology Gatekeeper and GPT-5 Judge prompts, 5-domain ophthalmology rubric judge, 2024 CMS Medicare ophthalmology CPT costing module, batch runners, and the 100 public ophthalmology clinical vignettes (Sevgi et al., [arXiv:2510.22414](https://arxiv.org/abs/2510.22414)). Raw encounter transcripts, participant exports, and the custom clinician web platform are not included.

---

## Repository Structure

```text
.
├── ai_benchmark/                  # Ophthalmology SDBench AI harness and adaptations
│   ├── sdbench/                   # Adapted SDBench core package
│   │   └── sdbench/
│   │       ├── agents/            # single-agent (ophtho_baseline.py), MAI-DxO (mai_dxo_ophtho.py), static (full_vignette.py)
│   │       ├── costing/           # 2024 CMS Medicare ophthalmology & systemic CPT fee schedule (ophtho_costing.py)
│   │       └── prompts/           # Frozen ophthalmology Gatekeeper (v1_ophtho) and Judge (v1_ophtho_reasoning) prompts
│   ├── src/                       # Dataset construction, 5-domain rubric judge (Sevgi et al.), and recosting utilities
│   ├── runners/                   # Batch runners for single-agent, MAI-DxO, and 6-stage information/budget ladder
│   └── data/                      # Enriched 100-case ophthalmology vignette dataset
├── .env.example                   # Environment template (OPENROUTER_API_KEY)
├── LICENSE                        # MIT License with upstream SDBench attribution
└── README.md
```

---

## Quick Start

### 1. Environment Configuration
Copy `.env.example` to `.env` at the repository root and set your `OPENROUTER_API_KEY`:
```bash
cp .env.example .env
```

### 2. Install Dependencies
Install Python dependencies with [`uv`](https://docs.astral.sh/uv/) inside `ai_benchmark/sdbench/`:
```bash
cd ai_benchmark/sdbench
uv sync
```

### 3. Run the Ophthalmology Sequential Benchmark
Run unbudgeted single-agent vs adapted MAI-DxO evaluations or the 6-stage information-access and budget ladder from `ai_benchmark/sdbench/`:
```bash
uv run python ../runners/run_phase1_core3_benchmark.py --help
uv run python ../runners/run_phase2_benchmark.py --help
```

---

## License & Attribution
Released under the **MIT License** (see `LICENSE`). Adapted from Microsoft's Sequential Diagnosis Benchmark (Nori et al., *Science* 2026) and the Ophthalmology Clinical Reasoning Vignettes (Sevgi et al., arXiv:2510.22414).
