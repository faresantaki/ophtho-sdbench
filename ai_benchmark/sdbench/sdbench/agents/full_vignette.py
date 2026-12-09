"""Static Full Vignette One-Shot Agent (`full_vignette.py`).

Provides the full clinical presentation and ophthalmic examination findings upfront
in a single turn (without leaking the author's reference clinical reasoning or subspecialty header)
and skips clinical Medicare workup costing (`skip_clinical_costing = True`).
"""

from __future__ import annotations

import copy
from typing import Any

from sdbench.agents import ophtho_baseline
from sdbench.config import AgentConfig
from sdbench.gatekeeper import TestRunner
from sdbench.models import ModelCreateChatCompletion


def run(
    case_summary: str,
    test_runner: TestRunner,
    agent_llm: ModelCreateChatCompletion,
    collector: dict[str, Any],
    config: AgentConfig,
) -> str:
    """Run the static full-vignette comparator on a single case."""
    cfg = copy.copy(config)
    cfg.agent_extra_args = {**(config.agent_extra_args or {}), "mode": "full_vignette"}
    return ophtho_baseline.run(
        case_summary=case_summary,
        test_runner=test_runner,
        agent_llm=agent_llm,
        collector=collector,
        config=cfg,
    )
