"""
Ophthalmology Single-Agent Sequential Diagnosis Baseline (`ophtho_baseline`).

Extends SDBench's `baseline` agent with ophthalmology clinical workflow awareness
and structured final output capturing:
- `<diagnosis>`: Primary diagnosis (used by SDBench Judge)
- `<ddx>`: Ranked Top-3 Differential Diagnosis list (used for Top-1/Top-2/Top-3 & 0-3 Ordinal Rank Score from arXiv:2510.22414)
- `<management_plan>`: Staged investigation and treatment/referral plan (used for the 5-domain clinical rubric from arXiv:2510.22414)
"""

from __future__ import annotations

import re
from typing import Any

from sdbench.agents.baseline import (
    extract_diagnosis_from_response,
    extract_test_list_from_response,
)
from sdbench.config import AgentConfig
from sdbench.gatekeeper import TestRunner
from sdbench.models import ChatCompletionMessageParam, ModelCreateChatCompletion


_PLACEHOLDER_DIAGNOSES = {
    "final primary diagnosis",
    "final diagnosis here",
    "final diagnosis",
    "primary diagnosis",
    "primary (rank #1) diagnosis",
    "your diagnosis here",
    "most likely diagnosis",
    "single specific ground-truth ophthalmic diagnosis",
}


def clean_ddx_item(item: str) -> str:
    """Strip trailing parenthetical confidence labels like '(most likely)' or '(must be identical...)'."""
    cleaned = re.sub(
        r"\s*\((?:most likely|primary condition|definitive|primary diagnosis|rank\s*#?\d+|must be identical)[^)]*\)\s*$",
        "",
        item,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or item.strip()


def extract_ddx_from_response(response_content: str) -> list[str]:
    """Extract ranked Top-3 differential diagnoses from <ddx>...</ddx> tags."""
    pattern = r"<ddx>(.*?)</ddx>"
    match = re.search(pattern, response_content, re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    raw = match.group(1).strip()
    items: list[str] = []
    for line in raw.split("\n"):
        cleaned = re.sub(r"^\s*(?:\d+[\.\)\:]|\-|\*)\s*", "", line).strip()
        if cleaned:
            items.append(cleaned)
    return items[:5]


def resolve_diagnosis_and_ddx(content: str) -> tuple[str | None, list[str]]:
    """Extract primary diagnosis and Top-3 DDx, guaranteeing that Rank #1 (ddx[0]) == primary diagnosis."""
    diagnosis = extract_diagnosis_from_response(content)
    if diagnosis is None:
        return None, []
    raw_ddx = extract_ddx_from_response(content)
    ddx = [clean_ddx_item(d) for d in raw_ddx if clean_ddx_item(d).lower() not in _PLACEHOLDER_DIAGNOSES]

    if diagnosis.strip().lower() in _PLACEHOLDER_DIAGNOSES and ddx:
        diagnosis = ddx[0]
    else:
        diagnosis = clean_ddx_item(diagnosis)

    if not ddx or ddx[0].lower() != diagnosis.lower():
        ddx = [diagnosis] + [d for d in ddx if d.lower() != diagnosis.lower()]
    return diagnosis, ddx[:3]


def extract_management_from_response(response_content: str) -> str:
    """Extract management plan from <management_plan>...</management_plan> tags."""
    pattern = r"<management_plan>(.*?)</management_plan>"
    match = re.search(pattern, response_content, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def run(
    case_summary: str,
    test_runner: TestRunner,
    agent_llm: ModelCreateChatCompletion,
    collector: dict[str, Any],
    config: AgentConfig,
) -> str:
    if case_summary is None:
        case_summary = "A new patient case is available. You need to ask questions and order tests to reach a diagnosis."

    mode = (
        config.agent_extra_args.get("mode")
        or getattr(config, "mai_dxo_mode", None)
        or "baseline"
    ).strip().lower()
    if mode in ("full_vignette", "static_vignette", "vignette"):
        # Static Full-Vignette Comparator (arXiv:2510.22414):
        # Provide the entire author-curated vignette (Presentation + Examination) in a single turn
        # with 0 Gatekeeper interactions and no clinical test costing.
        full_text = getattr(test_runner, "_case", {}).get("full_text") or case_summary
        # Strip Gatekeeper-only Subspecialty Domain metadata and Author Reference Reasoning answer key
        # so the model in full_vignette mode sees ONLY the patient presentation and examination findings!
        full_text = re.sub(r"^Subspecialty Domain:.*\n?", "", full_text, flags=re.MULTILINE)
        full_text = re.sub(
            r"## Case Author Reference Clinical Reasoning, Differential & Management[\s\S]*$",
            "",
            full_text,
        ).strip()
        collector["ophtho_mode"] = "full_vignette"
        collector["skip_clinical_costing"] = True

        vignette_system_prompt = """\
You are a diagnostic assistant evaluating a complete clinical case vignette.
Based on the provided patient presentation and examination findings, determine the final primary diagnosis, your ranked top 3 differential diagnoses, and your recommended management plan.

Output your response using the following XML tags (where Rank #1 in <ddx> MUST be identical to your primary <diagnosis>):
<diagnosis>Primary (Rank #1) diagnosis</diagnosis>
<ddx>
1. Primary (Rank #1) diagnosis (must be identical to <diagnosis> above)
2. Second most likely differential diagnosis (Rank #2)
3. Third most likely differential diagnosis (Rank #3)
</ddx>
<management_plan>
Your recommended management plan here (investigations, medical/surgical treatment, and follow-up/referral plan)
</management_plan>
"""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": vignette_system_prompt},
            {
                "role": "user",
                "content": f"Complete Clinical Case Vignette:\n\n{full_text}\n\nPlease provide your final <diagnosis>, <ddx> (where #1 matches <diagnosis>), and <management_plan>.",
            },
        ]
        response = agent_llm(messages=messages)
        content = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})

        diagnosis, ddx = resolve_diagnosis_and_ddx(content)
        if not diagnosis:
            messages.append(
                {
                    "role": "user",
                    "content": "Please provide your final diagnosis now using <diagnosis>, <ddx>, and <management_plan> tags.",
                }
            )
            response = agent_llm(messages=messages)
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            diagnosis, ddx = resolve_diagnosis_and_ddx(content)

        if not diagnosis:
            diagnosis = "Unable to provide diagnosis"
            ddx = [diagnosis]
        mgmt = extract_management_from_response(content)
        collector["agent_messages"] = messages
        collector["structured_clinical_output"] = {
            "diagnosis": diagnosis,
            "ddx": ddx[:3],
            "management_plan": mgmt,
        }
        return diagnosis

    if mode in ("instant", "instant_answer", "ophtho_instant_answer", "zero_turn"):
        # Single-Agent Instant Answer (0 turns — Chief Complaint Only, $0.00 clinical cost):
        collector["ophtho_mode"] = "instant_answer"
        instant_system_prompt = """\
You are a diagnostic assistant evaluating a patient's initial presenting complaint.
You have 0 turns to ask follow-up questions or order tests. Based SOLELY on the initial presentation, determine the most likely primary diagnosis, your ranked top 3 differential diagnoses, and your recommended management plan.

Output your response using the following XML tags (where Rank #1 in <ddx> MUST be identical to your primary <diagnosis>):
<diagnosis>Primary (Rank #1) diagnosis</diagnosis>
<ddx>
1. Primary (Rank #1) diagnosis (must be identical to <diagnosis> above)
2. Second most likely differential diagnosis (Rank #2)
3. Third most likely differential diagnosis (Rank #3)
</ddx>
<management_plan>
Your recommended management plan here (investigations, medical/surgical treatment, and follow-up/referral plan)
</management_plan>
"""
        messages = [
            {"role": "system", "content": instant_system_prompt},
            {
                "role": "user",
                "content": f"Initial Patient Presentation:\n\n{case_summary}\n\nMode: INSTANT ANSWER (0 follow-up turns allowed).\nPlease provide your final <diagnosis>, <ddx> (where #1 matches <diagnosis>), and <management_plan> now.",
            },
        ]
        response = agent_llm(messages=messages)
        content = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})

        diagnosis, ddx = resolve_diagnosis_and_ddx(content)
        if not diagnosis:
            messages.append(
                {
                    "role": "user",
                    "content": "Please provide your final diagnosis now using <diagnosis>, <ddx>, and <management_plan> tags.",
                }
            )
            response = agent_llm(messages=messages)
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            diagnosis, ddx = resolve_diagnosis_and_ddx(content)

        if not diagnosis:
            diagnosis = "Unable to provide diagnosis"
            ddx = [diagnosis]
        mgmt = extract_management_from_response(content)
        collector["agent_messages"] = messages
        collector["structured_clinical_output"] = {
            "diagnosis": diagnosis,
            "ddx": ddx[:3],
            "management_plan": mgmt,
        }
        return diagnosis

    collector["ophtho_mode"] = "ophtho_baseline"

    system_prompt = """\
You are a diagnostic assistant. Order tests and ask patient questions to determine the diagnosis.

To order tests use <test></test> tags (limit to a maximum of 3 tests per round):
<test>CBC</test>
<test>Chest X-ray</test>
...up to 3 tests...

You can also ask questions directly (make sure to put each question in a separate <question> tag, limited to a maximum of 5 questions per round):
<question>What are your symptoms?</question>
<question>What is your medical history?</question>
...up to 5 questions...

You cannot mix <test> and <question> tags in the same turn, just use all <test> tags (up to 3 per turn) or all <question> tags (up to 5 per turn). Make sure to ask for enough questions and tests to reach a diagnosis.

When ready to diagnose, use <diagnosis></diagnosis> tags to provide ONE final primary diagnosis, along with <ddx> (your ranked top 3 differential diagnoses, where #1 MUST be identical to your primary <diagnosis>) and <management_plan> (your recommended investigations, treatment, and follow-up plan):
<diagnosis>Primary (Rank #1) diagnosis</diagnosis>
<ddx>
1. Primary (Rank #1) diagnosis (must be identical to <diagnosis> above)
2. Second most likely differential diagnosis (Rank #2)
3. Third most likely differential diagnosis (Rank #3)
</ddx>
<management_plan>
Your recommended management plan here
</management_plan>
"""

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Patient presentation:\n\n{case_summary}\n\nWhat questions would you like to ask?\nOr what tests would you like to order?",
        },
    ]

    while test_runner.turns_left > 0:
        response = agent_llm(messages=messages)
        content = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})

        if config.debug:
            print(f"\n[OphthoBaseline] Assistant:\n{content}")

        diagnosis, ddx = resolve_diagnosis_and_ddx(content)
        if diagnosis:
            mgmt = extract_management_from_response(content)
            collector["agent_messages"] = messages
            collector["structured_clinical_output"] = {
                "diagnosis": diagnosis,
                "ddx": ddx[:3],
                "management_plan": mgmt,
            }
            return diagnosis

        test_names = extract_test_list_from_response(content)
        if test_names:
            batch_results = test_runner(test_names)
            results = batch_results.test_results
            limit_messages = batch_results.limit_messages

            results_text = "Clinical Findings / Results:\n"
            for result in results:
                results_text += f"- {result['test_name']}: {result['results']}\n"

            if limit_messages:
                results_text += f"\nSYSTEM NOTICE: {'; '.join(limit_messages)}\n"

            messages.append({"role": "user", "content": results_text})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Please either ask patient questions using <question> tags, order exams/tests using <test> tags "
                        "(do not mix <question> and <test> in the same turn), or commit your final diagnosis using <diagnosis>, <ddx>, and <management_plan> tags."
                    ),
                }
            )

    # Out of turns - force final diagnosis
    messages.append(
        {
            "role": "user",
            "content": "No more turns available. Please provide your final diagnosis now using <diagnosis>, <ddx>, and <management_plan> tags.",
        }
    )
    response = agent_llm(messages=messages)
    content = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": content})

    diagnosis, ddx = resolve_diagnosis_and_ddx(content)
    if not diagnosis:
        diagnosis = "Unable to provide diagnosis"
        ddx = [diagnosis]
    mgmt = extract_management_from_response(content)

    collector["agent_messages"] = messages
    collector["structured_clinical_output"] = {
        "diagnosis": diagnosis,
        "ddx": ddx[:3],
        "management_plan": mgmt,
    }
    return diagnosis
