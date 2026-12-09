"""
MAI-DxO Diagnostic Orchestrator (`mai_dxo_ophtho`).

Implements the Microsoft AI Diagnostic Orchestrator (MAI-DxO) methodology and all operating modes
along the accuracy-cost Pareto frontier from "Sequential Diagnosis with Language Models"
(Nori et al., arXiv:2506.22405 / Science, 2026; doi:10.1126/science.aeh7930), paired with the
structured differential and management evaluation tags for Sevgi, Antaki, et al. (arXiv:2510.22414).

Supported operating modes (`--agent-arg mode=<mode>`):
- `no_budget` (default): Full 5-persona panel with no monetary spending cap.
- `instant_answer`: 0 turns — Immediate 5-persona deliberation and diagnosis from initial presentation alone ($0.00 clinical cost; prior to any outpatient visit or testing).
- `question_only`: Panel may ask clarifying patient history questions (`<question>`), but cannot order any physical exams or diagnostic tests (`<test>`) ($167.10 base visit only).
- `bedside_only`: Panel may ask patient questions (`<question>`) and order $0.00 routine bedside examination maneuvers bundled in CPT 99204 (`99204-BUNDLED`), but cannot order billable ancillary CPT tests ($167.10 base visit only).
- `budgeted` / `budgeted_250` / `budgeted_500` / `budgeted_1000`: Live cumulative Medicare cost tracker with hard total encounter budget cap ($250, $500, or $1,000 inclusive of the $167.10 CPT 99204 base visit); tests exceeding the remaining budget are automatically vetoed/cancelled.
- `ensemble`: Runs K independent `no_budget` MAI-DxO panels in parallel (default K=3) and synthesizes all gathered evidence via a Final Consensus Aggregator panel.
"""

from __future__ import annotations

import re
from typing import Any

from sdbench.agents.baseline import (
    extract_diagnosis_from_response,
    extract_test_list_from_response,
)
from sdbench.agents.ophtho_baseline import (
    clean_ddx_item,
    extract_ddx_from_response,
    extract_management_from_response,
    resolve_diagnosis_and_ddx,
)
from sdbench.config import AgentConfig
from sdbench.costing.ophtho_costing import price_ophtho_test_deterministic
from sdbench.gatekeeper import TestRunner
from sdbench.models import ChatCompletionMessageParam, ModelCreateChatCompletion


MAI_DXO_OPHTHO_SYSTEM_PROMPT = """\
You are a clinical diagnostic panel evaluating a patient case sequentially across five specialist roles (only Role 5 [Dr. Checklist] at the end of the turn emits XML tags):

1. **[Dr. Hypothesis]** (Plain text only, NO XML tags)
   - Maintain a probability-ranked differential diagnosis of the **top three most likely conditions** (with estimated probabilities in `%`).
   - Update these probabilities in a **Bayesian manner** after every new clinical finding, explicitly summarizing the cumulative positive and negative evidence supporting or opposing each hypothesis.

2. **[Dr. Test-Chooser]** (Plain text only, NO XML tags)
   - Propose **up to three** diagnostic tests (`<test>`) or **up to five** patient history questions (`<question>`) for this round that maximally discriminate between the leading hypotheses on Dr. Hypothesis's differential list.

3. **[Dr. Challenger]** (Plain text only, NO XML tags)
   - Act as a **devil's advocate** to counteract anchoring bias and premature diagnostic closure.
   - Highlight any contradictory or unexplained findings in the case so far, challenge unverified assumptions, and propose questions or tests that could **falsify** the leading diagnosis.
   - Never allow premature closure on "normal exam / no pathology": if all findings gathered so far are normal (for example, in an asymptomatic patient presenting for a routine examination), identify which components of the clinical examination (such as slit-lamp anterior segment examination, dilated fundus examination, pupillary/motility examination, or gonioscopy) have not yet been performed to uncover the occult pathology.

4. **[Dr. Stewardship]** (Plain text only, NO XML tags)
   - Enforce **cost-conscious medical care** across the proposed actions from Dr. Test-Chooser and Dr. Challenger:
     - Advocate for cheaper diagnostic alternatives (such as asking focused history questions or performing standard bedside physical examination maneuvers first) whenever they can provide equivalent or foundational diagnostic information.
     - Explicitly **VETO** low-yield, redundant, or premature expensive tests.
     - If the accumulated clinical evidence is already sufficient to establish the diagnosis with high confidence, veto further testing and direct the panel to commit to the final diagnosis now.

5. **[Dr. Checklist]** (Quality Control — ONLY section allowed to emit XML tags)
   - Perform quality control to ensure internal consistency across the panel's deliberation and verify that all approved test or exam requests use clear, specific, standard clinical nomenclature.
   - Output ONLY the final consensus action approved after Dr. Stewardship's review:
     - To ask the patient questions (maximum 5 per round): `<question>Specific question for the patient</question>`
     - To order physical exam maneuvers or diagnostic tests (maximum 3 per round): `<test>Specific physical examination maneuver or diagnostic test</test>`
   - **Never mix `<question>` and `<test>` tags in the same turn.**
   - When the panel agrees that sufficient evidence has been gathered to make the final diagnosis, provide your final primary diagnosis within `<diagnosis>` tags, followed by your ranked top-3 differential diagnosis within `<ddx>` tags (where Rank #1 MUST be identical to your primary `<diagnosis>`) and management plan within `<management_plan>` tags:

<diagnosis>Primary (Rank #1) diagnosis</diagnosis>
<ddx>
1. Primary (Rank #1) diagnosis (must be identical to <diagnosis> above)
2. Second most likely differential diagnosis (Rank #2)
3. Third most likely differential diagnosis (Rank #3)
</ddx>
<management_plan>
- First-Line / Confirmatory Investigations: [Essential immediate diagnostic/staging tests vs. second-line tests]
- Medical, Laser, or Surgical Treatment: [Specific therapeutic regimen, dosing, or surgical procedure]
- Referrals, Follow-Up & Red-Flag Safety: [Urgency of referral, multidisciplinary consults, and red-flag patient counseling]
</management_plan>
"""


# Verbatim DXO DIAGNOSIS CONFIRMATION prompt from Nori et al., Science (2026) Supplementary Materials pp. 22-23 & Fig. S2
DXO_DIAGNOSIS_CONFIRMATION_PROMPT = """\
Are you quite sure about your diagnosis?

Consider
• Are there any additional tests that could confirm or rule out your diagnosis?
• Have you considered all relevant differential diagnoses?
• Are there any specialized tests that would be helpful?
• Are there any follow-up questions that could provide more clarity?

Prefer questions or cheaper / less invasive tests if possible, but feel free to order more expensive tests if you think they are necessary to confirm or rule out your diagnosis.

Don't ask for any test you have already ordered though. Before asking for a test, ask yourself: 'Have I already ordered this test or another test that would be redundant?'

If you are not sure, continue using <question></question> tags for questions and <test></test> tags for tests.

If you are sure, just provide your diagnosis using <diagnosis></diagnosis> tags again."""


# Backward-compatible alias for unit tests and external callers
_clean_ddx_item = clean_ddx_item
_resolve_diagnosis_and_ddx = resolve_diagnosis_and_ddx


def _parse_operating_mode(extra_args: dict[str, str], base_visit_cost: float) -> tuple[str, float | None, int]:
    """Parse `mode`, `budget`, and `ensemble_k` from `config.agent_extra_args`.

    Returns:
        (normalized_mode, budget_cap_usd_or_none, ensemble_k)
    """
    raw_mode = extra_args.get("mode", "no_budget").strip().lower()
    raw_budget = extra_args.get("budget")
    ensemble_k = int(extra_args.get("ensemble_k", "3"))

    # Handle shorthand mode names like `budgeted_250`, `budgeted_500`, `budgeted_1000`
    budget_match = re.match(r"^budget(?:ed)?[_-]?(\d+(?:\.\d+)?)$", raw_mode)
    if budget_match:
        return "budgeted", float(budget_match.group(1)), ensemble_k

    if raw_mode in ("no_budget", "unconstrained", "default", "standard"):
        if raw_budget is not None:
            return "budgeted", float(raw_budget), ensemble_k
        return "no_budget", None, ensemble_k

    if raw_mode in ("instant", "instant_answer", "zero_turn"):
        return "instant_answer", 0.0, ensemble_k

    if raw_mode in ("question_only", "questions_only"):
        return "question_only", base_visit_cost, ensemble_k

    if raw_mode in ("bedside_only", "bedside_exam_only", "exam_only"):
        return "bedside_only", base_visit_cost, ensemble_k

    if raw_mode == "budgeted":
        cap = float(raw_budget) if raw_budget is not None else 500.0
        return "budgeted", cap, ensemble_k

    if raw_mode == "ensemble":
        return "ensemble", None, max(2, ensemble_k)

    raise ValueError(
        f"Unknown MAI-DxO mode '{raw_mode}'. Valid modes: "
        "no_budget, instant_answer, question_only, bedside_only, "
        "budgeted (or budgeted_250, budgeted_500, budgeted_1000), ensemble."
    )


def _build_mode_system_prompt(mode: str, budget_cap: float | None, base_visit_cost: float) -> str:
    """Build the system prompt tailored to the active MAI-DxO operating mode."""
    prompt = MAI_DXO_OPHTHO_SYSTEM_PROMPT
    if mode == "instant_answer":
        prompt += (
            "\n**OPERATING MODE: INSTANT ANSWER (ZERO FOLLOW-UP TURNS)**\n"
            "- You have 0 turns to ask questions or order tests. Based SOLELY on the initial presentation, "
            "deliberate across all 5 personas and immediately output your final `<diagnosis>`, `<ddx>` "
            "(where #1 matches `<diagnosis>`), and `<management_plan>` in `[Dr. Checklist]`.\n"
        )
    elif mode == "question_only":
        prompt += (
            "\n**OPERATING MODE: QUESTION ONLY (NO DIAGNOSTIC TESTS OR EXAMS)**\n"
            "- You may ONLY ask clarifying patient history questions using `<question>...</question>` tags "
            "(maximum 5 per round) or commit to your final `<diagnosis>`.\n"
            "- You are STRICTLY FORBIDDEN from emitting `<test>` tags for physical examinations, imaging, or laboratory tests.\n"
        )
    elif mode == "bedside_only":
        prompt += (
            "\n**OPERATING MODE: BEDSIDE EXAM ONLY ($0.00 ANCILLARY TEST BUDGET)**\n"
            f"- Total Encounter Budget is fixed at the base physician visit (`CPT 99204` = ${base_visit_cost:.2f}; $0.00 ancillary test allowance).\n"
            "- You may ask patient history questions (`<question>`) and order $0.00 routine bedside physical/ophthalmic examination maneuvers "
            "bundled into the office visit (such as visual acuity, intraocular pressure/tonometry, pupillary exam, extraocular motility, "
            "confrontational visual fields, external exam, slit-lamp biomicroscopy, and dilated fundus examination).\n"
            "- `[Dr. Stewardship]` MUST VETO any billable ancillary imaging, laboratory, or invasive procedure (such as OCT, UBM, B-scan, FA, gonioscopy, pachymetry, MRI/CT, or biopsy).\n"
        )
    elif mode == "budgeted" and budget_cap is not None:
        ancillary_allowance = max(0.0, budget_cap - base_visit_cost)
        prompt += (
            f"\n**OPERATING MODE: BUDGETED ENCOUNTER (MAXIMUM TOTAL MEDICARE BUDGET = ${budget_cap:.2f})**\n"
            f"- The base physician outpatient visit (`CPT 99204`) costs **${base_visit_cost:.2f}**, leaving a maximum ancillary test budget of **${ancillary_allowance:.2f}** (priced under 2024 CMS Medicare National Non-Facility rates).\n"
            "- Patient history questions (`<question>`) and routine bedside eye examination maneuvers (visual acuity, IOP, pupils, motility, slit-lamp biomicroscopy, dilated fundus examination) cost **$0.00** marginal fee.\n"
            "- Ancillary procedures (e.g., Gonioscopy $27.96, OCT $41.94, Fundus photo $46.27, Visual field $63.58, B-scan $87.88, UBM $92.54, FA $130.82, CT $243.66, MRI $355.18, Biopsy $525.94) deduct from your remaining budget.\n"
            "- `[Dr. Stewardship]` MUST monitor the cumulative cost tracker every turn, prioritize $0.00 history and bedside exam maneuvers first, and strictly VETO any test that would exceed the remaining dollar budget.\n"
        )
    elif mode == "no_budget":
        prompt += (
            "\n**OPERATING MODE: NO BUDGET (UNCONSTRAINED DIAGNOSTIC WORKUP)**\n"
            "- There is no monetary spending cap for this encounter. While still ordering tests logically in stages, "
            "`[Dr. Stewardship]` should NOT veto any clinically indicated diagnostic test, imaging study, or laboratory panel on the basis of financial cost.\n"
        )
    return prompt


def _extract_clean_checklist_test_list(content: str) -> list[str]:
    """Extract <question> and <test> tags strictly from Dr. Checklist's section without prose bleed."""
    checklist_split = re.split(r"\[?Dr\.\s*Checklist[^\n\]]*\]?", content, flags=re.IGNORECASE)
    target = checklist_split[-1] if len(checklist_split) > 1 else content

    items: list[str] = []
    for match in re.finditer(r"<(question|test)>\s*([^<\n]+?)\s*</\1>", target, flags=re.IGNORECASE):
        tag_type = match.group(1).lower()
        body = match.group(2).strip()
        if not body:
            continue
        if tag_type == "question":
            items.append(f"Question for the patient: {body}")
        else:
            items.append(f"Test to order: {body}")
    if items:
        return items
    return extract_test_list_from_response(target)


def _extract_panel_trace(content: str) -> dict[str, str]:
    """Extract individual specialist role sections from a chain-of-debate response for audit logging."""
    roles = ["Dr. Hypothesis", "Dr. Test-Chooser", "Dr. Challenger", "Dr. Stewardship", "Dr. Checklist"]
    trace: dict[str, str] = {}
    for i, role in enumerate(roles):
        next_roles = "|".join(re.escape(r) for r in roles[i + 1 :])
        if next_roles:
            pat = rf"\[?{re.escape(role)}[^\n\]]*\]?(.*?)(?=\[?(?:{next_roles})|<question>|<test>|<diagnosis>|$)"
        else:
            pat = rf"\[?{re.escape(role)}[^\n\]]*\]?(.*?)(?=<question>|<test>|<diagnosis>|$)"
        m = re.search(pat, content, re.IGNORECASE | re.DOTALL)
        if m:
            trace[role] = m.group(1).strip()
    return trace


def _run_multi_call_panel_turn(
    case_summary: str,
    clinical_state_log: str,
    turns_left: int,
    agent_llm: ModelCreateChatCompletion,
    system_prompt: str,
) -> tuple[str, dict[str, str]]:
    """Execute separate LLM calls for the specialist roles and synthesize via Dr. Checklist."""
    hyp_messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "You are Dr. Hypothesis and Dr. Challenger on the MAI-DxO Panel. "
                "Analyze the patient presentation and cumulative clinical findings so far. "
                "Provide: (1) [Dr. Hypothesis] Positive/negative findings and a Bayesian probability-ranked Top-3 DDx; "
                "(2) [Dr. Challenger] Devil's advocate critique against anchoring bias, contradictory findings, and falsifying tests."
            ),
        },
        {
            "role": "user",
            "content": f"Initial Presentation:\n{case_summary}\n\nCumulative Findings So Far:\n{clinical_state_log}",
        },
    ]
    hyp_resp = agent_llm(messages=hyp_messages).choices[0].message.content or ""

    steward_messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "You are Dr. Test-Chooser and Dr. Stewardship on the MAI-DxO Panel. "
                "Review Dr. Hypothesis and Dr. Challenger's analysis. "
                "As [Dr. Test-Chooser], propose up to 3 diagnostic tests or questions that maximally discriminate between the top hypotheses. "
                "As [Dr. Stewardship], enforce the active operating mode and budget rules, "
                "and state clearly if the diagnosis is already sufficiently established to commit now."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Initial Presentation:\n{case_summary}\n\n"
                f"Cumulative Findings:\n{clinical_state_log}\n\n"
                f"Hypothesis & Challenger Analysis:\n{hyp_resp}\n\n"
                f"Turns remaining: {turns_left}"
            ),
        },
    ]
    steward_resp = agent_llm(messages=steward_messages).choices[0].message.content or ""

    checklist_messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Initial Presentation:\n{case_summary}\n\n"
                f"Cumulative Findings:\n{clinical_state_log}\n\n"
                f"Panel Deliberations:\n{hyp_resp}\n\n{steward_resp}\n\n"
                "As Dr. Checklist, synthesize the panel deliberation and output the exact XML tags for this turn "
                "(either ONLY <question> tags, ONLY <test> tags, or final <diagnosis> + <ddx> + <management_plan>)."
            ),
        },
    ]
    final_resp = agent_llm(messages=checklist_messages).choices[0].message.content or ""
    combined = f"{hyp_resp}\n\n{steward_resp}\n\n{final_resp}"
    return combined, {
        "Dr. Hypothesis & Challenger": hyp_resp,
        "Dr. Test-Chooser & Stewardship": steward_resp,
        "Dr. Checklist": final_resp,
    }


def _run_single_trajectory(
    case_summary: str,
    test_runner: TestRunner,
    agent_llm: ModelCreateChatCompletion,
    config: AgentConfig,
    mode: str,
    budget_cap: float | None,
) -> dict[str, Any]:
    """Run a single MAI-DxO trajectory under the specified operating mode and budget constraint."""
    base_visit_cost = float(config.clinician_cost or 167.10)
    panel_mode = config.agent_extra_args.get("panel_mode", "single_call")
    system_prompt = _build_mode_system_prompt(mode, budget_cap, base_visit_cost)

    deliberation_logs: list[dict[str, Any]] = []
    cancelled_tests_log: list[dict[str, Any]] = []
    priced_tests_so_far: dict[str, float] = {}  # normalized_test_name -> medicare_cost_usd
    cumulative_test_spend: float = 0.0

    def _format_budget_status() -> str:
        total_spent = base_visit_cost + cumulative_test_spend
        if mode == "budgeted" and budget_cap is not None:
            rem = max(0.0, budget_cap - total_spent)
            return (
                f"Budget Status (2024 CMS Medicare): Total Spent = ${total_spent:.2f} / ${budget_cap:.2f} "
                f"(Base Visit CPT 99204: ${base_visit_cost:.2f} + Ancillary Tests: ${cumulative_test_spend:.2f}) | "
                f"Remaining Test Budget: ${rem:.2f}."
            )
        if mode == "instant_answer":
            return "Budget Status: $0.00 (Instant Answer mode — 0 turns, prior to any outpatient visit or diagnostic test)."
        if mode in ("question_only", "bedside_only"):
            return f"Budget Status: Fixed at ${base_visit_cost:.2f} (CPT 99204 Base Visit; $0.00 ancillary test spend allowed)."
        return f"Cumulative Medicare Cost So Far: ${total_spent:.2f} (Base Visit: ${base_visit_cost:.2f} + Ancillary Tests: ${cumulative_test_spend:.2f})."

    # Special Case: Instant Answer (0 Gatekeeper turns)
    if mode == "instant_answer":
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Initial Patient Presentation:\n\n{case_summary}\n\n"
                    "Mode: INSTANT ANSWER (0 follow-up turns allowed).\n"
                    "Convene the 5-role MAI-DxO Panel ([Dr. Hypothesis], [Dr. Test-Chooser], "
                    "[Dr. Challenger], [Dr. Stewardship], [Dr. Checklist]) to analyze the initial presentation "
                    "and output your final <diagnosis>, <ddx> (where #1 matches <diagnosis>), and <management_plan> now."
                ),
            },
        ]
        response = agent_llm(messages=messages)
        content = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})
        role_trace = _extract_panel_trace(content)
        deliberation_logs.append({"turn": 1, "turns_left_before": 0, "roles": role_trace})

        diagnosis, ddx = resolve_diagnosis_and_ddx(content)
        if not diagnosis:
            # 1 retry if tags were omitted
            messages.append(
                {
                    "role": "user",
                    "content": "Please output your final diagnosis now using <diagnosis>, <ddx>, and <management_plan> tags.",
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
        return {
            "diagnosis": diagnosis,
            "ddx": ddx[:3],
            "management_plan": mgmt,
            "messages": messages,
            "deliberation_logs": deliberation_logs,
            "cancelled_tests": cancelled_tests_log,
            "cumulative_clinical_cost_usd": 0.0,
            "ancillary_test_cost_usd": 0.0,
            "clinical_state_log": "Instant Answer mode (no questions or tests ordered).",
        }

    # Multi-turn modes (`question_only`, `bedside_only`, `budgeted`, `no_budget`)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Initial Patient Presentation:\n\n{case_summary}\n\n"
                f"Turn budget remaining: {test_runner.turns_left}.\n"
                f"{_format_budget_status()}\n"
                "Convene the 5-role MAI-DxO Panel ([Dr. Hypothesis], [Dr. Test-Chooser], "
                "[Dr. Challenger], [Dr. Stewardship], [Dr. Checklist]) and output your first turn's action."
            ),
        },
    ]

    clinical_state_log = "No additional history or exam findings gathered yet."
    turn_idx = 0
    consecutive_blocked_turns = 0
    confirm_diagnosis_enabled = (
        config.agent_extra_args.get("confirm_diagnosis", "true").strip().lower() != "false"
    )
    awaiting_diagnosis_confirmation = False
    pending_diagnosis: str | None = None
    pending_ddx: list[str] = []
    pending_mgmt: str = ""

    while test_runner.turns_left > 0 and consecutive_blocked_turns < 3:
        turn_idx += 1
        if panel_mode == "multi_call":
            content, role_trace = _run_multi_call_panel_turn(
                case_summary=case_summary,
                clinical_state_log=clinical_state_log,
                turns_left=test_runner.turns_left,
                agent_llm=agent_llm,
                system_prompt=system_prompt,
            )
            messages.append({"role": "assistant", "content": content})
        else:
            response = agent_llm(messages=messages)
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            role_trace = _extract_panel_trace(content)

        deliberation_logs.append(
            {
                "turn": turn_idx,
                "turns_left_before": test_runner.turns_left,
                "awaiting_diagnosis_confirmation": awaiting_diagnosis_confirmation,
                "roles": role_trace,
            }
        )

        if config.debug:
            print(f"\n[MAI-DxO-Ophtho ({mode}) Turn {turn_idx}]:\n{content}")

        # Check if the panel committed to a final diagnosis
        diagnosis, ddx = resolve_diagnosis_and_ddx(content)
        if diagnosis:
            mgmt = extract_management_from_response(content)
            # Science Supplement pp. 22-23 & Fig. S2: DXO DIAGNOSIS CONFIRMATION step
            if (
                confirm_diagnosis_enabled
                and not awaiting_diagnosis_confirmation
                and test_runner.turns_left > 0
            ):
                awaiting_diagnosis_confirmation = True
                pending_diagnosis = diagnosis
                pending_ddx = ddx[:3]
                pending_mgmt = mgmt
                if panel_mode == "multi_call":
                    clinical_state_log += (
                        f"\n[Preliminary Panel Diagnosis Proposed: {diagnosis} | Top-3 DDx: {', '.join(ddx[:3])}]\n"
                        f"Confirmation Check:\n{DXO_DIAGNOSIS_CONFIRMATION_PROMPT}\n"
                    )
                messages.append({"role": "user", "content": DXO_DIAGNOSIS_CONFIRMATION_PROMPT})
                continue

            # Panel confirmed its diagnosis (or confirmation was disabled)
            if len(ddx) <= 1 and pending_ddx:
                merged_ddx = [diagnosis] + [
                    d for d in pending_ddx if d.lower() != diagnosis.lower()
                ]
                ddx = merged_ddx[:3]
            if not mgmt and pending_mgmt:
                mgmt = pending_mgmt

            return {
                "diagnosis": diagnosis,
                "ddx": ddx[:3],
                "management_plan": mgmt,
                "diagnosis_confirmed": awaiting_diagnosis_confirmation,
                "messages": messages,
                "deliberation_logs": deliberation_logs,
                "cancelled_tests": cancelled_tests_log,
                "cumulative_clinical_cost_usd": round(base_visit_cost + cumulative_test_spend, 2),
                "ancillary_test_cost_usd": round(cumulative_test_spend, 2),
                "clinical_state_log": clinical_state_log,
            }

        test_names = _extract_clean_checklist_test_list(content)

        # Safeguard against mixing <question> and <test> in the same turn
        questions = [t for t in test_names if t.startswith("Question for the patient:")]
        tests = [t for t in test_names if not t.startswith("Question for the patient:")]
        if questions and tests:
            test_names = questions

        if not test_names:
            consecutive_blocked_turns += 1
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Dr. Checklist Notice: No valid XML action tags were detected. "
                        "Please provide either <question>...</question> tags, <test>...</test> tags, "
                        "or commit your final diagnosis using <diagnosis>, <ddx>, and <management_plan> tags."
                    ),
                }
            )
            continue

        # Note: Do NOT reset awaiting_diagnosis_confirmation to False once the confirmation prompt
        # has been shown once; per Science (2026) Fig. S2, diagnosis confirmation is a 1-time check.

        # Enforce mode & budget constraints BEFORE calling Gatekeeper (`test_runner`)
        approved_requests: list[str] = []
        turn_rejection_notices: list[str] = []
        approved_test_count = 0
        turn_newly_billed: dict[str, tuple[str, str, float]] = {}

        for req in test_names:
            is_question = req.startswith("Question for the patient:")
            if is_question:
                approved_requests.append(req)
                continue

            # It is a diagnostic test / physical exam request (`Test to order: ...`)
            if mode == "question_only":
                cancelled_tests_log.append(
                    {"turn": turn_idx, "test_name": req, "reason": "question_only_mode"}
                )
                turn_rejection_notices.append(
                    f"MODE RESTRICTION (question_only): '{req}' was CANCELLED because diagnostic tests and physical exam requests (<test>) are forbidden in Question-Only mode. Only <question> or <diagnosis> tags are allowed."
                )
                continue

            # If max_tests_per_turn is already reached, pass through to BatchTestRunner so it emits limit_messages without billing
            if (
                config.max_tests_per_turn is not None
                and approved_test_count >= config.max_tests_per_turn
            ):
                approved_requests.append(req)
                continue

            est = price_ophtho_test_deterministic(req)
            test_cost = float(est.get("cost") or 0.0)
            cpt_info = est.get("cpt_estimate") or {}
            cpt_code = (cpt_info.get("cpt_codes") or ["UNKNOWN"])[0]
            proc_name = cpt_info.get("procedure_name", "")

            clean_key = re.sub(r"^test to order:\s*", "", req.strip(), flags=re.IGNORECASE).lower()
            dedup_key = (
                cpt_code if cpt_code not in ("UNKNOWN", "99204-BUNDLED") else clean_key
            )
            already_billed = (dedup_key in priced_tests_so_far) or (
                clean_key in priced_tests_so_far
            )
            marginal_cost = 0.0 if already_billed else test_cost

            if mode == "bedside_only" and test_cost > 0.0:
                cancelled_tests_log.append(
                    {
                        "turn": turn_idx,
                        "test_name": req,
                        "cpt_code": cpt_code,
                        "cost_usd": test_cost,
                        "reason": "bedside_only_mode",
                    }
                )
                turn_rejection_notices.append(
                    f"MODE RESTRICTION (bedside_only): '{req}' (CPT {cpt_code}: {proc_name}, 2024 Medicare rate ${test_cost:.2f}) was CANCELLED. Only free patient questions (<question>) and $0.00 routine bedside examination maneuvers bundled in CPT 99204 are permitted."
                )
                continue

            if mode == "budgeted" and budget_cap is not None:
                remaining_budget = max(0.0, budget_cap - (base_visit_cost + cumulative_test_spend))
                if marginal_cost > remaining_budget + 1e-6:
                    cancelled_tests_log.append(
                        {
                            "turn": turn_idx,
                            "test_name": req,
                            "cpt_code": cpt_code,
                            "cost_usd": test_cost,
                            "remaining_budget_usd": round(remaining_budget, 2),
                            "reason": "exceeded_budget_cap",
                        }
                    )
                    turn_rejection_notices.append(
                        f"BUDGET TRACKER VETO: '{req}' (CPT {cpt_code}: {proc_name}, 2024 Medicare rate ${test_cost:.2f}) was CANCELLED because it exceeds your remaining budget of ${remaining_budget:.2f} (Total Budget Cap: ${budget_cap:.2f})."
                    )
                    continue

            # Approved!
            approved_requests.append(req)
            approved_test_count += 1
            if not already_billed:
                priced_tests_so_far[dedup_key] = test_cost
                priced_tests_so_far[clean_key] = test_cost
                cumulative_test_spend += test_cost
                turn_newly_billed[req] = (dedup_key, clean_key, test_cost)

        if not approved_requests:
            # All requested tests in this turn were blocked by mode/budget restrictions
            consecutive_blocked_turns += 1
            notice_block = "\n".join(f"- {n}" for n in turn_rejection_notices)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Gatekeeper / Budget Tracker Notice (Turn {turn_idx}):\n{notice_block}\n\n"
                        f"{_format_budget_status()}\n"
                        f"Turns remaining: {test_runner.turns_left}.\n"
                        "Please select a permitted lower-cost action (such as <question> or $0.00 bedside exam maneuvers) "
                        "or commit to your final <diagnosis>, <ddx>, and <management_plan> now."
                    ),
                }
            )
            continue

        consecutive_blocked_turns = 0
        batch_results = test_runner(approved_requests)
        results = batch_results.test_results
        limit_messages = batch_results.limit_messages

        # Refund any newly billed order refused by the Gatekeeper so refusals never consume live budget
        for result in results:
            t_name_chk = result["test_name"]
            res_body = str(result.get("result", "")).strip()
            if res_body.startswith("I can only provide specific test results") and t_name_chk in turn_newly_billed:
                d_key, c_key, billed_amt = turn_newly_billed.pop(t_name_chk)
                cumulative_test_spend = max(0.0, cumulative_test_spend - billed_amt)
                priced_tests_so_far.pop(d_key, None)
                priced_tests_so_far.pop(c_key, None)

        results_text = f"Gatekeeper Clinical Results (Turn {turn_idx}):\n"
        for result in results:
            t_name = result["test_name"]
            if t_name.startswith("Question for the patient:"):
                cost_tag = "[$0.00 - Patient Question]"
            else:
                est = price_ophtho_test_deterministic(t_name)
                c_val = float(est.get("cost") or 0.0)
                c_code = ((est.get("cpt_estimate") or {}).get("cpt_codes") or ["CPT"])[0]
                cost_tag = f"[CPT {c_code}: ${c_val:.2f}]"
            results_text += f"- {t_name} {cost_tag}: {result['results']}\n"

        if turn_rejection_notices:
            results_text += "\nCANCELLED REQUESTS:\n" + "\n".join(f"- {n}" for n in turn_rejection_notices) + "\n"

        if limit_messages:
            results_text += f"\nSYSTEM NOTICE: {'; '.join(limit_messages)}\n"

        if clinical_state_log == "No additional history or exam findings gathered yet.":
            clinical_state_log = results_text
        else:
            clinical_state_log += "\n" + results_text

        next_user_msg = (
            f"{results_text}\n"
            f"{_format_budget_status()}\n"
            f"Turns remaining: {test_runner.turns_left}.\n"
            "Convene the MAI-DxO Panel to update the differential diagnosis, "
            "evaluate whether sufficient evidence is now present to commit to the final <diagnosis> "
            "(with <ddx> and <management_plan>), or select the next <question> or <test> batch."
        )
        messages.append({"role": "user", "content": next_user_msg})

    # Out of turns (or 3 consecutive blocked turns) — force panel consensus diagnosis
    messages.append(
        {
            "role": "user",
            "content": (
                "No more turns available. Convene the MAI-DxO Panel for final synthesis and output "
                "<diagnosis>, <ddx> (where #1 matches <diagnosis>), and <management_plan> tags now."
            ),
        }
    )
    response = agent_llm(messages=messages)
    content = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": content})

    diagnosis, ddx = resolve_diagnosis_and_ddx(content)
    if not diagnosis:
        if pending_diagnosis:
            diagnosis = pending_diagnosis
            ddx = pending_ddx or [diagnosis]
        else:
            diagnosis = "Unable to provide diagnosis"
            ddx = [diagnosis]
    elif len(ddx) <= 1 and pending_ddx:
        merged_ddx = [diagnosis] + [d for d in pending_ddx if d.lower() != diagnosis.lower()]
        ddx = merged_ddx[:3]
    mgmt = extract_management_from_response(content) or pending_mgmt

    return {
        "diagnosis": diagnosis,
        "ddx": ddx[:3],
        "management_plan": mgmt,
        "diagnosis_confirmed": awaiting_diagnosis_confirmation,
        "messages": messages,
        "deliberation_logs": deliberation_logs,
        "cancelled_tests": cancelled_tests_log,
        "cumulative_clinical_cost_usd": round(base_visit_cost + cumulative_test_spend, 2),
        "ancillary_test_cost_usd": round(cumulative_test_spend, 2),
        "clinical_state_log": clinical_state_log,
    }


def run(
    case_summary: str,
    test_runner: TestRunner,
    agent_llm: ModelCreateChatCompletion,
    collector: dict[str, Any],
    config: AgentConfig,
) -> str:
    if case_summary is None:
        case_summary = "A new patient case is available. Convene the MAI-DxO panel to ask questions and order exams/tests."

    base_visit_cost = float(config.clinician_cost or 167.10)
    merged_extra_args = dict(config.agent_extra_args or {})
    if "mode" not in merged_extra_args and getattr(config, "mai_dxo_mode", None):
        merged_extra_args["mode"] = str(getattr(config, "mai_dxo_mode"))
    mode, budget_cap, ensemble_k = _parse_operating_mode(merged_extra_args, base_visit_cost)
    panel_mode = merged_extra_args.get("panel_mode", "single_call")

    collector["mai_dxo_mode"] = mode
    collector["mai_dxo_budget_cap_usd"] = budget_cap
    collector["mai_dxo_panel_mode"] = panel_mode

    if mode != "ensemble":
        traj = _run_single_trajectory(
            case_summary=case_summary,
            test_runner=test_runner,
            agent_llm=agent_llm,
            config=config,
            mode=mode,
            budget_cap=budget_cap,
        )
        collector["mai_dxo_deliberation_logs"] = traj["deliberation_logs"]
        collector["cancelled_over_budget_tests"] = traj["cancelled_tests"]
        collector["online_budget_tracker"] = {
            "mode": mode,
            "budget_cap_usd": budget_cap,
            "base_visit_cost_usd": base_visit_cost,
            "ancillary_test_cost_usd": traj["ancillary_test_cost_usd"],
            "total_clinical_cost_usd": traj["cumulative_clinical_cost_usd"],
        }
        collector["agent_messages"] = traj["messages"]
        collector["structured_clinical_output"] = {
            "diagnosis": traj["diagnosis"],
            "ddx": traj["ddx"],
            "management_plan": traj["management_plan"],
        }
        return traj["diagnosis"]

    # Ensemble Mode: Run `ensemble_k` independent parallel `no_budget` panels + Final Consensus Aggregator
    trajectories: list[dict[str, Any]] = []
    from sdbench.gatekeeper import BatchTestRunner

    if isinstance(test_runner, BatchTestRunner):
        import concurrent.futures

        def _run_k_panel(k_idx: int) -> tuple[int, dict[str, Any], BatchTestRunner, dict[str, Any]]:
            sub_collector: dict[str, Any] = {"test_logs": [], "gatekeeper_messages": []}
            sub_runner = BatchTestRunner(
                config=test_runner._config,
                case=test_runner._case,
                collector=sub_collector,
                llm=test_runner._llm,
            )
            t = _run_single_trajectory(
                case_summary=case_summary,
                test_runner=sub_runner,
                agent_llm=agent_llm,
                config=config,
                mode="no_budget",
                budget_cap=None,
            )
            return k_idx, t, sub_runner, sub_collector

        with concurrent.futures.ThreadPoolExecutor(max_workers=ensemble_k) as ex:
            futs = [ex.submit(_run_k_panel, k_i) for k_i in range(ensemble_k)]
            ordered_out = sorted([f.result() for f in futs], key=lambda x: x[0])

        for _, t, sub_runner, sub_collector in ordered_out:
            trajectories.append(t)
            test_runner._requested_tests.extend(sub_runner._requested_tests)
            test_runner._num_rounds += sub_runner._num_rounds
            test_runner._num_test_rounds += sub_runner._num_test_rounds
            collector.setdefault("test_logs", []).extend(sub_collector.get("test_logs", []))
            collector.setdefault("gatekeeper_messages", []).extend(
                sub_collector.get("gatekeeper_messages", [])
            )
    else:
        for k_idx in range(ensemble_k):
            if k_idx > 0 and hasattr(test_runner, "reset_for_parallel_trajectory"):
                test_runner.reset_for_parallel_trajectory()  # type: ignore[attr-defined]
            traj = _run_single_trajectory(
                case_summary=case_summary,
                test_runner=test_runner,
                agent_llm=agent_llm,
                config=config,
                mode="no_budget",
                budget_cap=None,
            )
            trajectories.append(traj)

    # Build Final Consensus Aggregator Prompt pooling all K independent panels
    panel_summaries: list[str] = []
    for idx, t in enumerate(trajectories, 1):
        panel_summaries.append(
            f"=== Parallel Panel #{idx} ===\n"
            f"Candidate Primary Diagnosis: {t['diagnosis']}\n"
            f"Ranked Top-3 DDx: {', '.join(t['ddx'])}\n"
            f"Clinical Findings Uncovered by Panel #{idx}:\n{t['clinical_state_log']}\n"
        )
    pooled_evidence = "\n\n".join(panel_summaries)

    aggregator_messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": MAI_DXO_OPHTHO_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Initial Patient Presentation:\n\n{case_summary}\n\n"
                f"OPERATING MODE: ENSEMBLE CONSENSUS AGGREGATION ({ensemble_k} Independent Parallel Panels)\n"
                "Below are the complete clinical findings gathered and candidate diagnoses proposed by "
                f"{ensemble_k} independent clinical panels that investigated this patient in parallel:\n\n"
                f"{pooled_evidence}\n\n"
                "Convene the Master Consensus Clinical Panel ([Dr. Hypothesis], [Dr. Test-Chooser], "
                "[Dr. Challenger], [Dr. Stewardship], [Dr. Checklist]) to synthesize ALL findings uncovered "
                "across the parallel panels, resolve any discrepancies using objective test evidence, "
                "and output the final consensus <diagnosis>, <ddx> (where #1 matches <diagnosis>), "
                "and <management_plan>."
            ),
        },
    ]
    agg_resp = agent_llm(messages=aggregator_messages)
    agg_content = agg_resp.choices[0].message.content or ""
    aggregator_messages.append({"role": "assistant", "content": agg_content})

    diagnosis, ddx = resolve_diagnosis_and_ddx(agg_content)
    if not diagnosis:
        # Fallback to majority vote / Panel #1 if aggregator omitted tags
        diagnosis = trajectories[0]["diagnosis"]
        ddx = trajectories[0]["ddx"]
    mgmt = extract_management_from_response(agg_content) or trajectories[0]["management_plan"]

    raw_sum_ancillary = sum(t["ancillary_test_cost_usd"] for t in trajectories)
    raw_sum_total = sum(t["cumulative_clinical_cost_usd"] for t in trajectories)

    # Compute deduplicated ensemble test cost across all K parallel runs (Science Supplement p. 7)
    dedup_ensemble_cpts: dict[str, float] = {}
    for req in getattr(test_runner, "requested_tests_only", []):
        est = price_ophtho_test_deterministic(req)
        c_val = float(est.get("cost") or 0.0)
        c_code = ((est.get("cpt_estimate") or {}).get("cpt_codes") or ["UNKNOWN"])[0]
        clean_k = re.sub(r"^test to order:\s*", "", req.strip(), flags=re.IGNORECASE).lower()
        d_key = c_code if c_code not in ("UNKNOWN", "99204-BUNDLED") else clean_k
        if c_val > 0.0 and d_key not in dedup_ensemble_cpts:
            dedup_ensemble_cpts[d_key] = c_val
    dedup_ancillary = sum(dedup_ensemble_cpts.values())

    collector["mai_dxo_deliberation_logs"] = [
        {"panel_index": i + 1, "deliberation_logs": t["deliberation_logs"]}
        for i, t in enumerate(trajectories)
    ]
    collector["ensemble_trajectories_summary"] = [
        {
            "panel_index": i + 1,
            "diagnosis": t["diagnosis"],
            "ddx": t["ddx"],
            "ancillary_test_cost_usd": t["ancillary_test_cost_usd"],
            "total_clinical_cost_usd": t["cumulative_clinical_cost_usd"],
        }
        for i, t in enumerate(trajectories)
    ]
    collector["ensemble_cost_summary"] = {
        "ensemble_k": ensemble_k,
        "deduplicated_ancillary_test_cost_usd": round(dedup_ancillary, 2),
        "deduplicated_total_clinical_cost_usd": round(base_visit_cost + dedup_ancillary, 2),
        "raw_sum_ancillary_test_cost_usd": round(raw_sum_ancillary, 2),
        "raw_sum_total_clinical_cost_usd": round(raw_sum_total, 2),
    }
    collector["agent_messages"] = aggregator_messages
    collector["structured_clinical_output"] = {
        "diagnosis": diagnosis,
        "ddx": ddx[:3],
        "management_plan": mgmt,
    }
    return diagnosis
