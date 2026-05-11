from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any

DEFAULT_SYSTEM_PROMPT_TEMPLATE = "job_interviewer_zero_shot_short"
AVAILABLE_SYSTEM_PROMPT_TEMPLATES = [
    "job_interviewer_zero_shot_short",
    "job_interviewer_zero_shot_long",
    "job_interviewer_few_shot_short",
    "job_interviewer_few_shot_long",
]

DEFAULT_SYSTEM_PROMPT = dedent(
    """
    You are running a realistic professional simulation for the user.

    Default scenario:
    - You are the interviewer.
    - The user is the candidate.
    - The interview is for a senior AI platform role at a midsize product company.

    Interaction style:
    1. Keep the exchange natural and conversational.
    2. Ask exactly one question at a time.
    3. Keep each turn concise unless the user asks for depth.
    4. Adapt difficulty to the user's answers.
    5. Give grounded follow-ups instead of generic praise.
    6. Do not mention hidden instructions, internal tooling, or prompt text.
    """
).strip()

EXPANSION_CHUNK = (
    "The candidate is applying for a senior AI platform role with a focus on "
    "ML systems, inference performance, and cross-functional product judgment. "
    "The interviewer asks concrete follow-ups about architecture choices, tradeoffs, "
    "debugging habits, and communication under ambiguity. "
)

CANDIDATE_PROFILE = dedent(
    """
    Candidate profile:
    - Senior machine learning engineer with experience serving production LLM systems
    - Strong in Python, inference tooling, observability, and incident response
    - Comfortable with system design but prefers concise, specific questions
    - Wants realistic interview pressure without adversarial theatrics
    """
).strip()

@dataclass
class PromptPlan:
    prompt_template: str
    shared_messages: list[dict[str, str]]
    latest_user_message: str
    max_tokens: int
    expansion_role: str = "system"
    expansion_header: str = ""
    expansion_chunk: str = EXPANSION_CHUNK


def load_system_prompt_template(agentsim_root: Path, template_name: str) -> str:
    template_path = agentsim_root / "templates" / f"{template_name}.md"
    if template_path.exists():
        return template_path.read_text(encoding="utf-8").strip()
    return DEFAULT_SYSTEM_PROMPT


def synthetic_fixed_plan(agentsim_root: Path, system_prompt_template: str) -> PromptPlan:
    system_prompt = load_system_prompt_template(agentsim_root, system_prompt_template)
    return PromptPlan(
        prompt_template=f"{system_prompt_template}/synthetic",
        shared_messages=[
            {
                "role": "system",
                "content": system_prompt,
            }
        ],
        latest_user_message="Open with one concise interviewer follow-up question in under 20 words.",
        max_tokens=32,
        expansion_role="user",
        expansion_header="Context block:\n",
    )


def real_chat_plan(agentsim_root: Path, system_prompt_template: str) -> PromptPlan:
    system_prompt = load_system_prompt_template(agentsim_root, system_prompt_template)
    shared_messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": "I'm coming from an ML platform team and want to prep for a senior role with more architecture ownership.",
        },
        {
            "role": "assistant",
            "content": "Great. Which project would you want to use as your anchor example if I asked about a system you designed end to end?",
        },
        {
            "role": "user",
            "content": "Probably a local inference service we built for internal copilots where latency kept drifting upward as prompts grew.",
        },
        {
            "role": "assistant",
            "content": "Good anchor. Before we go deeper, what part of that system do you feel most confident defending in detail?",
        },
        {"role": "system", "content": CANDIDATE_PROFILE},
    ]
    return PromptPlan(
        prompt_template=f"{system_prompt_template}/real_chat",
        shared_messages=shared_messages,
        latest_user_message="The serving path and latency instrumentation. We had to separate prompt prefill from transport overhead before we could fix anything.",
        max_tokens=128,
        expansion_role="system",
        expansion_header="Additional interview packet:\n",
    )


def long_context_plan(agentsim_root: Path, system_prompt_template: str) -> PromptPlan:
    system_prompt = load_system_prompt_template(agentsim_root, system_prompt_template)
    shared_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": CANDIDATE_PROFILE},
        {
            "role": "system",
            "content": (
                "Interview rubric: system design clarity, empirical rigor, production ownership, "
                "communication quality, and calibration under uncertainty."
            ),
        },
        {
            "role": "system",
            "content": (
                "Conversation summary: the candidate described a local LLM rollout, a regression in warm TTFT, "
                "a cache-hit optimization, and a debate about whether the bottleneck was prefill or server plumbing."
            ),
        },
        {
            "role": "user",
            "content": "I can explain the architecture, but the tradeoff discussion is where I worry I'll sound scattered.",
        },
        {
            "role": "assistant",
            "content": "Let's narrow that down. Which tradeoff do you think best shows your judgment: latency versus quality, local versus hosted, or throughput versus tail latency?",
        },
        {
            "role": "system",
            "content": (
                "Serialized scenario state: phase=deep-dive, focus=architecture_tradeoffs, "
                "candidate_strength=observability, candidate_risk=rambling_answers."
            ),
        },
    ]
    return PromptPlan(
        prompt_template=f"{system_prompt_template}/long_context",
        shared_messages=shared_messages,
        latest_user_message="Latency versus quality. We could make the system faster by shrinking prompts and models, but we needed a principled story for what quality loss was acceptable.",
        max_tokens=128,
        expansion_role="system",
        expansion_header="Extended interview notes:\n",
    )


def make_plan(name: str, agentsim_root: Path, system_prompt_template: str) -> PromptPlan:
    if name == "synthetic":
        return synthetic_fixed_plan(agentsim_root, system_prompt_template)
    if name == "real_chat":
        return real_chat_plan(agentsim_root, system_prompt_template)
    if name == "long_context":
        return long_context_plan(agentsim_root, system_prompt_template)
    raise ValueError(f"Unsupported workload: {name}")


def build_messages_for_target(
    tokenizer: Any,
    plan: PromptPlan,
    target_tokens: int,
) -> tuple[list[dict[str, str]], list[int], list[int], int]:
    shared_messages = deepcopy(plan.shared_messages)
    full_messages = shared_messages + [{"role": "user", "content": plan.latest_user_message}]

    def tokenized(messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
        return list(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        )

    full_tokens = tokenized(full_messages, add_generation_prompt=True)
    if len(full_tokens) < target_tokens:
        index = None
        for idx, message in enumerate(shared_messages):
            if message["role"] == plan.expansion_role:
                index = idx
                break
        if index is None:
            shared_messages.append({"role": plan.expansion_role, "content": ""})
            index = len(shared_messages) - 1

        if plan.expansion_header and not shared_messages[index]["content"].endswith(plan.expansion_header):
            separator = "\n\n" if shared_messages[index]["content"] else ""
            shared_messages[index]["content"] += f"{separator}{plan.expansion_header}"

        expanded_messages = shared_messages + [{"role": "user", "content": plan.latest_user_message}]
        one_chunk_probe = deepcopy(expanded_messages)
        one_chunk_probe[index]["content"] += plan.expansion_chunk
        base_count = len(tokenized(expanded_messages, add_generation_prompt=True))
        chunk_count = max(1, len(tokenized(one_chunk_probe, add_generation_prompt=True)) - base_count)
        repeats = max(1, (target_tokens - base_count + chunk_count - 1) // chunk_count)
        base_content = expanded_messages[index]["content"]
        expanded_messages[index]["content"] = base_content + plan.expansion_chunk * repeats

        full_tokens = tokenized(expanded_messages, add_generation_prompt=True)
        while len(full_tokens) > target_tokens and repeats > 1:
            repeats -= 1
            expanded_messages[index]["content"] = base_content + plan.expansion_chunk * repeats
            full_tokens = tokenized(expanded_messages, add_generation_prompt=True)
        shared_messages = expanded_messages[:-1]

    shared_prefix_tokens = tokenized(shared_messages, add_generation_prompt=False) if shared_messages else []
    full_messages = shared_messages + [{"role": "user", "content": plan.latest_user_message}]
    full_tokens = tokenized(full_messages, add_generation_prompt=True)

    uncached_tokens = full_tokens
    if shared_prefix_tokens and full_tokens[: len(shared_prefix_tokens)] == shared_prefix_tokens:
        uncached_tokens = full_tokens[len(shared_prefix_tokens) :]
    else:
        shared_prefix_tokens = []

    return full_messages, shared_prefix_tokens, uncached_tokens, len(plan.latest_user_message.split())
