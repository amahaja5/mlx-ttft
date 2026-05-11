"""Direct local-LLM chat client for the scenario simulator app."""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, AsyncIterator

import httpx
from colorama import Fore, init
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.exceptions import AgentRunError

from scenario_agent.paths import ENV_PATH
from scenario_agent.utils.logger import get_logger
from scenario_agent.utils.template_loader import load_template

init(autoreset=True)

logger = get_logger(__name__)

if ENV_PATH.exists():
    logger.info(f"Loading environment variables from {ENV_PATH}")
    load_dotenv(dotenv_path=ENV_PATH)


MODEL_NAME = os.getenv("MODEL_NAME", "openai:gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
SYSTEM_PROMPT_TEMPLATE = os.getenv(
    "SYSTEM_PROMPT_TEMPLATE",
    "job_interviewer_zero_shot_short",
)
SESSION_OPENING_TEMPLATE = os.getenv(
    "SESSION_OPENING_TEMPLATE",
    "session_opening",
)
APP_TITLE = os.getenv("APP_TITLE", "AgentSim")
SCENARIO_LABEL = os.getenv("SCENARIO_LABEL", "job interviewer")

DEFAULT_SYSTEM_PROMPT = """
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
""".strip()

DEFAULT_OPENING_PROMPT = (
    "Start the scenario naturally. Greet the user, frame the conversation, "
    "and ask exactly one opening question. Keep it under 80 words."
)


def build_system_prompt(template_name: str | None = None) -> tuple[str, str]:
    resolved_name = template_name or SYSTEM_PROMPT_TEMPLATE
    try:
        return load_template(resolved_name), resolved_name
    except FileNotFoundError:
        logger.warning(
            "System prompt template '%s' not found. Falling back to default prompt.",
            resolved_name,
        )
        return DEFAULT_SYSTEM_PROMPT, resolved_name


def build_opening_prompt(template_name: str | None = None) -> str:
    resolved_name = template_name or SESSION_OPENING_TEMPLATE
    try:
        return load_template(resolved_name)
    except FileNotFoundError:
        logger.warning(
            "Opening template '%s' not found. Falling back to default prompt.",
            resolved_name,
        )
        return DEFAULT_OPENING_PROMPT


def _display_model_name(model_name: str) -> str:
    if ":" in model_name:
        return model_name.split(":", 1)[1]
    return model_name


class DirectChatClient:
    """Minimal conversational client built on top of pydantic-ai."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or MODEL_NAME
        self.display_model_name = _display_model_name(self.model_name)
        self.system_prompt, self.system_prompt_template = build_system_prompt()
        self.session_id = f"scenario-agent-{uuid.uuid4().hex[:8]}"
        self._agent: Agent | None = None
        self.prefill_url = f"{OPENAI_BASE_URL}/prefill" if OPENAI_BASE_URL else None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def setup_agent_with_system_prompt(self) -> Agent:
        if self._agent is None:
            logger.info("Using model: %s", self.model_name)
            self._agent = Agent(
                model=self.model_name,
                system_prompt=self.system_prompt,
                name="scenario_agent",
            )
        return self._agent

    def build_opening_prompt(self) -> str:
        return build_opening_prompt()

    def build_prefill_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}]

    def build_model_settings(self) -> dict[str, Any] | None:
        if not self.model_name.startswith("openai:"):
            return None
        return {"extra_body": {"session_id": self.session_id}}

    async def prefill_session_prefix(self) -> dict[str, Any]:
        if not self.prefill_url:
            return {"status": "disabled", "detail": "OPENAI_BASE_URL is not configured"}

        payload = {
            "session_id": self.session_id,
            "messages": self.build_prefill_messages(),
        }
        timeout = httpx.Timeout(connect=5.0, read=180.0, write=30.0, pool=30.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(self.prefill_url, json=payload)
            if response.status_code in {404, 405, 501}:
                return {
                    "status": "unsupported",
                    "detail": f"{self.prefill_url} is not available on the configured server",
                }
            response.raise_for_status()
            data = response.json()
            if data.get("supported") is False:
                return {
                    "status": "unsupported",
                    "detail": data.get("detail")
                    or f"{self.prefill_url} is not supported by the configured server",
                }
            return {
                "status": "ready",
                "shared_prefix_tokens": data.get("shared_prefix_tokens"),
                "updated_at": data.get("updated_at"),
            }
        except httpx.ConnectError:
            return {
                "status": "error",
                "detail": f"Unable to reach prefill endpoint at {self.prefill_url}",
            }
        except httpx.HTTPStatusError as exc:
            return {
                "status": "error",
                "detail": f"Prefill HTTP {exc.response.status_code}: {exc.response.text}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "detail": f"{type(exc).__name__}: {exc}",
            }

    def get_all_session_ids(self) -> dict[str, str]:
        return {"scenario-agent": self.session_id}

    def get_session_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "session_name": "scenario-agent",
                "session_id": self.session_id,
                "model_name": self.model_name,
                "mode": "direct_local_chat",
                "system_prompt_template": self.system_prompt_template,
                "scenario_label": SCENARIO_LABEL,
            }
        ]

    @staticmethod
    def _clean_llm_output(text: str) -> str:
        text = text.replace("<|eot_id|>", "")
        return text.strip()

    @staticmethod
    def _build_error_result(
        output: str,
        message_history: list | None,
        model_name: str,
    ) -> dict[str, Any]:
        return {
            "output": output,
            "run_id": None,
            "messages": message_history or [],
            "model_name": model_name,
        }

    async def close(self) -> None:
        self._agent = None

    async def run_agent_with_error_handling(
        self,
        agent: Agent,
        query: str,
        message_history: list | None = None,
        suppress_logs: bool = False,
    ) -> dict[str, Any]:
        del suppress_logs
        try:
            async with agent:
                result = await agent.run(
                    query,
                    message_history=message_history,
                    model_settings=self.build_model_settings(),
                )

            output = self._clean_llm_output(result.output)
            return {
                "output": output,
                "run_id": str(result.run_id),
                "messages": result.all_messages(),
                "model_name": self.display_model_name,
            }

        except httpx.ConnectError:
            return self._build_error_result(
                "Connection failed: Unable to reach the configured model server.",
                message_history,
                self.display_model_name,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                error_msg = "Authentication failed: Invalid or missing API key."
            elif exc.response.status_code == 404:
                error_msg = "Model or endpoint not found."
            elif exc.response.status_code >= 500:
                error_msg = (
                    f"Model server error: HTTP {exc.response.status_code} - "
                    f"{exc.response.text}"
                )
            else:
                error_msg = f"HTTP error: {exc.response.status_code}"
            return self._build_error_result(
                error_msg,
                message_history,
                self.display_model_name,
            )
        except AgentRunError as exc:
            return self._build_error_result(
                f"Agent execution error: {exc}",
                message_history,
                self.display_model_name,
            )
        except Exception as exc:
            return self._build_error_result(
                f"Unexpected error: {type(exc).__name__}: {exc}",
                message_history,
                self.display_model_name,
            )

    async def stream_agent_with_error_handling(
        self,
        agent: Agent,
        query: str,
        message_history: list | None = None,
        suppress_logs: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        del suppress_logs
        chunks: list[str] = []
        try:
            async with agent:
                async with agent.run_stream(
                    query,
                    message_history=message_history,
                    model_settings=self.build_model_settings(),
                ) as result:
                    async for delta in result.stream_text(delta=True, debounce_by=None):
                        cleaned_delta = delta.replace("<|eot_id|>", "")
                        if not cleaned_delta:
                            continue
                        chunks.append(cleaned_delta)
                        yield {"type": "delta", "text": cleaned_delta}

                    output = self._clean_llm_output("".join(chunks))
                    yield {
                        "type": "complete",
                        "output": output,
                        "run_id": str(result.run_id),
                        "messages": result.all_messages(),
                        "model_name": self.display_model_name,
                    }

        except (asyncio.CancelledError, GeneratorExit):
            raise
        except httpx.ConnectError:
            yield {
                "type": "error",
                **self._build_error_result(
                    "Connection failed: Unable to reach the configured model server.",
                    message_history,
                    self.display_model_name,
                ),
            }
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                error_msg = "Authentication failed: Invalid or missing API key."
            elif exc.response.status_code == 404:
                error_msg = "Model or endpoint not found."
            elif exc.response.status_code >= 500:
                error_msg = (
                    f"Model server error: HTTP {exc.response.status_code} - "
                    f"{exc.response.text}"
                )
            else:
                error_msg = f"HTTP error: {exc.response.status_code}"
            yield {
                "type": "error",
                **self._build_error_result(
                    error_msg,
                    message_history,
                    self.display_model_name,
                ),
            }
        except AgentRunError as exc:
            yield {
                "type": "error",
                **self._build_error_result(
                    f"Agent execution error: {exc}",
                    message_history,
                    self.display_model_name,
                ),
            }
        except Exception as exc:
            yield {
                "type": "error",
                **self._build_error_result(
                    f"Unexpected error: {type(exc).__name__}: {exc}",
                    message_history,
                    self.display_model_name,
                ),
            }

    async def run_chat_in_loop(
        self,
        agent: Agent,
        session_label: str | None = None,
        suppress_logs: bool = False,
    ) -> None:
        del session_label
        message_history: list[Any] = []

        while True:
            user_input = input(f"{Fore.CYAN}You: {Fore.RESET}").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print(f"{Fore.CYAN}Ending session.{Fore.RESET}")
                return

            result = await self.run_agent_with_error_handling(
                agent,
                user_input,
                message_history=message_history,
                suppress_logs=suppress_logs,
            )
            message_history = result.get("messages", message_history)
            print(
                f"{Fore.GREEN}{APP_TITLE}: "
                f"{Fore.LIGHTGREEN_EX}{result.get('output', '')}{Fore.RESET}\n"
            )
