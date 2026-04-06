import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    adapter.send_typing = AsyncMock()
    adapter.edit_message = AsyncMock()
    adapter.has_pending_interrupt = MagicMock(return_value=False)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._ephemeral_system_prompt = ""
    runner._prefill_messages = []
    runner._session_db = None
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._effective_model = None
    runner._effective_provider = None
    runner._show_reasoning = False
    runner._MAX_INTERRUPT_DEPTH = 3
    runner._load_reasoning_config = lambda: {}
    runner._resolve_turn_agent_config = (
        lambda _message, model, runtime_kwargs: {"model": model, "runtime": runtime_kwargs}
    )
    runner._agent_config_signature = lambda *_args, **_kwargs: "sig"
    runner._evict_cached_agent = lambda *_args, **_kwargs: None
    return runner


class _FakeAgent:
    def __init__(self, model=None, session_id=None, max_iterations=90, **_kwargs):
        self.model = model or "test-model"
        self.session_id = session_id or "sess-1"
        self.max_iterations = max_iterations
        self.tools = []
        self.context_compressor = SimpleNamespace(last_prompt_tokens=0)
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self._stop = threading.Event()

    def get_activity_summary(self):
        return {
            "last_activity_ts": time.time() - 12,
            "last_activity_desc": "waiting on tool result",
            "seconds_since_activity": 12.0,
            "current_tool": "web_search",
            "api_call_count": 7,
            "max_iterations": self.max_iterations,
            "budget_used": 0,
            "budget_max": 0,
        }

    def interrupt(self, _message=None):
        self._stop.set()

    def run_conversation(self, *_args, **_kwargs):
        while not self._stop.is_set():
            time.sleep(0.05)
        return {
            "final_response": None,
            "messages": [],
            "api_calls": 7,
            "interrupted": True,
        }


@pytest.mark.asyncio
async def test_run_agent_timeout_preserves_activity_api_call_count(monkeypatch):
    import gateway.run as gateway_run
    import hermes_cli.tools_config as tools_config
    import run_agent as run_agent_module

    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "1")
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {"display": {"tool_progress": "off"}})
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda _cfg=None: "test-model")
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {})

    async def _fast_wait(_tasks, timeout=None):
        await gateway_run.asyncio.sleep(0.1)
        return set(), set()

    monkeypatch.setattr(gateway_run.asyncio, "wait", _fast_wait)
    monkeypatch.setattr(gateway_run, "_platform_config_key", lambda _platform: "telegram")
    monkeypatch.setattr(tools_config, "_get_platform_tools", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(run_agent_module, "AIAgent", _FakeAgent)

    runner = _make_runner()
    result = await runner._run_agent("hello", "", [], _make_source(), "sess-1", "telegram:u1:c1")

    assert result["failed"] is True
    assert result["api_calls"] == 7
    assert "waiting on tool result" in result["final_response"]
    assert "web_search" in result["final_response"]
    assert "iteration 7/90" in result["final_response"]
