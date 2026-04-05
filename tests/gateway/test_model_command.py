"""Tests for gateway /model command behavior."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.session import SessionSource


def _make_event(text="/model"):
    return MessageEvent(
        text=text,
        source=SessionSource(
            platform=Platform.DISCORD,
            user_id="u1",
            chat_id="c1",
            user_name="tester",
            chat_type="dm",
        ),
    )


def _make_runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner._ephemeral_system_prompt = ""
    runner._prefill_messages = []
    runner._reasoning_config = None
    runner._show_reasoning = False
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._effective_model = None
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner._session_db = None
    runner._get_or_create_gateway_honcho = lambda _session_key: (None, None)
    runner._is_user_authorized = lambda _source: True
    return runner


def _write_gateway_config(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "default": "cch:gpt-5.4",
                    "provider": "custom",
                    "base_url": "http://127.0.0.1:14000/v1",
                },
                "agent": {
                    "reasoning_effort": "high",
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return cfg_path


def _write_catalog(tmp_path):
    catalog_path = tmp_path / "model_catalog.json"
    catalog_path.write_text(
        """{
  "version": 1,
  "models": [
    {"id": "kimi:kimi-for-coding", "label": "Kimi", "kind": "standard_model", "manual": true, "recommended": true, "context_length": 262144, "reasoning_effort": "medium"},
    {"id": "cch:gpt-5.4", "label": "GPT-5.4", "kind": "standard_model", "manual": true, "recommended": true, "context_length": 270000, "reasoning_effort": "high"},
    {"id": "zhipu:glm-4.5-flash", "label": "GLM", "kind": "standard_model", "manual": true, "recommended": false},
    {"id": "deep_text", "label": "Deep", "kind": "integration_alias", "manual": false, "recommended": false}
  ]
}""",
        encoding="utf-8",
    )
    return catalog_path


class TestGatewayModelCommand:
    @pytest.mark.asyncio
    async def test_gateway_model_in_dispatch(self):
        source = gateway_run.GatewayRunner._handle_message.__code__.co_consts
        assert "model" in source

    @pytest.mark.asyncio
    async def test_model_without_args_shows_recommended_models(self, tmp_path, monkeypatch):
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        _write_gateway_config(hermes_home)
        catalog_path = _write_catalog(hermes_home)

        monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", str(catalog_path))
        monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "cch:gpt-5.4")

        result = await runner._handle_model_command(_make_event("/model"))

        assert "Recommended models" in result
        assert "kimi:kimi-for-coding" in result
        assert "cch:gpt-5.4" in result
        assert "deep_text" not in result

    @pytest.mark.asyncio
    async def test_model_switch_updates_default_and_reasoning(self, tmp_path, monkeypatch):
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        cfg_path = _write_gateway_config(hermes_home)
        catalog_path = _write_catalog(hermes_home)

        monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", str(catalog_path))
        monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "cch:gpt-5.4")
        monkeypatch.setattr(
            gateway_run,
            "_resolve_runtime_agent_kwargs",
            lambda: {
                "provider": "custom",
                "api_mode": "chat_completions",
                "base_url": "http://127.0.0.1:14000/v1",
                "api_key": "test-key",
            },
        )
        monkeypatch.setattr(
            "hermes_cli.models.fetch_api_models",
            lambda api_key, base_url, timeout=5.0: [
                "deep_text",
                "kimi:kimi-for-coding",
                "cch:gpt-5.4",
            ],
        )

        result = await runner._handle_model_command(_make_event("/model kimi:kimi-for-coding"))

        saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert saved["model"]["default"] == "kimi:kimi-for-coding"
        assert saved["agent"]["reasoning_effort"] == "medium"
        cp_models = saved["custom_providers"][0]["models"]
        assert cp_models["kimi:kimi-for-coding"]["context_length"] == 262144
        assert "applied profile: context_length=262144, reasoning_effort=medium." in result.lower()
        assert "takes effect on the next message" in result.lower()

    @pytest.mark.asyncio
    async def test_model_switch_rejects_integration_alias(self, tmp_path, monkeypatch):
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        _write_gateway_config(hermes_home)
        catalog_path = _write_catalog(hermes_home)

        monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", str(catalog_path))
        monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "cch:gpt-5.4")

        result = await runner._handle_model_command(_make_event("/model deep_text"))

        assert "integration alias" in result.lower()
        assert "not for manual switching" in result.lower()
