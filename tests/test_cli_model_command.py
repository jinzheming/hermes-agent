"""Tests for the /model CLI slash command."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from cli import HermesCLI


def _make_cli():
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.console = MagicMock()
    cli_obj.model = "deep_text"
    cli_obj.provider = "custom"
    cli_obj.requested_provider = "custom"
    cli_obj.base_url = "http://127.0.0.1:14000/v1"
    cli_obj.api_key = "sk-test"
    cli_obj.api_mode = "chat_completions"
    cli_obj.acp_command = None
    cli_obj.acp_args = []
    cli_obj.agent = MagicMock()
    cli_obj.agent.model = "deep_text"
    cli_obj.conversation_history = [
        {"role": "user", "content": "Remember nonce BLUE-SPRING-47"},
        {"role": "assistant", "content": "NONCE_STORED"},
    ]
    cli_obj.session_id = "sess-123"
    cli_obj._session_db = None
    cli_obj._active_agent_route_signature = ("deep_text", "custom", "http://127.0.0.1:14000/v1", "chat_completions", None, ())
    cli_obj._invalidate = MagicMock()
    cli_obj._ensure_runtime_credentials = MagicMock(return_value=True)
    cli_obj.show_help = MagicMock()
    return cli_obj


def _write_catalog(tmp_path):
    catalog = {
        "version": 1,
        "models": [
            {"id": "kimi:kimi-for-coding", "label": "Kimi", "kind": "standard_model", "manual": True, "recommended": True, "context_length": 262144, "reasoning_effort": "medium"},
            {"id": "cch:gpt-5.4", "label": "GPT-5.4", "kind": "standard_model", "manual": True, "recommended": True, "context_length": 270000, "reasoning_effort": "high"},
            {"id": "zhipu:glm-4.5-flash", "label": "GLM", "kind": "standard_model", "manual": True, "recommended": False},
            {"id": "deep_text", "label": "Deep", "kind": "integration_alias", "manual": False, "recommended": False},
        ],
    }
    path = Path(tmp_path) / "model_catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    return str(path)


class TestCLIModelCommand:
    def test_process_command_dispatches_model_handler(self):
        cli_obj = _make_cli()

        with patch.object(cli_obj, "_handle_model_command") as mock_handler:
            cli_obj.process_command("/model kimi-for-coding")

        mock_handler.assert_called_once_with("/model kimi-for-coding")

    def test_model_without_args_shows_recommended_models_only(self, capsys, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.config.load_config", return_value={"model": {"default": "deep_text"}}), \
             patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4", "zhipu:glm-4.5-flash"]):
            cli_obj._handle_model_command("/model")

        out = capsys.readouterr().out
        assert "Current session model" in out
        assert "Default model" in out
        assert "kimi:kimi-for-coding" in out
        assert "cch:gpt-5.4" in out
        assert "zhipu:glm-4.5-flash" not in out
        assert "Recommended models:" in out

    def test_model_all_shows_full_standard_model_list(self, capsys, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.config.load_config", return_value={"model": {"default": "deep_text"}}), \
             patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4", "zhipu:glm-4.5-flash"]):
            cli_obj._handle_model_command("/model --all")

        out = capsys.readouterr().out
        assert "kimi:kimi-for-coding" in out
        assert "cch:gpt-5.4" in out
        assert "zhipu:glm-4.5-flash" in out
        assert "deep_text" in out

    def test_model_switch_updates_session_and_persists_default(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        config = {
            "model": {
                "default": "deep_text",
                "provider": "custom",
                "base_url": "http://127.0.0.1:14000/v1",
            }
        }

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli.save_config_value", return_value=True) as mock_save, \
             patch("hermes_cli.config.load_config", return_value=config), \
             patch("hermes_cli.config.save_config") as mock_save_config, \
             patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model kimi:kimi-for-coding")

        mock_save.assert_called_once_with("model.default", "kimi:kimi-for-coding")
        saved_cfg = mock_save_config.call_args[0][0]
        assert saved_cfg["model"]["default"] == "kimi:kimi-for-coding"
        assert cli_obj.model == "kimi:kimi-for-coding"
        assert cli_obj.agent is None
        assert cli_obj._active_agent_route_signature is None
        assert cli_obj.conversation_history[0]["content"] == "Remember nonce BLUE-SPRING-47"
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "session model switched" in printed.lower()
        assert "default model updated" in printed.lower()
        assert "applied profile" in printed.lower()
        assert "context_length=262144" in printed
        assert "reasoning_effort=medium" in printed

    def test_model_switch_persists_per_model_context_length_and_clears_global(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        config = {
            "model": {
                "default": "deep_text",
                "provider": "custom",
                "base_url": "http://127.0.0.1:14000/v1",
                "context_length": 270000,
            }
        }

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli.save_config_value", return_value=True), \
             patch("hermes_cli.config.load_config", return_value=config), \
             patch("hermes_cli.config.save_config") as mock_save_config, \
             patch("cli._cprint"):
            cli_obj._handle_model_command("/model cch:gpt-5.4")

        saved_cfg = mock_save_config.call_args[0][0]
        assert "context_length" not in saved_cfg["model"]
        cp_entry = saved_cfg["custom_providers"][0]
        assert cp_entry["base_url"] == "http://127.0.0.1:14000/v1"
        assert cp_entry["models"]["cch:gpt-5.4"]["context_length"] == 270000
        assert saved_cfg["agent"]["reasoning_effort"] == "high"

    def test_model_switch_merges_model_specific_context_without_overwriting_others(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        config = {
            "model": {
                "default": "deep_text",
                "provider": "custom",
                "base_url": "http://127.0.0.1:14000/v1",
            },
            "custom_providers": [
                {
                    "name": "LiteLLM",
                    "base_url": "http://127.0.0.1:14000/v1",
                    "models": {
                        "kimi:kimi-for-coding": {"context_length": 262144},
                    },
                }
            ],
        }

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli.save_config_value", return_value=True), \
             patch("hermes_cli.config.load_config", return_value=config), \
             patch("hermes_cli.config.save_config") as mock_save_config, \
             patch("cli._cprint"):
            cli_obj._handle_model_command("/model cch:gpt-5.4")

        saved_cfg = mock_save_config.call_args[0][0]
        models_cfg = saved_cfg["custom_providers"][0]["models"]
        assert models_cfg["kimi:kimi-for-coding"]["context_length"] == 262144
        assert models_cfg["cch:gpt-5.4"]["context_length"] == 270000
        assert saved_cfg["agent"]["reasoning_effort"] == "high"

    def test_model_switch_applies_recommended_model_reasoning_profile(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        config = {
            "model": {
                "default": "cch:gpt-5.4",
                "provider": "custom",
                "base_url": "http://127.0.0.1:14000/v1",
            },
            "agent": {
                "reasoning_effort": "high",
            },
        }

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli.save_config_value", return_value=True), \
             patch("hermes_cli.config.load_config", return_value=config), \
             patch("hermes_cli.config.save_config") as mock_save_config, \
             patch("cli._cprint"):
            cli_obj._handle_model_command("/model kimi:kimi-for-coding")

        saved_cfg = mock_save_config.call_args[0][0]
        assert saved_cfg["agent"]["reasoning_effort"] == "medium"
        assert saved_cfg["custom_providers"][0]["models"]["kimi:kimi-for-coding"]["context_length"] == 262144

    def test_model_switch_rejects_prefixed_custom_name(self):
        cli_obj = _make_cli()

        with patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model custom:kimi-for-coding")

        assert cli_obj.model == "deep_text"
        assert cli_obj.agent is not None
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "invalid model format" in printed.lower()
        assert "provider:model" in printed.lower()

    def test_model_switch_rejects_integration_aliases(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model deep_text")

        assert cli_obj.model == "deep_text"
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "integration alias" in printed.lower()
        assert "not for manual switching" in printed.lower()

    def test_model_switch_rejects_unknown_model_when_endpoint_lists_models(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model madeup:unknown")

        assert cli_obj.model == "deep_text"
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "not a manual model choice" in printed.lower()
        assert "/model --all" in printed

    def test_model_switch_keeps_session_state_when_persist_fails(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.models.fetch_api_models", return_value=["deep_text", "kimi:kimi-for-coding", "cch:gpt-5.4"]), \
             patch("cli.save_config_value", return_value=False), \
             patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model kimi:kimi-for-coding")

        assert cli_obj.model == "deep_text"
        assert cli_obj.agent is not None
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "failed to persist" in printed.lower()

    def test_model_switch_accepts_hidden_model_if_listing_unavailable(self, tmp_path, monkeypatch):
        cli_obj = _make_cli()
        monkeypatch.setenv("HERMES_MODEL_CATALOG_PATH", _write_catalog(tmp_path))

        with patch("hermes_cli.models.fetch_api_models", return_value=None), \
             patch(
                 "hermes_cli.models.validate_requested_model",
                 return_value={"accepted": True, "persist": True, "recognized": False, "message": "warning"},
             ), \
             patch("cli.save_config_value", return_value=True), \
             patch("cli._cprint") as mock_print:
            cli_obj._handle_model_command("/model zhipu:glm-4.5-flash")

        assert cli_obj.model == "zhipu:glm-4.5-flash"
        printed = " ".join(str(call) for call in mock_print.call_args_list)
        assert "warning" in printed.lower()
