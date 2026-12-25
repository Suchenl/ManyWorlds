from pathlib import Path

from manyworlds.production.semantic_provider import (
    SemanticProviderConfig,
    _extract_anthropic_text,
    _extract_chat_text,
    _extract_responses_text,
)


EXPECTED_PROVIDERS = {
    "claude_sonnet5",
    "deepseek_v41_flash",
    "deepseek_v41_flash_local",
    "gemini38_flash",
    "grok_multimodal",
    "minimax_m3",
    "minimax_m3_local",
    "openai_gpt56_sol",
    "qwen38_27b_request_planner",
    "qwen38_flash",
    "qwen38_flash_stateful",
    "qwen_local",
    "wanqing_deepseek_v41_flash",
}


def test_all_harness_semantic_provider_configs_are_present():
    root = Path("configs/semantic_models")
    configs = {
        path.stem: SemanticProviderConfig.from_json(path)
        for path in root.glob("*.json")
    }
    assert set(configs) == EXPECTED_PROVIDERS
    assert {cfg.kind for cfg in configs.values()} == {
        "openai_chat",
        "openai_responses",
        "anthropic_messages",
    }


def test_provider_text_extractors_cover_three_transport_families():
    assert _extract_chat_text(
        {"choices": [{"message": {"content": "{\"ok\": true}"}}]}
    ) == "{\"ok\": true}"

    assert _extract_responses_text(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "{\"ok\": true}"}],
                }
            ]
        }
    ) == "{\"ok\": true}"

    assert _extract_anthropic_text(
        {"content": [{"type": "text", "text": "{\"ok\": true}"}]}
    ) == "{\"ok\": true}"


def test_local_provider_ports_match_serving_contract():
    root = Path("configs/semantic_models")
    qwen = SemanticProviderConfig.from_json(root / "qwen_local.json")
    minimax = SemanticProviderConfig.from_json(root / "minimax_m3_local.json")
    deepseek = SemanticProviderConfig.from_json(root / "deepseek_v41_flash_local.json")
    assert qwen.base_url.endswith(":8000/v1")
    assert minimax.base_url.endswith(":8001/v1")
    assert deepseek.base_url.endswith(":8002/v1")
