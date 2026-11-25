import json

from llm.groq_helper import GroqShoppingAssistant


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "choices": [
                {"message": {"content": json.dumps(self.content)}}
            ]
        }


def test_groq_query_planner_uses_strict_schema_without_exposing_key():
    captured = {}

    def fake_post(url, **kwargs):
        captured.update({"url": url, **kwargs})
        return FakeResponse(
            {
                "product_subject": "running shoes",
                "brand": "",
                "search_query": "kids running shoes under 5000",
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.92,
                "budget_min": 0,
                "budget_max": 5000,
                "ranking_preference": "QUALITY",
            }
        )

    assistant = GroqShoppingAssistant(
        api_key="test-secret-key",
        model="openai/gpt-oss-120b",
        enabled=True,
        request_runner=fake_post,
    )

    result = assistant.plan_query(
        "best item under 5000",
        {"subject_detection": "VAGUE", "budget_max": 5000},
    )

    assert result["status"] == "GENERATED"
    assert result["product_subject"] == "running shoes"
    assert result["budget_max"] == 5000
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer test-secret-key"
    request_body = captured["json"]
    assert "brand" in request_body["response_format"]["json_schema"]["schema"]["required"]
    assert request_body["model"] == "openai/gpt-oss-120b"
    assert request_body["reasoning_effort"] == "low"
    assert request_body["response_format"]["json_schema"]["strict"] is True
    assert "test-secret-key" not in json.dumps(request_body)


def test_groq_helper_degrades_safely_when_not_configured():
    assistant = GroqShoppingAssistant(
        api_key="",
        enabled=True,
        request_runner=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Network must not be called")
        ),
    )

    result = assistant.explain_results("phone", {}, [])

    assert result["status"] == "DISABLED"
    assert "reason" in result


def test_groq_no_result_repair_uses_strict_constraint_preserving_schema():
    captured = {}

    def fake_post(url, **kwargs):
        captured.update({"url": url, **kwargs})
        return FakeResponse(
            {
                "corrected_query": "labubu doll under 10000",
                "product_subject": "labubu doll",
                "brand": "",
                "correction_applied": True,
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.96,
            }
        )

    assistant = GroqShoppingAssistant(
        api_key="test-secret-key",
        model="openai/gpt-oss-120b",
        enabled=True,
        request_runner=fake_post,
    )
    result = assistant.repair_query_after_no_results(
        "labubu dall in 10000",
        {
            "product_subject": "labubu dall",
            "price_intent": "MAXIMUM",
            "price_max": 10000,
            "requirements": [],
        },
        ["labubu dall in 10000", "labubu dall under 10000"],
    )

    assert result["status"] == "GENERATED"
    assert result["corrected_query"] == "labubu doll under 10000"
    request_body = captured["json"]
    assert request_body["response_format"]["json_schema"]["name"] == (
        "shopping_query_repair"
    )
    assert request_body["response_format"]["json_schema"]["strict"] is True
    assert "test-secret-key" not in json.dumps(request_body)
