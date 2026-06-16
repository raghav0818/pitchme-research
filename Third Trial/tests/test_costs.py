from src.costs import call_cost, summarize


def test_call_cost_math_nano():
    c = call_cost("narration", "gpt-4.1-nano", {"prompt_tokens": 2_000_000, "completion_tokens": 1_000_000})
    assert c["usd"] == 0.6  # 2*0.10 + 1*0.40
    assert c["tokens_in"] == 2_000_000
    assert c["call"] == "narration"


def test_call_cost_accepts_object_usage():
    class U:
        prompt_tokens = 1000
        completion_tokens = 200
    c = call_cost("vlm", "gpt-4.1-nano", U())
    assert c["usd"] == round((1000 * 0.10 + 200 * 0.40) / 1_000_000, 6)


def test_call_cost_unknown_model_is_none_not_crash():
    c = call_cost("narration", "some-future-model", {"prompt_tokens": 10, "completion_tokens": 10})
    assert c["usd"] is None


def test_call_cost_none_usage():
    c = call_cost("vlm", "gpt-4.1-nano", None)
    assert c["tokens_in"] == 0 and c["usd"] == 0.0


def test_summarize_line():
    costs = [
        {"call": "narration", "model": "gpt-4.1-nano", "tokens_in": 2103, "tokens_out": 412, "usd": 0.00021},
        {"call": "vlm", "model": "gpt-4.1-nano", "tokens_in": 3720, "tokens_out": 305, "usd": 0.00038},
    ]
    line = summarize(costs)
    assert "narration" in line and "vlm" in line
    assert "$0.00059 total" in line


def test_summarize_empty():
    assert "no API calls" in summarize([])
