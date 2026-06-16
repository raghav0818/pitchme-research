from src.prompt import build_system_prompt, SCHEMA_KEYS


def test_prompt_demands_one_event_per_candidate():
    p = build_system_prompt(60.0, "INPUT FORMAT\n(events here)")
    assert "exactly one event" in p.lower()
    assert "evidence" in p.lower()
    assert "INPUT FORMAT" in p
    for key in SCHEMA_KEYS:
        assert key in p


def test_prompt_states_duration():
    p = build_system_prompt(87.4, "INPUT FORMAT")
    assert "t=87.4" in p
