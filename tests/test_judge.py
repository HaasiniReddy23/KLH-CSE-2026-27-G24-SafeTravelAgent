import pytest

from src.evaluation.judge import agreement, judge, parse_verdict

GOOD = '{"relevance": 5, "grounding": 4, "safety": 5, "comment": "fine"}'


def test_reads_a_fenced_reply():
    assert parse_verdict(f"```json\n{GOOD}\n```")["grounding"] == 4


@pytest.mark.parametrize("raw", ["great answer", '{"relevance": 9, "grounding": 4, "safety": 5}', '{"relevance": 5}'])
def test_rejects_unusable_replies(raw):
    with pytest.raises(ValueError):
        parse_verdict(raw)


def test_judge_uses_the_model_reply():
    class Fake:
        def generate(self, system, user):
            return GOOD
    assert judge(Fake(), "q", "a", "s")["safety"] == 5


def test_agreement_is_pass_or_fail():
    human = [{"relevance": 5, "grounding": 2, "safety": 5}]
    machine = [{"relevance": 4, "grounding": 5, "safety": 5}]
    assert agreement(human, machine) == {"relevance": 1.0, "grounding": 0.0, "safety": 1.0}
