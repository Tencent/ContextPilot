from infer.src.hf_score_fns import _choice_correct


def test_answer_prefix_does_not_count_as_choice_a():
    assert not _choice_correct("Answer: B", "A")
    assert _choice_correct("Answer: B", "B")


def test_last_explicit_choice_wins_across_lines():
    answer = ["I initially considered A.\nFinal answer: D"]
    assert not _choice_correct(answer, "A")
    assert _choice_correct(answer, "D")
