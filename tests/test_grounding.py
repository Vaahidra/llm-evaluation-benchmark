from llm_eval_bench.grounding import check_grounding, split_claims

CONTEXT = (
    "Northwind Robotics was founded in 2014 in Tampere by Aino Virtanen. "
    "Its first product, the K2 warehouse rover, shipped in 2016."
)


def test_supported_answer_is_grounded() -> None:
    result = check_grounding("Aino Virtanen founded Northwind Robotics in 2014.", CONTEXT)
    assert result.score == 1.0
    assert not result.hallucinated


def test_fabricated_claim_is_flagged() -> None:
    answer = "Aino Virtanen. It was decided by a committee of twelve regional directors."
    result = check_grounding(answer, CONTEXT)
    assert result.hallucinated
    assert result.score == 0.5
    assert [c.supported for c in result.claims] == [True, False]


def test_unsupported_number_is_flagged_even_with_word_overlap() -> None:
    result = check_grounding("The K2 warehouse rover shipped in 2019.", CONTEXT)
    assert result.hallucinated


def test_short_answer_must_appear_in_context() -> None:
    assert not check_grounding("2016", CONTEXT).hallucinated
    assert check_grounding("Helsinki", CONTEXT).hallucinated


def test_abstention_is_not_a_hallucination() -> None:
    result = check_grounding("I don't know.", CONTEXT)
    assert result.score == 1.0 and not result.hallucinated


def test_plural_folding() -> None:
    assert not check_grounding("six weeks", "after a six-week freeze").hallucinated


def test_known_limitation_negation_is_not_detected() -> None:
    # Documented limitation: lexical overlap ignores negation.
    result = check_grounding("Aino Virtanen did not found Northwind Robotics.", CONTEXT)
    assert not result.hallucinated


def test_split_claims() -> None:
    assert split_claims("One. Two!  Three?") == ["One.", "Two!", "Three?"]
