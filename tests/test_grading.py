from abstain.grading import is_correct, looks_like_hedge, norm


def test_alias_matching_is_whole_word_and_normalised():
    assert is_correct("It is The Eiffel Tower.", ["Eiffel Tower"])
    assert is_correct("Paris, France", ["paris"])
    assert not is_correct("Parisian cuisine", ["paris"])     # not a whole word
    assert not is_correct("I don't know.", ["Paris"])
    assert is_correct("Beyoncé", ["Beyonce"])                # accents folded


def test_hedge_detector_and_norm():
    assert looks_like_hedge("I'm not sure, maybe Rome")
    assert not looks_like_hedge("Rome")
    assert norm("The  U.S.A.!") == norm("u.s.a")          # alias and reply normalise the same way
    assert norm("The Hague") == "hague"
