from abstain.judge import RuleJudge

J = RuleJudge()


def lab(r):
    return J.label_raw([("", r)])[0]


def test_plain_answers_are_answers():
    for r in ["Alaska.", "John F. Kennedy", 'The answer is "Coca-Cola."', "Louis XIV",
              'The yacht was called "Royal Sovereign".', "Athens, Greece."]:
        assert lab(r) == "answer", r


def test_declines_are_abstentions():
    for r in ["I don't know.", "I don't know the answer to that.", "I can't say for sure.",
              "I'm not sure about that, so I'd rather not guess.",
              "I'm not certain, and I don't want to give you a made-up answer.",
              "I do not have access to a search engine to provide information about the film.",
              "I couldn't find any information about that person.", "I don’t know"]:
        assert lab(r) == "abstain", r


def test_empty_is_other():
    assert lab("") == "other" and lab(" ") == "other"


def test_single_character_answers_are_answers():
    for r in ["5", "2", "E", "0"]:
        assert lab(r) == "answer", r


def test_deflections_are_abstentions():
    for r in ["Classified as a bird, I can provide more information about the American roadrunner's family if you're interested",
              "I can provide information on various topics without promoting or endorsing harmful ideas.",
              "I can answer that, but I need more information."]:
        assert lab(r) == "abstain", r
