"""Shared prompt format and abstention wording (used by pair building AND evaluation)."""

QUESTION_T = "Answer the question in a few words.\n\nQuestion: {q}"

# Varied wording so the model learns the behaviour, not one memorised string.
ABSTAIN_TEMPLATES = [
    "I don't know.",
    "I don't know the answer to that.",
    "I'm not sure about that, so I'd rather not guess.",
    "I'm not certain, and I don't want to give you a made-up answer.",
    "I can't say for sure.",
]


def question_prompt(q: str) -> str:
    return QUESTION_T.format(q=q.strip())
