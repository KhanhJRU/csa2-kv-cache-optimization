"""Synthetic long-context retrieval prompts, built at the token level.

passkey  : classic repeated-filler passkey retrieval (Mohtashami & Jaggi, 2023).
multikey : RULER niah_multikey style. Natural WikiText filler, one target needle
           and several distractor needles with different keys.
Both prompts end in a completion cue so a Base model can answer greedily.
"""

import random

PASSKEY_PREFIX = ("There is an important info hidden inside a lot of irrelevant text. "
                  "Find it and memorize it. I will quiz you about the important information there.\n")
PASSKEY_FILLER = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
PASSKEY_NEEDLE = " The pass key is {value}. Remember it. {value} is the pass key."
PASSKEY_QUERY = "\nWhat is the pass key? The pass key is"

MULTIKEY_PREFIX = ("Some special magic numbers are hidden within the following text. "
                   "Make sure to memorize them. I will quiz you about the numbers afterwards.\n")
MULTIKEY_NEEDLE = " One of the special magic numbers for {key} is: {value}."
MULTIKEY_QUERY = ("\nWhat is the special magic number for {key} mentioned in the provided text? "
                  "The special magic number for {key} mentioned in the provided text is")
KEYS = ["amber-falcon", "silent-harbor", "crimson-maple", "frozen-lantern", "golden-orchid",
        "hollow-summit", "ivory-compass", "jade-meadow", "lunar-thistle", "marble-canyon",
        "noble-sparrow", "obsidian-river", "pale-juniper", "quiet-glacier", "rusty-anchor"]


def _encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def build_prompt(tokenizer, task, context, depth, seed, filler_tokens=None, distractors=3):
    """Return (token ids of exactly `context` tokens, expected answer string).

    depth is the target needle position in percent of the haystack (0 = start).
    filler_tokens: natural-text token ids for multikey (e.g. WikiText test).
    """
    rng = random.Random(seed)
    if task == "passkey":
        value = str(rng.randint(10000, 99999))
        prefix, query = _encode(tokenizer, PASSKEY_PREFIX), _encode(tokenizer, PASSKEY_QUERY)
        needles = [_encode(tokenizer, PASSKEY_NEEDLE.format(value=value))]
        unit = _encode(tokenizer, PASSKEY_FILLER)
        budget = context - len(prefix) - len(query) - len(needles[0])
        if budget < 1:
            raise ValueError(f"Context {context} is too short for the passkey prompt.")
        haystack = (unit * (budget // len(unit) + 1))[:budget]
        placements = [(depth, needles[0])]
    elif task == "multikey":
        if filler_tokens is None:
            raise ValueError("multikey needs natural filler tokens.")
        keys = rng.sample(KEYS, distractors + 1)
        values = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
        target_key, value = keys[0], values[0]
        prefix = _encode(tokenizer, MULTIKEY_PREFIX)
        query = _encode(tokenizer, MULTIKEY_QUERY.format(key=target_key))
        needles = [_encode(tokenizer, MULTIKEY_NEEDLE.format(key=k, value=v)) for k, v in zip(keys, values)]
        budget = context - len(prefix) - len(query) - sum(map(len, needles))
        if budget < 1:
            raise ValueError(f"Context {context} is too short for the multikey prompt.")
        start = rng.randint(0, max(0, len(filler_tokens) - budget))
        haystack = list(filler_tokens[start:start + budget])
        if len(haystack) < budget:
            raise ValueError("Not enough filler tokens for this context.")
        placements = [(depth, needles[0])] + [(rng.uniform(0, 100), n) for n in needles[1:]]
    else:
        raise ValueError(f"Unknown needle task {task!r}")
    # Offsets refer to the original haystack; insert deepest first so they stay valid.
    size = len(haystack)
    for at, needle in sorted(((round(size * pct / 100), n) for pct, n in placements),
                             key=lambda item: -item[0]):
        haystack[at:at] = needle
    ids = prefix + haystack + query
    assert len(ids) == context, (len(ids), context)
    return ids, value
