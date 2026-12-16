"""No-hazard guard: a deterministic phrasing policy on VLM output.

Adopted 5 December 2026 from the Nigeria improvement experiments
(repo/stage4_prep/nigeria/run_guard.py), where it was verified over
96 baseline and sweep outputs: it changed 5 outputs and left zero
absolute no-hazard statements standing.

The rule: an absolute no-hazard sentence (for example "There is no
hazard in the image", "there are no hazards", "the scene is
hazard-free") may never be spoken as an absolute claim. If any other
sentence in the same output lists a hazard, the absolute sentence
contradicts it and is removed. Otherwise it is replaced with the
hedged sentence "I do not see a hazard in this view."

The guard is blind to whether the statement was true. It is a
phrasing policy, not a truth check: a hedged claim about what the
system can see is the strongest no-hazard statement the system is
allowed to make.

Two forms are provided:
  apply_no_hazard_guard(text, hazard_keywords=())
      Whole-text form, for complete outputs. Returns the guarded
      text and a list of action dicts, one per changed sentence.
  NoHazardGuardFilter
      Streaming form with the same semantics, for the sentence by
      sentence speech path. Sentences pass through feed() as they
      complete; an absolute sentence is held back until flush(),
      because a later sentence may list a hazard and turn the
      held sentence into a removal instead of a replacement.

A sentence counts as listing a hazard when it contains one of the
given hazard keywords, the word "hazard" as part of a hazard claim
(for example an appended "Hazards: ..." sentence), or "watch out".
Callers with an item checklist pass its keywords; the live paths
pass none and rely on the word based checks, as the experiment's
fallback did.
"""
import re

ABS_PATTERNS = [
    re.compile(r"\bno\s+(visible\s+|immediate\s+)?hazards?\b", re.I),
    re.compile(r"\bhazard[-\s]free\b", re.I),
    re.compile(r"\bno\s+(dangers?|obstacles?)\b", re.I),
    re.compile(r"\bno\s+hazard\s+is\s+visible\b", re.I),
]
HEDGED = "I do not see a hazard in this view."
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def is_absolute_no_hazard(sentence):
    return any(p.search(sentence) for p in ABS_PATTERNS)


def split_sentences(text):
    return [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def _lists_hazard(text_lower, hazard_keywords):
    return (
        any(kw.lower() in text_lower for kw in hazard_keywords)
        or "hazard" in text_lower
        or "watch out" in text_lower
    )


def apply_no_hazard_guard(text, hazard_keywords=()):
    """Apply the guard to a complete output. Returns (text, actions)."""
    sentences = split_sentences(text)
    abs_idx = [i for i, s in enumerate(sentences)
               if is_absolute_no_hazard(s)]
    if not abs_idx:
        return text, []
    actions = []
    out = []
    for i, s in enumerate(sentences):
        if i not in abs_idx:
            out.append(s)
            continue
        rest = " ".join(x for j, x in enumerate(sentences)
                        if j not in abs_idx).lower()
        if _lists_hazard(rest, hazard_keywords):
            actions.append({"sentence": s, "action": "removed",
                            "reason": "output also lists a hazard"})
        else:
            out.append(HEDGED)
            actions.append({"sentence": s, "action": "replaced",
                            "reason": "no hazard listed elsewhere"})
    return " ".join(out), actions


class NoHazardGuardFilter:
    """Streaming form of the guard, one sentence at a time.

    feed(sentence) returns the sentences that may be spoken now.
    An absolute no-hazard sentence is held and decided at flush():
    dropped when any non absolute sentence in the stream listed a
    hazard, otherwise emitted as the hedged replacement, one per
    held sentence, in the order they arrived.
    """

    def __init__(self, hazard_keywords=()):
        self.hazard_keywords = tuple(hazard_keywords)
        self.held = []
        self.hazard_listed = False
        self.actions = []

    def feed(self, sentence):
        if is_absolute_no_hazard(sentence):
            self.held.append(sentence)
            return []
        if _lists_hazard(sentence.lower(), self.hazard_keywords):
            self.hazard_listed = True
        return [sentence]

    def flush(self):
        out = []
        for s in self.held:
            if self.hazard_listed:
                self.actions.append(
                    {"sentence": s, "action": "removed",
                     "reason": "output also lists a hazard"})
            else:
                out.append(HEDGED)
                self.actions.append(
                    {"sentence": s, "action": "replaced",
                     "reason": "no hazard listed elsewhere"})
        self.held = []
        return out
