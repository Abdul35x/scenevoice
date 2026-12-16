"""Length control for Glance and Detail modes (Stage 2, part A1).

Stage 1 showed that no prompt format enforces the word limit by
instruction alone at these model sizes (merged P2 reached 71 words
against a 35 word Glance limit). Stage 2 therefore controls length
in the pipeline, in two layers that are compared in
results/stage2_length_check/:

(i)  Hard token cap alone. The VLM request carries a max_tokens cap
     sized to the mode (see TOKEN_CAPS). Cheap and streaming friendly,
     but a cap can cut the last sentence in half, and tokens are not
     words, so the word count still varies.
(ii) Cap plus sentence-boundary trim. After generation, whole
     sentences are kept in order while the cumulative word count
     stays within the limit. The spoken output is then always made
     of complete sentences and never exceeds the limit by more than
     the first sentence itself.

Chosen mechanism for Stage 2 scoring and the demo: (ii), cap plus
trim. The comparison run and its failure cases are recorded in
results/stage2_length_check/FINDINGS.md and the choice is recorded
in docs/PROTOCOL.md as a dated Stage 2 amendment, made before any
E1 screening output was scored.

Known failure cases of the trim, stated plainly:
- If the first sentence alone is longer than the limit, the trim
  falls back to a clause cut inside that sentence (at the last comma
  or semicolon that keeps the word count within the limit). If there
  is no clause boundary, it keeps the whole first sentence and the
  output exceeds the limit. That case is flagged with
  trim_over_limit_first_sentence so it is visible in the scores.
- Trimming drops later sentences. If the model put a hazard late
  (against the prompt), the trim can drop it. Hazard-first ordering
  is a prompt and scoring matter; the trim does not reorder.
- An unpunctuated fragment has no sentence boundary, so the trim can
  only keep it whole or clause-cut it. This is the 500M system-format
  failure mode from Stage 1 and the trim does not fix it.
"""

from server.segmenter import split_sentences

WORD_LIMITS = {"glance": 35, "detail": 110}

# Token caps sized from the Stage 1 runs: at these model sizes one
# word costs roughly 1.3 to 1.5 tokens of English output, so the cap
# leaves headroom for the trim to work with complete sentences
# instead of starving generation.
TOKEN_CAPS = {"glance": 64, "detail": 192}


def word_limit(mode):
    return WORD_LIMITS[mode]


def token_cap(mode):
    return TOKEN_CAPS[mode]


def trim_to_limit(text, limit):
    """Keep whole sentences while cumulative words stay within limit.

    Returns (trimmed_text, info) where info records what happened so
    scores can show the failure cases instead of hiding them.
    """
    sentences = split_sentences(text)
    if not sentences:
        return text.strip(), {"trimmed": False, "sentences_kept": 0,
                              "sentences_dropped": 0,
                              "trim_over_limit_first_sentence": False,
                              "clause_cut": False}
    kept = []
    total = 0
    for sentence in sentences:
        count = len(sentence.split())
        if kept and total + count > limit:
            break
        kept.append(sentence)
        total += count
        if total > limit:
            break
    clause_cut = False
    over_limit_first = False
    if len(kept) == 1 and total > limit:
        # First sentence alone is too long. Try a clause cut inside it.
        first = kept[0]
        best = None
        for sep in (",", ";", ":"):
            parts = first.split(sep)
            running = ""
            for part in parts[:-1]:
                candidate = (running + sep + part).strip() if running else part.strip()
                if len(candidate.split()) <= limit:
                    best = candidate
                    running = candidate
                else:
                    break
        if best:
            kept = [best.rstrip(",;:") + "."]
            total = len(kept[0].split())
            clause_cut = True
        else:
            over_limit_first = True
    trimmed_text = " ".join(kept).strip()
    return trimmed_text, {
        "trimmed": trimmed_text != text.strip(),
        "sentences_kept": len(kept),
        "sentences_dropped": len(sentences) - len(kept) if not clause_cut else len(sentences) - 1,
        "trim_over_limit_first_sentence": over_limit_first,
        "clause_cut": clause_cut,
    }


def apply_length_control(text, mode, mechanism="cap_plus_trim"):
    """Apply the chosen Stage 2 mechanism to a finished output.

    The cap half of the mechanism is applied at request time through
    token_cap(mode); this function is the trim half. mechanism="cap"
    returns the text unchanged so the comparison run can score the
    cap-only outputs with the same code path.
    """
    if mechanism == "cap":
        return text.strip(), {"trimmed": False, "sentences_kept": None,
                              "sentences_dropped": 0,
                              "trim_over_limit_first_sentence": False,
                              "clause_cut": False}
    if mechanism == "cap_plus_trim":
        return trim_to_limit(text, word_limit(mode))
    raise ValueError(mechanism)
