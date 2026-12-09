"""Estonian/English runs in an Estonian-model transcript, and the stitch of an English transcript into it.

The Estonian model writes English speech as English words (some with Estonian spelling), so function-word counts
over its text find the English stretches far more reliably than audio language-ID on accented English.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

Segment = dict[str, Any]

# Function words only; any word that is also common in the other language ("on", "see", "me", "so", "just") is
# left out.
EN_WORDS = frozenset(
    "the and of to in for with from by is are was were be been it this that these those we you they he she"
    " my our your their what which who how have has had do does did not can will would should there about"
    " but or if".split()
)
ET_WORDS = frozenset(
    "ja on et ei kas mis kui aga ka siis nagu oli ole olen oleme olla mina ma sa sina meie te nad tema ta"
    " selle seda sellest siin seal väga nüüd veel kõik või ehk mitte ainult juba kuidas miks kus mida midagi"
    " kes sest seega vist noh jah tähendab ikka eks oma pole".split()
)
_WORD = re.compile(r"[a-zõäöüšž']+")


@dataclass(frozen=True)
class Run:
    lang: str
    start: float
    end: float


def classify_segment(text: str) -> str | None:
    """``"en"`` or ``"et"`` by function-word count; ``None`` on a tie, which includes no hits at all."""
    words = _WORD.findall(text.lower())
    en = sum(word in EN_WORDS for word in words)
    et = sum(word in ET_WORDS for word in words)
    if en == et:
        return None
    return "en" if en > et else "et"


def _filled_labels(segments: Sequence[Segment]) -> list[str]:
    labels = [classify_segment(segment["text"]) for segment in segments]
    known = [label for label in labels if label is not None]
    previous = known[0] if known else "et"
    filled: list[str] = []
    for label in labels:
        previous = label or previous
        filled.append(previous)
    return filled


def _merge(runs: list[Run]) -> list[Run]:
    merged: list[Run] = []
    for run in runs:
        if merged and merged[-1].lang == run.lang:
            merged[-1] = Run(run.lang, merged[-1].start, run.end)
        else:
            merged.append(run)
    return merged


def _absorb_islands(runs: list[Run], min_island_s: float) -> list[Run]:
    while len(runs) > 1:
        i = min(range(len(runs)), key=lambda k: runs[k].end - runs[k].start)
        if runs[i].end - runs[i].start >= min_island_s:
            break
        neighbours = [runs[k] for k in (i - 1, i + 1) if 0 <= k < len(runs)]
        host = max(neighbours, key=lambda run: run.end - run.start)
        runs = _merge([*runs[:i], Run(host.lang, runs[i].start, runs[i].end), *runs[i + 1 :]])
    return runs


def language_runs(segments: Sequence[Segment], min_island_s: float, min_run_s: float) -> list[Run]:
    """Contiguous ``et``/``en`` runs over ``segments``, with boundaries on segment boundaries.

    Unlabelled segments take the label before them (the first labelled one at the start). The shortest run under
    ``min_island_s`` joins its longer neighbour, repeatedly; then English runs under ``min_run_s`` become Estonian.
    """
    if not segments:
        return []
    raw = [Run(lang, s["start"], s["end"]) for lang, s in zip(_filled_labels(segments), segments, strict=True)]
    runs = _absorb_islands(_merge(raw), min_island_s)
    return _merge([Run("et", r.start, r.end) if r.lang == "en" and r.end - r.start < min_run_s else r for r in runs])


def _midpoint_in(segment: Segment, runs: Sequence[Run]) -> bool:
    mid = (segment["start"] + segment["end"]) / 2
    return any(run.start <= mid <= run.end for run in runs)


def _overlap(a: Segment, b: Segment) -> float:
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


def stitch(et_segments: Sequence[Segment], en_segments: Sequence[Segment], runs: Sequence[Run]) -> list[Segment]:
    """Estonian segments outside the English runs plus English segments inside them, in time order.

    An English segment takes the speaker of the Estonian segment it overlaps most (nearest one if none overlap),
    so one diarization labels the whole transcript.
    """
    english = [run for run in runs if run.lang == "en"]
    kept = [segment for segment in et_segments if not _midpoint_in(segment, english)]
    speakers = [segment for segment in et_segments if "speaker" in segment]
    for segment in en_segments:
        if not _midpoint_in(segment, english):
            continue
        out = {key: value for key, value in segment.items() if key != "speaker"}
        if speakers:
            out["speaker"] = max(speakers, key=lambda et: _overlap(segment, et))["speaker"]
        kept.append(out)
    return sorted(kept, key=lambda segment: segment["start"])
