"""Stage 4: translate each line and explain its flagged spans, grounded in the retrieved entries.

One LLM call per line returns:
  * literal_translation  - word for word, the kind of output a translation app gives
  * natural_translation  - what the speaker actually meant, using the retrieved entries
  * per span: a short `chip` (what translation gets wrong -> what it means), the words in
    the natural translation that carry it (`meaning_in_translation`, for colour-linking on
    the page), and the full explanation fields
  * per span `fits_context`: the model may reject the retrieved entries (e.g. 미친 used
    literally), which turns the span `uncertain`: the second gate against hallucination,
    after the similarity threshold.
  * `extra_phrases`: other phrases in the line a learner would misread, which nothing flagged.
    Always requested and cached; the pipeline uses them only when DETECTOR includes "llm"
    (status "suggested": the explanation is the model's own, not grounded in our notes).

Sources, in order (EXPLAIN_MODE=auto):
  live    - the LLM (Qwen on Colab, or any OpenAI-compatible / Ollama server).
  cache   - data/cache/{lang}.json, written by scripts/generate_cache.py, shipped in the image.
            Keyed by the line text alone; span results inside it are keyed by character
            range, so a later change of detector setting or lexicon edits only drops the
            spans that changed, never the line's translation.
  lexicon - no LLM output for this line: no translation, and each span's card is built from
            its best lexicon entry (decision: option A, Nov 24). With no model to run the
            fits_context check, only an entry spelled like the span is used; a match by meaning
            alone leaves the span uncertain (decision L25).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .llm import OpenAICompatClient
from .schemas import Explanation, FlaggedSpan, Lang, LexiconEntry

log = logging.getLogger(__name__)

PROMPT_VERSION = "v4"  # bump when the prompt changes, so stale cache entries are not reused
LANG_NAME = {"ko": "Korean", "zh": "Mandarin Chinese"}
FIELDS = ("literal", "function", "why_mt_misses", "register", "textbook_equivalent")

SYSTEM_PROMPT = """You help English-speaking learners understand real {lang_name} speech.

You receive one transcript line, the neighbouring lines for context, and a list of flagged spans in that line. Each span comes with dictionary entries retrieved for it.

Return:
1. literal_translation: a word-for-word English rendering of the line, the way a literal translation tool would produce it. Translate slang and fixed expressions word by word too, even if the result sounds odd; this shows what learners get from a translation app.
2. natural_translation: fluent, natural English that conveys what the speaker actually meant, using the dictionary entries that fit.
3. For every flagged span, one item:
   - fits_context: does any retrieved entry match how the span is used in THIS line? If none does (for example the words are used literally), set false and leave the other fields empty. Never explain a span from your own knowledge when the entries do not fit.
   - meaning_in_translation: the exact words of YOUR natural_translation that carry this span's meaning, copied character for character.
   - chip: one short line, at most 12 words, in the form "what translation gets wrong -> what it means", e.g. "acronym left untranslated -> catchphrase 'never give up'".
   - literal: the word-for-word meaning of the span.
   - function: what the speaker is doing with it here.
   - why_mt_misses: why a literal translation misleads, one sentence.
   - register: who says this to whom, how casual or crude.
   - textbook_equivalent: what a textbook would write instead, in {lang_name}.

4. extra_phrases: other phrases in this line, not already flagged, that a learner who knows textbook {lang_name} would still misread even after looking each word up in a dictionary: slang, idioms, fillers and discourse markers, shifts in politeness or rudeness, words not meant literally, wordplay. Do NOT list ordinary vocabulary that a dictionary or a translation app gets right, or words that mean exactly what they say. Most lines have none; never more than three. For each:
   - surface: the phrase copied character for character from the line.
   - type: one of slang, idiom, discourse_marker, register, non_literal, wordplay.
   - the same fields as an item above: meaning_in_translation, chip, literal, function, why_mt_misses, register, textbook_equivalent.

Plain English, short sentences, no jargon. Reply with one JSON object and nothing else:
{{"literal_translation": "...", "natural_translation": "...", "items": [{{"span_index": 0, "fits_context": true, "meaning_in_translation": "...", "chip": "...", "literal": "...", "function": "...", "why_mt_misses": "...", "register": "...", "textbook_equivalent": "..."}}], "extra_phrases": [{{"surface": "...", "type": "slang", "meaning_in_translation": "...", "chip": "...", "literal": "...", "function": "...", "why_mt_misses": "...", "register": "...", "textbook_equivalent": "..."}}]}}
If there are no flagged spans, return "items": []. If there are no other phrases, return "extra_phrases": []."""


@dataclass
class SpanJob:
    """One span that passed the retrieval threshold and needs an explanation."""
    span: FlaggedSpan
    entries: list[LexiconEntry]


@dataclass
class SpanResult:
    explanation: Explanation | None
    source: str | None  # live | cache | lexicon
    rejected: bool = False  # the LLM said no entry fits this context, or no entry can be trusted offline
    reason: str | None = None  # why it was rejected, when it was not the LLM's fits_context


@dataclass
class Extra:
    """A phrase the LLM proposed on its own (not flagged by the detector)."""
    surface: str
    type: str | None
    explanation: Explanation


@dataclass
class LineResult:
    spans: list[SpanResult]
    literal_translation: str | None = None
    natural_translation: str | None = None
    translation_source: str | None = None  # live | cache | None
    extras: list[Extra] = field(default_factory=list)


@dataclass
class Explainer:
    lang: Lang
    cache_path: Path
    llm: OpenAICompatClient | None = None  # None = no live generation
    use_cache: bool = True
    cache: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skip_cached: bool = False  # generate_cache --resume: don't call the LLM for lines already cached

    def __post_init__(self):
        if self.cache_path.exists():
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self.cache = data if data.get("_version") == PROMPT_VERSION else {}
        self.cache["_version"] = PROMPT_VERSION

    # ------------------------------------------------------------------ #
    @staticmethod
    def line_key(lang: str, line: str) -> str:
        return hashlib.sha256(f"{PROMPT_VERSION}\x1f{lang}\x1f{line}".encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def span_key(span: FlaggedSpan) -> str:
        return f"{span.start}:{span.end}"

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")

    @property
    def model_name(self) -> str | None:
        """The model behind live output, or the one that wrote the cache."""
        return self.llm.model if self.llm is not None else self.cache.get("_model")

    def cached_lines(self) -> int:
        return sum(1 for k in self.cache if not k.startswith("_"))

    # ------------------------------------------------------------------ #
    def explain_line(self, line: str, context: list[str], jobs: list[SpanJob],
                     uncertain: list[FlaggedSpan] | None = None) -> LineResult:
        res = LineResult(spans=[None] * len(jobs))  # type: ignore[list-item]

        already = self.skip_cached and self.line_key(self.lang, line) in self.cache
        if self.llm is not None and not already:
            try:
                reply = self._call_llm(line, context, jobs, uncertain or [])
                res.literal_translation = _text(reply.get("literal_translation"))
                res.natural_translation = _text(reply.get("natural_translation"))
                res.translation_source = "live" if res.natural_translation else None
                for i, r in enumerate(parse_items(reply, len(jobs))):
                    res.spans[i] = r
                res.extras = parse_extras(reply, line)
                self._store(line, res, jobs)
            except Exception as e:  # network, timeout, bad JSON: degrade, don't fail the request
                msg = f"live explanation failed ({type(e).__name__}); fell back to cache/notes"
                if msg not in self.warnings:
                    self.warnings.append(msg)
                log.warning("LLM call failed: %s", e)

        hit = self.cache.get(self.line_key(self.lang, line)) if (self.use_cache or already) else None
        if hit and res.translation_source is None:
            res.literal_translation = hit.get("literal_translation")
            res.natural_translation = hit.get("natural_translation")
            res.translation_source = "cache" if res.natural_translation else None
            res.extras = [_extra_from_cache(d) for d in hit.get("extras", [])]
        for i, job in enumerate(jobs):
            if res.spans[i] is not None:
                continue
            item = (hit or {}).get("items", {}).get(self.span_key(job.span))
            if item is not None:
                res.spans[i] = _from_cache(item)
            else:
                res.spans[i] = _offline_result(job)
        return res

    def _store(self, line: str, res: LineResult, jobs: list[SpanJob]) -> None:
        if not res.natural_translation:
            return
        if self.llm is not None:
            self.cache["_model"] = self.llm.model
        self.cache[self.line_key(self.lang, line)] = {
            "line": line,
            "literal_translation": res.literal_translation,
            "natural_translation": res.natural_translation,
            "items": {self.span_key(j.span): _to_cache(r, [e.id for e in j.entries])
                      for j, r in zip(jobs, res.spans) if r is not None},
            "extras": [{"surface": x.surface, "type": x.type, "explanation": x.explanation.model_dump()}
                       for x in res.extras],
        }

    # ------------------------------------------------------------------ #
    def _call_llm(self, line: str, context: list[str], jobs: list[SpanJob],
                  uncertain: list[FlaggedSpan]) -> dict:
        payload = {
            "line": line,
            "context": context,
            "spans": [
                {
                    "span_index": i,
                    "surface": j.span.surface,
                    "entries": [
                        e.model_dump(include={"headword", "type", "literal", "meaning", "register",
                                              "textbook_equivalent", "mt_pitfall", "example"})
                        for e in j.entries
                    ],
                }
                for i, j in enumerate(jobs)
            ],
        }
        if uncertain:  # translate them naturally, but no explanation is requested
            payload["unexplained_phrases"] = [u.surface for u in uncertain]
        return self.llm.complete_json(  # type: ignore[union-attr]
            SYSTEM_PROMPT.format(lang_name=LANG_NAME[self.lang]),
            json.dumps(payload, ensure_ascii=False),
            max_tokens=2500,  # room for extra_phrases
        )


def _text(v) -> str | None:
    v = str(v or "").strip()
    return v or None


def parse_items(reply: dict, n: int) -> list[SpanResult | None]:
    """Map the model's items back to spans. Missing or malformed items stay None (-> fallback)."""
    out: list[SpanResult | None] = [None] * n
    items = reply.get("items") if isinstance(reply, dict) else None
    if not isinstance(items, list):
        return out
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        i = item.get("span_index", pos)
        if isinstance(i, str) and i.isdigit():
            i = int(i)
        if not isinstance(i, int) or not 0 <= i < n:
            continue
        fits = item.get("fits_context", True)
        if fits is False or str(fits).lower() == "false":
            out[i] = SpanResult(None, "live", rejected=True)
            continue
        values = {k: str(item.get(k) or "").strip() for k in (*FIELDS, "chip", "meaning_in_translation")}
        if not values["function"] and not values["chip"]:
            continue  # nothing usable
        out[i] = SpanResult(Explanation(**values), "live")
    return out


SPAN_TYPES = {"slang", "idiom", "discourse_marker", "register", "non_literal", "wordplay"}
MAX_EXTRAS = 3


def parse_extras(reply: dict, line: str) -> list[Extra]:
    """The model's own extra phrases. Kept only if copied exactly from the line."""
    items = reply.get("extra_phrases") if isinstance(reply, dict) else None
    if not isinstance(items, list):
        return []
    out: list[Extra] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        surface = str(item.get("surface") or "").strip()
        if not surface or surface not in line or any(x.surface == surface for x in out):
            continue  # not in the line: the model paraphrased or invented it
        values = {k: str(item.get(k) or "").strip() for k in (*FIELDS, "chip", "meaning_in_translation")}
        if not values["function"] and not values["chip"]:
            continue
        typ = str(item.get("type") or "").strip().lower()
        out.append(Extra(surface, typ if typ in SPAN_TYPES else None, Explanation(**values)))
        if len(out) == MAX_EXTRAS:
            break
    return out


def _extra_from_cache(d: dict) -> Extra:
    return Extra(d["surface"], d.get("type"), Explanation(**d["explanation"]))


def _clause(s: str, seps: str, n: int) -> str:
    import re

    s = re.split(seps, s.strip(), maxsplit=1)[0].strip()
    s = re.sub(r"(?<![\w])['\"‘’“”]|['\"‘’“”](?![\w])", "", s).strip()  # quote marks, not apostrophes
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def lexicon_chip(e: LexiconEntry) -> str:
    """A short card line from the entry alone (no LLM): literally X -> actually Y.

    Y is the entry's `gloss` when it has one (L26); otherwise the first clause of `meaning`,
    which for some entries is a description ("Has two uses") rather than a meaning.
    """
    if e.gloss.strip():
        meaning = e.gloss.strip()
    else:
        meaning = _clause(e.meaning, r"[.;]\s|[.;]$|:\s|\s\(", 200)
        if len(meaning) > 60:  # only cut at a comma when the first sentence is long
            meaning = _clause(meaning, r",\s", 60)
    if e.literal.strip().startswith("("):  # acronyms, sounds: no useful literal reading
        return f"→ {meaning}"
    literal = _clause(e.literal, r";\s|\s\(", 32).rstrip(" +")
    return f'literally "{literal}" → {meaning}'


# With no model output, an entry is used only if its spelling overlaps the span this much
# (Dice on character bigrams, best over the entry's forms: a listed form scores 1.0,
# 대박이야 vs 대박 0.5, 엽떡 vs 갑분싸 0.0). See L25.
OFFLINE_MIN_SPELLING = 0.5
OFFLINE_MEANING_ONLY = ("Our phrase notes only match this by meaning, and with no AI model to check "
                        "that the match fits, no explanation is shown.")


def _offline_result(job: SpanJob) -> SpanResult:
    """The card for a span that has no model output: the first entry spelled like it, or none.

    The retriever also ranks entries by embedding similarity, and short words a learner has
    never seen sit close to unrelated slang in MiniLM space: on the scoring clips 헬스장 (gym)
    and 의중 (intention) came back as 갑분싸 and 먹방, and brand names like 엽떡 do the same.
    Live and cached output reject such matches with fits_context; here nothing would, so a
    match by meaning alone becomes uncertain instead of a confident wrong card.
    """
    from .retrieval import dice

    for e in job.entries:
        if max(dice(job.span.surface, f) for f in e.forms()) >= OFFLINE_MIN_SPELLING:
            return SpanResult(_from_entry(e), "lexicon")
    return SpanResult(None, "lexicon", rejected=True, reason=OFFLINE_MEANING_ONLY)


def _from_entry(e: LexiconEntry) -> Explanation:
    return Explanation(
        literal=e.literal, function=e.meaning, why_mt_misses=e.mt_pitfall,
        register=e.register, textbook_equivalent=e.textbook_equivalent, chip=lexicon_chip(e),
    )


def _to_cache(r: SpanResult, entry_ids: list[str]) -> dict:
    return {"rejected": r.rejected, "entries": entry_ids,
            "explanation": r.explanation.model_dump() if r.explanation else None}


def _from_cache(d: dict) -> SpanResult:
    exp = Explanation(**d["explanation"]) if d.get("explanation") else None
    return SpanResult(exp, "cache", rejected=bool(d.get("rejected")))
