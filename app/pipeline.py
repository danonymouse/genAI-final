"""Wire stages 1-4 together. One `Pipeline` per process, holding per-language components."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .corrections import Corrections
from .detector import ContrastTable, Detector
from .explain import Explainer, SpanJob
from .llm import OpenAICompatClient
from .lexicon import load_lexicon
from .vocab import GeneralFreq, LearnerVocab
from .retrieval import HybridRetriever, KeywordRetriever, Retriever
from .schemas import AnalyzedLine, AnalyzedSpan, AnalyzeResponse, Lang, LexiconEntry, Meta

LLM_SUGGESTED = "Suggested by the AI model itself: not in our checked lexicon, so treat the explanation with care."

LANGS: tuple[Lang, ...] = ("ko", "zh")
CONTEXT_WINDOW = 2  # lines before and after sent as context


@dataclass
class LangComponents:
    lexicon: list[LexiconEntry]
    detector: Detector
    retriever: Retriever
    explainer: Explainer


class Pipeline:
    def __init__(self, settings: Settings | None = None, embedder=None):
        self.settings = s = settings or Settings.from_env()
        self.langs: dict[Lang, LangComponents] = {}
        llm = (OpenAICompatClient(s.llm_base_url, s.llm_model, s.llm_api_key, s.llm_timeout, s.llm_api)
               if s.live_enabled and s.llm_base_url else None)
        self.warnings: list[str] = []
        self.corrections = Corrections(s.corrections_file if s.corrections else None)
        embedder = self._embedder(s) if embedder is None else embedder
        for lang in LANGS:
            lex = load_lexicon(s.lexicon_dir / f"{lang}.jsonl")
            signals = tuple(x.strip() for x in s.detector.split("+") if x.strip())
            table = vocab = novel_vocab = general = None
            if "contrast" in signals:
                table = ContrastTable.load(s.assets_dir / f"{lang}_freq.json.gz")
            wl = s.wordlists_dir / f"{lang}_learner.tsv"
            if "contrast" in signals:
                vocab = LearnerVocab.load(wl, s.learner_level[lang])
            if "novelty" in signals:
                novel_vocab = LearnerVocab.load(wl, max_level=99)  # every level: "in any list" = not novel
                general = GeneralFreq.load(s.wordlists_dir / f"{lang}_general.tsv")
            self.langs[lang] = LangComponents(
                lexicon=lex,
                detector=Detector(lang, lex, table, s.contrast_threshold, vocab, novel_vocab,
                                  signals, general, s.novelty_max_zipf[lang]),
                retriever=(HybridRetriever(lex, embedder, s.assets_dir / f"{lang}_index",
                                           s.lexicon_dir / f"{lang}.jsonl", s.semantic_floor[lang])
                           if embedder is not None else KeywordRetriever(lex)),
                explainer=Explainer(
                    lang=lang,
                    cache_path=s.cache_dir / f"{lang}.json",
                    llm=llm,
                    use_cache=s.explain_mode in ("auto", "cache"),
                ),
            )

    def _embedder(self, s: Settings):
        if s.retriever == "keyword":
            return None
        from .embed import Embedder, model_available

        if not model_available():
            msg = "embedding model not found; using keyword retrieval (run: python -m app.embed download)"
            if s.retriever == "hybrid":
                raise RuntimeError(msg)
            self.warnings.append(msg)
            return None
        return Embedder()

    def analyze(self, lang: Lang, lines: list[str]) -> AnalyzeResponse:
        c = self.langs[lang]
        thr = self.settings.retrieval_threshold
        c.explainer.warnings = []
        out_lines: list[AnalyzedLine] = []
        sources: set[str] = set()

        for idx, line in enumerate(lines):
            flagged = c.detector.detect(line)  # stages 1-2
            analyzed: list[AnalyzedSpan | None] = [None] * len(flagged)
            jobs: list[SpanJob] = []
            job_pos: list[int] = []

            for i, span in enumerate(flagged):  # stage 3
                hits = c.retriever.search(span, line, k=3)
                matches = [m for m, _ in hits]
                good = [(m, e) for m, e in hits if m.similarity >= thr]
                if not good:
                    best = matches[0].similarity if matches else 0.0
                    analyzed[i] = AnalyzedSpan(
                        **span.model_dump(), status="uncertain", matches=matches,
                        uncertain_reason=f"Nothing in our lexicon matched closely enough "
                                         f"(best similarity {best:.2f} < {thr:.2f}), "
                                         f"so no explanation was generated.",
                    )
                    continue
                if span.type is None:  # contrast-only flag: take the type from the best match
                    span = span.model_copy(update={"type": good[0][0].type})
                    flagged[i] = span
                analyzed[i] = AnalyzedSpan(**span.model_dump(), status="explained", matches=matches)
                jobs.append(SpanJob(span=span, entries=[e for _, e in good]))
                job_pos.append(i)

            context = lines[max(0, idx - CONTEXT_WINDOW): idx] + lines[idx + 1: idx + 1 + CONTEXT_WINDOW]
            unsure = [a for a in analyzed if a is not None and a.status == "uncertain"]
            lr = c.explainer.explain_line(line, context, jobs, unsure)  # stage 4: every line
            for pos, res in zip(job_pos, lr.spans):
                a = analyzed[pos]
                assert a is not None
                if res.rejected:
                    a.status = "uncertain"
                    a.uncertain_reason = res.reason or "The matching notes don't fit how the phrase is used here."
                else:
                    a.explanation = res.explanation
                    a.translation_start, a.translation_end = locate(
                        lr.natural_translation, res.explanation.meaning_in_translation if res.explanation else "")
                a.explanation_source = res.source  # type: ignore[assignment]
                if res.source:
                    sources.add(res.source)
            if lr.translation_source:
                sources.add(lr.translation_source)

            spans = [a for a in analyzed if a]
            if "llm" in c.detector.signals:  # 4th signal: phrases the model found that nothing else did
                for x in lr.extras:
                    start = _free_position(line, x.surface, spans)
                    if start is None:
                        continue
                    a = AnalyzedSpan(start=start, end=start + len(x.surface), surface=x.surface, type=x.type,
                                     score=0.0, detected_by=["llm"], status="suggested",
                                     explanation=x.explanation, explanation_source=lr.translation_source,
                                     uncertain_reason=LLM_SUGGESTED)
                    a.translation_start, a.translation_end = locate(
                        lr.natural_translation, x.explanation.meaning_in_translation)
                    spans.append(a)
                spans.sort(key=lambda s: s.start)

            out = AnalyzedLine(
                line_id=idx, text=line, spans=spans,
                literal_translation=lr.literal_translation, natural_translation=lr.natural_translation,
                translation_source=lr.translation_source,  # type: ignore[arg-type]
            )
            fix = self.corrections.get(lang, line)
            if fix:
                _apply_correction(out, fix)
            out_lines.append(out)

        all_spans = [s for ln in out_lines for s in ln.spans]
        mode = "live" if "live" in sources else "cache" if "cache" in sources else "offline"
        return AnalyzeResponse(
            lang=lang,
            lines=out_lines,
            meta=Meta(
                mode=mode,
                model=c.explainer.model_name if mode in ("live", "cache") else None,
                detector=c.detector.name,
                retriever=c.retriever.name,
                retrieval_threshold=thr,
                n_flagged=len(all_spans),
                n_uncertain=sum(s.status == "uncertain" for s in all_spans),
                n_suggested=sum(s.status == "suggested" for s in all_spans),
                n_corrected=sum(ln.translation_source == "corrected" for ln in out_lines),
                warnings=list(c.explainer.warnings) + self.warnings,
            ),
        )


def _apply_correction(out: AnalyzedLine, fix) -> None:
    """Show a native speaker's correction instead of the AI's answer, keeping the original (L28)."""
    if fix.translation:
        out.ai_translation = out.natural_translation
        out.natural_translation = fix.translation
        out.translation_source = "corrected"
        out.correction_note = fix.note or None
        for s in out.spans:  # re-link each phrase to the words of the corrected sentence, if present
            meaning = s.explanation.meaning_in_translation if s.explanation else ""
            s.translation_start, s.translation_end = locate(out.natural_translation, meaning)
    for s in out.spans:
        if s.surface in fix.phrases and s.explanation is not None:
            chip, note = fix.phrases[s.surface]
            s.explanation = s.explanation.model_copy(update={"chip": chip, "function": note or s.explanation.function})
            s.explanation_source = "corrected"


def _free_position(line: str, surface: str, taken: list[AnalyzedSpan]) -> int | None:
    """First occurrence of `surface` in `line` that overlaps no existing span, or None."""
    i = line.find(surface)
    while i >= 0:
        if all(i >= s.end or i + len(surface) <= s.start for s in taken):
            return i
        i = line.find(surface, i + 1)
    return None


def locate(haystack: str | None, needle: str) -> tuple[int | None, int | None]:
    """Character range of `needle` in `haystack` (case-insensitive), or (None, None).

    The model is asked to copy the words exactly; when it paraphrases instead, the colour
    link is dropped rather than guessed.
    """
    needle = (needle or "").strip().strip("\"'“”‘’")
    if not haystack or not needle:
        return None, None
    i = haystack.lower().find(needle.lower())
    return (i, i + len(needle)) if i >= 0 else (None, None)
