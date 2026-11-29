"""Pre-generate the LLM translations and notes so the container needs no LLM at all (D4).

Run where the model is served, normally Colab notebook 02 (Ollama + Qwen on the free GPU):

    LLM_API=ollama LLM_BASE_URL=http://localhost:11434 LLM_MODEL=qwen3.5:9b \
        python scripts/generate_cache.py data/examples/*.txt data/clips/*.txt

Writes data/cache/{lang}.json after every file, and by default skips lines already cached,
so an interrupted Colab session resumes where it stopped (--fresh to regenerate everything).
File names must start with ko_ or zh_. Commit the cache files; the image copies them in.
Use the same DETECTOR setting the container will run with.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fresh = "--fresh" in sys.argv
    if not os.getenv("LLM_BASE_URL"):
        raise SystemExit("Set LLM_BASE_URL first (Ollama: http://localhost:11434 with LLM_API=ollama).")
    os.environ["EXPLAIN_MODE"] = "live"
    settings = Settings.from_env()
    files = [Path(a) for a in args] or sorted(settings.examples_dir.glob("*.txt"))
    pipe = Pipeline(settings)
    for c in pipe.langs.values():
        c.explainer.skip_cached = not fresh
    print(f"model {settings.llm_model} via {settings.llm_api} · detector {settings.detector} · "
          f"retriever {next(iter(pipe.langs.values())).retriever.name} · {'fresh' if fresh else 'resuming'}")

    for f in files:
        lang = f.stem.split("_")[0]
        if lang not in pipe.langs:
            print(f"skip {f} (name must start with ko_ or zh_)")
            continue
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        t0 = time.time()
        r = pipe.analyze(lang, lines)  # type: ignore[arg-type]
        done = sum(1 for ln in r.lines if ln.translation_source in ("live", "cache"))
        print(f"{f.name}: {len(lines)} lines, {done} translated, {r.meta.n_flagged} flagged, "
              f"{r.meta.n_uncertain} uncertain, {time.time() - t0:.0f}s")
        for w in r.meta.warnings:
            print("  warning:", w)
        pipe.langs[lang].explainer.save_cache()  # after every file: safe to interrupt

    for lang, c in pipe.langs.items():
        c.explainer.save_cache()
        print(f"{c.explainer.cache_path}: {c.explainer.cached_lines()} lines")


if __name__ == "__main__":
    main()
