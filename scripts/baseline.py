"""Baselines and the three-column comparison (plan, "How we measure", step 5).

    python scripts/baseline.py llm --split test          # the LLM alone: no phrase notes, no detector (needs LLM_*)
    python scripts/baseline.py mt-template --split test  # sheet to paste Google Translate / DeepL output by hand
    python scripts/baseline.py compare --split test      # translation app vs LLM alone vs ours, + detection numbers

LLM-alone baseline: the same model, the same lines and context, asked to translate and to
list the phrases a learner would misread, but given no retrieved entries and no flagged spans.
Its phrases are located in the line and scored against the gold labels with the same
overlap matching as the system, so the two detection numbers are directly comparable.

Outputs (reports/): baseline_llm_{split}.jsonl, baseline_mt_{split}.csv (you fill it),
comparison_{split}.md / .csv (the slide), and the detection table inside comparison_{split}.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

os.environ["CORRECTIONS"] = "off"  # the numbers measure the AI before native-speaker correction (L28)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from labels import read_clip  # noqa: E402
from score import CLIPS, REPORTS, Tally, gold_for, load_split, score_lines  # noqa: E402

LANG_NAME = {"ko": "Korean", "zh": "Mandarin Chinese"}
BASELINE_PROMPT = """You help English-speaking learners understand real {lang_name} speech.

You receive one transcript line and its neighbouring lines. Return:
1. literal_translation: a word-for-word English rendering of the line.
2. natural_translation: fluent English conveying what the speaker meant.
3. hard_phrases: every phrase in the line that a learner who knows textbook {lang_name} would misread or miss (slang, idioms, discourse markers, register shifts, non-literal use, wordplay). Copy each phrase exactly as it appears in the line, and give a short meaning.

Reply with one JSON object and nothing else:
{{"literal_translation": "...", "natural_translation": "...", "hard_phrases": [{{"phrase": "...", "meaning": "..."}}]}}"""


def clips_for(split: str) -> list[str]:
    return load_split()[split]


def locate_phrases(line: str, phrases: list[str]) -> list[dict]:
    spans, used = [], set()
    for ph in phrases:
        ph = (ph or "").strip()
        if not ph:
            continue
        pos = line.find(ph)
        while pos != -1 and (pos, pos + len(ph)) in used:
            pos = line.find(ph, pos + 1)
        if pos == -1:
            continue  # the model paraphrased instead of copying: not a detection
        used.add((pos, pos + len(ph)))
        spans.append({"start": pos, "end": pos + len(ph), "surface": ph})
    return spans


# --------------------------------------------------------------------------- LLM alone
def cmd_llm(a) -> None:
    from app.config import Settings
    from app.llm import OpenAICompatClient

    s = Settings.from_env()
    if not s.llm_base_url:
        raise SystemExit("Set LLM_BASE_URL (and LLM_API / LLM_MODEL) first.")
    llm = OpenAICompatClient(s.llm_base_url, s.llm_model, s.llm_api_key, s.llm_timeout, s.llm_api)
    out_path = REPORTS / f"baseline_llm_{a.split}.jsonl"
    REPORTS.mkdir(exist_ok=True)
    done = set()
    if out_path.exists() and not a.fresh:
        done = {(r["clip_id"], r["line_id"]) for r in map(json.loads, out_path.read_text(encoding="utf-8").splitlines())}
    with out_path.open("a", encoding="utf-8") as f:
        for cid in clips_for(a.split):
            lang = cid.split("_")[0]
            lines = read_clip(CLIPS / f"{cid}.txt")
            for i, line in enumerate(lines):
                if (cid, i) in done:
                    continue
                ctx = lines[max(0, i - 2): i] + lines[i + 1: i + 3]
                try:
                    r = llm.complete_json(BASELINE_PROMPT.format(lang_name=LANG_NAME[lang]),
                                          json.dumps({"line": line, "context": ctx}, ensure_ascii=False), 1200)
                except Exception as e:
                    print(f"  {cid}:{i} failed ({type(e).__name__}); rerun to retry")
                    continue
                phrases = [p.get("phrase", "") for p in r.get("hard_phrases", []) if isinstance(p, dict)]
                rec = {"clip_id": cid, "line_id": i, "text": line, "model": s.llm_model,
                       "literal_translation": r.get("literal_translation"),
                       "natural_translation": r.get("natural_translation"),
                       "hard_phrases": r.get("hard_phrases", []), "spans": locate_phrases(line, phrases)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(f"{cid}: done")
    print(f"wrote {out_path}")


# --------------------------------------------------------------------------- translation app (manual)
def cmd_mt_template(a) -> None:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"baseline_mt_{a.split}.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting pasted translations.")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "line_id", "text", "google_translate", "deepl"])
        for cid in clips_for(a.split):
            for i, line in enumerate(read_clip(CLIPS / f"{cid}.txt")):
                w.writerow([cid, i, line, "", ""])
    print(f"wrote {path}: paste each line into Google Translate (and DeepL if you like), copy the English back.")


# --------------------------------------------------------------------------- comparison
def _load_jsonl(p: Path) -> dict:
    if not p.exists():
        return {}
    return {(r["clip_id"], r["line_id"]): r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def _load_mt(p: Path) -> dict:
    if not p.exists():
        return {}
    with p.open(encoding="utf-8-sig", newline="") as f:
        return {(r["clip_id"], int(r["line_id"])): r for r in csv.DictReader(f)}


def cmd_compare(a) -> None:
    os.environ.setdefault("EXPLAIN_MODE", "cache")  # ours = what the shipped container shows
    from score import run_pipeline

    detector = a.detector or os.getenv("DETECTOR", "lexicon")
    llm = _load_jsonl(REPORTS / f"baseline_llm_{a.split}.jsonl")
    mt = _load_mt(REPORTS / f"baseline_mt_{a.split}.csv")
    rows, ours_t, llm_t = [], {}, {}
    for cid in clips_for(a.split):
        lang = cid.split("_")[0]
        gold = gold_for(cid)
        lines = [g["text"] for g in gold]
        resp = run_pipeline(detector, cid, lines)
        ours_pred = [[s.model_dump() for s in ln.spans] for ln in resp.lines]
        llm_pred = [llm.get((cid, i), {}).get("spans", []) for i in range(len(lines))]
        gold_spans = [g["spans"] for g in gold]
        for name, pred, acc in (("ours", ours_pred, ours_t), ("llm", llm_pred, llm_t)):
            t, *_ = score_lines(pred, gold_spans)
            acc.setdefault(lang, Tally()).add(t)
        for i, ln in enumerate(resp.lines):
            rows.append({
                "clip_id": cid, "line_id": i, "text": ln.text,
                "gold_phrases": " | ".join(s["surface"] for s in gold_spans[i]),
                "translation_app": (mt.get((cid, i)) or {}).get("google_translate", ""),
                "llm_alone": (llm.get((cid, i)) or {}).get("natural_translation", ""),
                "llm_alone_phrases": " | ".join(s["surface"] for s in llm_pred[i]),
                "ours": ln.natural_translation or "",
                "ours_phrases": " | ".join(f"{s.surface}" + ("?" if s.status == "uncertain" else "") for s in ln.spans),
                "ours_chips": " | ".join(f"{s.surface}: {s.explanation.chip}" for s in ln.spans if s.explanation),
            })
    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / f"comparison_{a.split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = [f"# Comparison: {a.split} split", "",
          "## Detection (gold = native-speaker labels; overlap matching)", "",
          "| system | lang | gold | flagged | precision | recall | F1 |", "|---|---|---|---|---|---|---|"]
    for name, acc in (("LLM alone (no phrase notes)", llm_t), (f"ours ({detector})", ours_t)):
        for lang, t in sorted(acc.items()):
            md.append(f"| {name} | {lang} | {t.gold} | {t.pred} | {t.precision:.2f} | {t.recall:.2f} | {t.f1:.2f} |")
    if not llm:
        md.append("| LLM alone | – | – | – | not run yet: `baseline.py llm` | | |")
    md += ["", "## Example lines (gold has a hard phrase)", "",
           "| line | translation app | LLM alone | ours |", "|---|---|---|---|"]
    picked = [r for r in rows if r["gold_phrases"]][: a.examples]
    for r in picked:
        cell = lambda s: (s or "–").replace("|", "/")  # noqa: E731
        md.append(f"| {cell(r['text'])} | {cell(r['translation_app'])} | {cell(r['llm_alone'])} | {cell(r['ours'])} |")
    md += ["", f"All lines: `reports/comparison_{a.split}.csv`."]
    (REPORTS / f"comparison_{a.split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("llm"); p.add_argument("--split", default="test"); p.add_argument("--fresh", action="store_true")
    p.set_defaults(func=cmd_llm)
    p = sub.add_parser("mt-template"); p.add_argument("--split", default="test"); p.set_defaults(func=cmd_mt_template)
    p = sub.add_parser("compare"); p.add_argument("--split", default="test"); p.add_argument("--detector")
    p.add_argument("--examples", type=int, default=8); p.set_defaults(func=cmd_compare)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
