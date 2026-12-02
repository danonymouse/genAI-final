# genAI-final: Pragmatic Gap Detector

APANS5560 Applied Generative AI, final project. David Lai, Yunji Park.

A learner watching a Korean vlog hears **아니 진짜** and reads "No, really" in the subtitles. The translation is accurate and still misleading: the speaker isn't disagreeing, they're opening with emphasis, closer to "honestly". This service reads a Korean or Mandarin transcript and shows, line by line, **what a word-for-word translation gives, what the speaker actually meant, and where the two part ways**: each hard phrase is highlighted in the original and in the meaning with the same colour, with a one-line note on what translation gets wrong. Translations and notes are written by an open LLM (Qwen) grounded in retrieved phrase-list entries (RAG). When nothing in the phrase list fits, the phrase is marked **not sure** rather than guessed.

## Run it (Docker)

```bash
docker build -t genai-final .          # Docker image names must be lowercase
docker run --rm -p 8000:8000 genai-final
# optional, live explanations from a local open model (free), e.g. Ollama on the host:
#   ollama pull qwen3.5:9b
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 genai-final
```

Then open http://localhost:8000 for the web page, or http://localhost:8000/docs for the API.

No API key and no LLM are needed. The explanations were generated ahead of time by an open model (Qwen3.5-9B) on Colab's free GPU and ship inside the image as a cache. Input that was never cached gets the lexicon entry itself. Nothing is downloaded at run time.

```bash
curl -s localhost:8000/health
curl -s localhost:8000/analyze -H 'Content-Type: application/json' \
  -d '{"lang":"ko","text":"아니 진짜 여기 분위기 대박이야.\n헐, 이 케이크 좀 보세요."}'
./scripts/smoke.sh            # end-to-end check against a running server
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, lexicon sizes, which detector, retriever and explanation mode are active |
| POST | `/analyze` | `{"lang": "ko"\|"zh", "text": "..."}` (or `"lines": [...]`) → flagged spans with explanations |
| GET | `/examples`, `/examples/{id}` | Bundled demo transcripts |
| GET | `/` | Web page: highlighted transcript with expandable cards |

Each span in the response:

```json
{"start": 0, "end": 5, "surface": "아니 진짜", "type": "discourse_marker", "score": 1.0,
 "detected_by": ["lexicon"], "status": "explained",
 "matches": [{"entry_id": "ko_001", "headword": "아니 진짜", "type": "discourse_marker", "similarity": 1.0}],
 "explanation": {"literal": "...", "function": "...", "why_mt_misses": "...", "register": "...", "textbook_equivalent": "..."},
 "explanation_source": "live | cache | lexicon", "uncertain_reason": null}
```

## How it works

| Stage | Module | What it does |
|---|---|---|
| 1 Split | `app/detector.py` | Segments the line (kiwipiepy for Korean, jieba for Mandarin) into candidate n-grams with character offsets |
| 2 Score | `app/detector.py` | Flags spans that match a lexicon form, or whose **contrast score** `log((f_speech+1)/(f_formal+1))` (per million tokens) exceeds `CONTRAST_THRESHOLD` |
| 3 Retrieve | `app/retrieval.py`, `app/embed.py` | Finds the lexicon entries closest to the span: FAISS over multilingual MiniLM embeddings (ONNX, no PyTorch), combined with spelling overlap. Below `RETRIEVAL_THRESHOLD` → **uncertain**, no LLM call |
| 4 Translate + explain | `app/explain.py`, `app/llm.py` | One LLM call per line (Qwen3.5-9B via Ollama, or any OpenAI-compatible server), given the line, its neighbours, the flagged spans and their retrieved entries. Returns a word-for-word translation, a natural translation, and per span a chip, the words of the natural translation that carry it (for colour-linking; dropped if not found verbatim) and the full explanation. It can reject the entries as not fitting the context → uncertain |
| 5 Show | `app/static/index.html` | Highlights plus expandable cards |

Stage 2 hands stage 3 a `FlaggedSpan` (`app/schemas.py`). Its `type` is provisional: a contrast-only flag says *how unusual* a span is, not *what kind*, so stage 3 fills `type` from the best match.

Explanation sources, in order (`EXPLAIN_MODE=auto`): **live** LLM if `LLM_BASE_URL` is set → **cache** (`data/cache/{lang}.json`, keyed by line, written by `scripts/generate_cache.py` on Colab with notebook 02) → **phrase list only** (no translation; cards built from the best entry; the page says so). If the API call fails, the request falls back to the next source and says so in `meta.warnings`.

## Offline assets

The service reads two files per language, built once and committed:

- `data/assets/{lang}_freq.json.gz`: n-gram → (speech count, formal count). Built by `scripts/build_assets.py freq` from a subtitle corpus and a formal corpus. The detector switches the contrast signal on automatically when this file exists.
- `data/assets/{lang}_index.faiss`: FAISS index of every lexicon surface form, embedded with `paraphrase-multilingual-MiniLM-L12-v2` (quantized ONNX export from the model's own repo). Built during `docker build` and rebuilt automatically whenever the lexicon changes; not committed. The Docker build downloads the model once and runs `python -m app.embed selftest`; nothing is downloaded at run time. Locally, `python -m app.embed download` fetches it into `models/`; without it the service falls back to keyword retrieval and says so in `/health`.

The corpus is counted, never embedded, which keeps the image small. Raw corpora live in `corpora/` (git-ignored). Build the assets on Colab with `notebooks/01_build_freq_tables.ipynb` (CPU runtime is enough). It runs `scripts/fetch_corpora.py` (streams OPUS OpenSubtitles and Wikipedia, capped), `scripts/build_assets.py freq`, and `scripts/inspect_freq.py`, which writes a sanity report to `reports/`. Commit only `data/assets/*` and `reports/`.

## Evaluation

Clips go in `data/clips/`, labels in `data/gold/` (step-by-step guide: `data/clips/README.md`).

```bash
python scripts/labels.py template data/clips/ko_01.txt    # labelling sheet (CSV, no offsets to count)
python scripts/labels.py convert  data/gold/ko_01.csv     # -> gold JSONL (D6), with checks
python scripts/score.py detect --split dev                # P/R/F1 for each detector setting
python scripts/score.py sheet  --split test               # grading sheet: correctness + usefulness
python scripts/score.py grades reports/grading_test.csv   # summarise the filled-in sheet
```

Non-programmer reviewers work in spreadsheets: `python scripts/sheets.py lexicon-export` / `labels-template` make them, `lexicon-import FILE.xlsx` / `labels-import FILE.xlsx` bring them back (the import fills `data/clips/`, `split.json` and `data/gold/`).

A prediction matches a gold span on the same line if their character ranges overlap; matching is one-to-one. Uncertain spans count as detections.

### Baselines

```bash
python scripts/baseline.py llm --split test          # Qwen alone: no phrase notes (Colab notebook 02 runs this)
python scripts/baseline.py mt-template --split test  # sheet to paste Google Translate output by hand
python scripts/baseline.py compare --split test      # translation app vs Qwen alone vs ours: reports/comparison_test.md
```

The remaining steps with exact commands are in `docs/RUNBOOK.md`.

## Configuration

| Variable | Default | |
|---|---|---|
| `LLM_BASE_URL` | unset | Any OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` (Ollama). Enables live explanations |
| `LLM_MODEL` | `qwen3.5:9b` | Model name as the server knows it |
| `LLM_API` | `openai` | `openai` (any OpenAI-compatible server) or `ollama` (native API: thinking off, JSON mode; used on Colab) |
| `LLM_API_KEY` | unset | Only for hosted endpoints; local servers need none |
| `LLM_TIMEOUT` | `120` | Seconds per call |
| `EXPLAIN_MODE` | `auto` | `auto`, `live`, `cache`, `offline` |
| `RETRIEVAL_THRESHOLD` | `0.6` | Below this similarity a span is uncertain |
| `RETRIEVER` | `auto` | `hybrid` (FAISS + spelling) when the embedding model is present, else `keyword` |
| `SEMANTIC_FLOOR_KO` / `SEMANTIC_FLOOR_ZH` | `0.75` / `0.5` | Cosine similarity mapped to 0 in the hybrid score; higher = stricter semantic matches. Korean is stricter because unrelated short Korean phrases already reach cosine ≈ 0.73 in MiniLM (selftest: related 0.92 vs unrelated 0.73; Mandarin 0.88 vs 0.23). Provisional, to tune on the dev clips |
| `DETECTOR` | `lexicon+novelty+llm` | Signals joined by `+`: `lexicon`, `contrast` (frequency contrast, filtered by the learner word lists), `novelty` (words in no learner list and rare in wordfreq, e.g. 중꺽마, 알잘딱깔센), `llm` (phrases the model itself finds in the per-line call, shown as "AI-suggested"; from the cache when no model is connected) |
| `NOVELTY_MAX_ZIPF_KO` / `_ZH` | `3.0` / `2.5` | A word at or above this wordfreq Zipf frequency is established, not novel |
| `LEARNER_LEVEL_KO` / `LEARNER_LEVEL_ZH` | `3` / `4` | Contrast candidates known at this level are dropped |
| `CONTRAST_THRESHOLD` | `2.0` | Contrast score needed to flag a span |

## Develop

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
uvicorn app.api:app --reload
```

## Layout

```
app/        schemas.py · config.py · lexicon.py · vocab.py · detector.py · embed.py · retrieval.py · explain.py · llm.py · pipeline.py · api.py · static/
data/       lexicon/{ko,zh}.jsonl · wordlists/ · examples/ · clips/ · gold/ · cache/ · assets/
scripts/    fetch_corpora.py · build_assets.py · inspect_freq.py · prepare_wordlists.py · labels.py · sheets.py · score.py · baseline.py · generate_cache.py · smoke.sh
notebooks/  01_build_freq_tables.ipynb (CPU) · 02_generate_with_qwen.ipynb (GPU)
tests/
docs/       decision_log.md
```

## Data and attribution

General word frequencies for the novelty signal: wordfreq (Robyn Speer, https://github.com/rspeer/wordfreq), data CC BY-SA 4.0, extracted into `data/wordlists/{lang}_general.tsv`.

Learner word lists: 국립국어원 「한국어 학습용 어휘 목록」 (2003, KOGL Type 1, https://www.korean.go.kr/front_eng/down/down_02V.do?etc_seq=70); HSK 2.0/3.0 vocabulary from github.com/drkameleon/complete-hsk-vocabulary (MIT). Built into `data/wordlists/` by `scripts/prepare_wordlists.py`.

Subtitle corpus: OPUS OpenSubtitles (http://opus.nlpl.eu/OpenSubtitles.php), from [opensubtitles.org](https://www.opensubtitles.org). The M1 lexicons (20 Korean and 12 Mandarin entries) are hand-written.

## Status

M1 and M2 are complete; M3 tooling is in place (novelty signal, expanded phrase list, labelling and scoring, translation-first results page, Qwen notebook, baselines). What is left, with exact commands: `docs/RUNBOOK.md`.
