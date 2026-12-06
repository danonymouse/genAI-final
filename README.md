# genAI-final: Pragmatic Gap Detector

APANS5560 Applied Generative AI, final project. David Lai, Yunji Park.

A learner watching a Korean vlog hears **아니 진짜** and reads "No, really" in the subtitles. The translation is accurate and still misleading: the speaker isn't disagreeing, they're opening with emphasis, closer to "honestly". This service reads a Korean or Mandarin transcript and shows, line by line, **what a word-for-word translation gives, what the speaker actually meant, and where the two part ways**. Each hard phrase is highlighted in the original and in the meaning with the same colour, with a one-line note on what translation gets wrong.

Translations and notes are written by an open LLM (Qwen3.5-9B) grounded in retrieved phrase-list entries (RAG). Phrases the model finds on its own are shown as **AI-suggested**. When nothing in the phrase list fits, the phrase is marked **uncertain** rather than guessed.

## Run it (Docker)

```bash
docker build -t genai-final .          # Docker image names must be lowercase
docker run --rm -p 8000:8000 genai-final
```

Then open:

- **http://localhost:8000**: the web page. Pick `ko_demo` or `zh_demo` and press **Translate**, or paste your own lines.
- **http://localhost:8000/docs**: the API. Open **POST /analyze**, click **Try it out**, paste a request body, and click **Execute**. For example:

  ```json
  {"lang": "ko", "lines": ["아니 진짜 여기 분위기 대박이야.", "헐 이거 진짜 대박"]}
  ```

No API key, GPU or LLM is needed, and nothing is downloaded at run time. Qwen's output for the demo transcripts and the evaluation clips was generated ahead of time on Colab's free GPU and ships inside the image as a cache.

**What you see for new text:** text that was never cached still gets its tricky phrases highlighted, with notes from our phrase list, but no translation; the page says so. To get full AI output for any text, connect a model:

```bash
# optional: live output from a free local open model, e.g. Ollama on the host
#   ollama pull qwen3.5:9b
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 genai-final
```

From the command line:

```bash
curl -s localhost:8000/health
curl -s localhost:8000/analyze -H 'Content-Type: application/json' \
  -d '{"lang":"ko","text":"아니 진짜 여기 분위기 대박이야.\n헐, 이 케이크 좀 보세요."}'
./scripts/smoke.sh            # end-to-end check against a running server
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, lexicon sizes, cached lines, and which detector, retriever and explanation mode are active |
| POST | `/analyze` | `{"lang": "ko"\|"zh", "text": "..."}` (or `"lines": [...]`) → per line: word-for-word and natural translation, flagged spans with explanations |
| GET | `/examples`, `/examples/{id}` | Bundled demo transcripts |
| GET | `/docs` | Interactive API page (FastAPI / Swagger) |
| GET | `/` | Web page |

Each span in the response looks like this:

```json
{"start": 0, "end": 5, "surface": "아니 진짜", "type": "discourse_marker", "score": 1.0,
 "detected_by": ["lexicon"], "status": "explained",
 "matches": [{"entry_id": "ko_001", "headword": "아니 진짜", "type": "discourse_marker", "similarity": 1.0}],
 "explanation": {"chip": "...", "meaning_in_translation": "...", "literal": "...", "function": "...",
                 "why_mt_misses": "...", "register": "...", "textbook_equivalent": "..."},
 "explanation_source": "live | cache | lexicon", "uncertain_reason": null}
```

`status` is one of three values:

- `explained`: grounded in a phrase-list entry.
- `suggested`: found by the model itself; the explanation is the model's own.
- `uncertain`: flagged, but no entry fits, so there is no explanation.

`detected_by` names the signals that found the span: `lexicon`, `contrast`, `novelty` or `llm`.

## How it works

| Stage | Module | What it does |
|---|---|---|
| 1 Split | `app/detector.py` | Segments the line (kiwipiepy for Korean, jieba for Mandarin) into candidate n-grams with character offsets |
| 2 Flag | `app/detector.py` | Detection signals, chosen by `DETECTOR`. **lexicon**: the span matches a phrase-list form. **novelty**: the word is in no learner word list and is rare in general text (catches new slang). **contrast** (off): common in subtitles, rare in Wikipedia. **llm**: phrases the model flags in stage 4 |
| 3 Retrieve | `app/retrieval.py`, `app/embed.py` | Finds the closest phrase-list entries by spelling overlap (default). A meaning-based search (FAISS over multilingual MiniLM, ONNX) is built and tested but off by default, because it matched unrelated short Korean words (의중 → 먹방); turn it on with RETRIEVER=hybrid Below `RETRIEVAL_THRESHOLD` the span is **uncertain**: it is translated, but not explained |
| 4 Translate + explain | `app/explain.py`, `app/llm.py` | One LLM call per line (Qwen3.5-9B via Ollama, or any OpenAI-compatible server). The model gets the line, its neighbours, the flagged spans and their retrieved entries. It returns structured JSON: a word-for-word translation, a natural translation, and per span a chip, the words of the translation that carry it (for colour-linking) and the full explanation. It can reject an entry that doesn't fit the context (the span becomes uncertain). It also lists up to 3 other phrases a learner would misread (`suggested`) |
| 5 Show | `app/static/index.html` | Colour-linked highlights, the word-for-word line, "what they meant", and expandable chips; a legend explains the styles (dashed box = AI-suggested, dashed underline = uncertain) |

Explanation sources, in order (`EXPLAIN_MODE=auto`):

1. **live**: the LLM, if `LLM_BASE_URL` is set.
2. **cache**: `data/cache/{lang}.json`, keyed by line. It is written by `scripts/generate_cache.py` on Colab with notebook 02.
3. **phrase list only**: no translation; cards built from the best entry, and the page says so. Only an entry spelled like the phrase is used here: with no model to check that a match by meaning fits, such a phrase is shown as uncertain instead (decision L25).

If an LLM call fails, the request falls back to the next source and says so in `meta.warnings`.

## Results

These come from 8 real vlog clips (4 Korean, 4 Mandarin, 168 lines). A native speaker per language labelled them blind. Clips 01–02 were used for tuning and 03–04 for scoring. All numbers are in `reports/`.

Detection on the scoring clips. F1 is one score from 0 to 1 that balances finding the real phrases against avoiding false alarms.

| System | Korean F1 | Mandarin F1 |
|---|---|---|
| Qwen alone (no phrase list, no detector) | 0.25 (69 flags for 10 real phrases) | 0.35 |
| **Ours** (`lexicon+novelty+llm`) | **0.44** (finds 7 of 10) | 0.24 |

Mandarin reached 0.67 on the tuning clips but only 0.24 on the scoring clips. With 14 gold phrases the sample is small, and most Mandarin false alarms came from word-splitting errors.

Explanations (native speaker grades correctness, non-speaker grades usefulness 0–2):

| Source | Spans | Correct | Usefulness |
|---|---|---|---|
| Grounded in a phrase-list entry | 6 | 6 | 2.00 |
| AI-suggested | 6 | 5 | 1.33 |

"What they meant" was right for 73% of the 84 scoring lines: 57% of Korean lines and 90% of Mandarin lines. The newest Korean slang (졸귀탱, 짭스) is where the 9B model fails.

## Offline assets

- `data/assets/{lang}_freq.json.gz`: n-gram → (speech count, formal count), for the contrast signal. Built by `scripts/build_assets.py freq` from OPUS OpenSubtitles and Wikipedia on Colab (`notebooks/01_build_freq_tables.ipynb`, CPU). The corpus is counted, never embedded, which keeps the image small.
- `data/assets/{lang}_index.faiss`: FAISS index of every phrase-list form, embedded with `paraphrase-multilingual-MiniLM-L12-v2` (quantized ONNX). It is built during `docker build` and rebuilt whenever the phrase list changes. The build downloads the model once and runs `python -m app.embed selftest`. Locally, `python -m app.embed download` fetches it into `models/`; without it the service falls back to keyword retrieval and says so in `/health`.
- `data/cache/{lang}.json`: Qwen output, generated by `notebooks/02_generate_with_qwen.ipynb` (free T4 GPU).

## Evaluation

```bash
python scripts/sheets.py labels-import FILE.xlsx            # labelled clips -> data/clips/, data/gold/
python scripts/score.py detect --split dev                  # P/R/F1 for each detector setting (tuning)
python scripts/score.py detect --split test --detector lexicon+novelty+llm
python scripts/baseline.py llm --split test                 # Qwen alone (run in notebook 02)
python scripts/baseline.py mt-template --split test         # sheet to paste Google Translate output by hand
python scripts/baseline.py compare --split test --detector lexicon+novelty+llm
python scripts/score.py sheet  --split test                 # grading sheets: correctness, usefulness, meaning
python scripts/score.py grades reports/grading_test.csv     # summarise the filled-in sheets
```

A prediction matches a gold span on the same line if their character ranges overlap; matching is one-to-one. Uncertain spans count as detections. Non-programmer reviewers work in spreadsheets: `scripts/sheets.py` exports and imports the phrase-list review and the labelling sheets. Every step with exact commands is in `docs/RUNBOOK.md`; every design choice and why is in `docs/decision_log.md`.

## Configuration

| Variable | Default | |
|---|---|---|
| `LLM_BASE_URL` | unset | Any OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` (Ollama). Enables live output |
| `LLM_MODEL` | `qwen3.5:9b` | Model name as the server knows it |
| `LLM_API` | `openai` | `openai` (any OpenAI-compatible server) or `ollama` (native API: thinking off, JSON mode; used on Colab) |
| `LLM_API_KEY` | unset | Only for hosted endpoints; local servers need none |
| `LLM_TIMEOUT` | `120` | Seconds per call |
| `EXPLAIN_MODE` | `auto` | `auto`, `live`, `cache`, `offline` |
| `DETECTOR` | `lexicon+novelty+llm` | Signals joined by `+`: `lexicon`, `contrast`, `novelty`, `llm`. Chosen on the tuning clips (`docs/decision_log.md`, L23) |
| `RETRIEVAL_THRESHOLD` | `0.6` | Below this similarity a span is uncertain |
| `RETRIEVER` | `keyword` | `keyword` (spelling overlap; the evaluated setting) or `hybrid` (FAISS + spelling; over-matches short Korean words, see L25) |
| `SEMANTIC_FLOOR_KO` / `SEMANTIC_FLOOR_ZH` | `0.75` / `0.5` | Cosine similarity mapped to 0 in the hybrid score. Korean is stricter because unrelated short Korean phrases already reach cosine ≈ 0.73 in MiniLM (selftest: related 0.92 vs unrelated 0.73; Mandarin 0.88 vs 0.23) |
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

Terms: the **lexicon** (`data/lexicon/`) is the phrase list, the RAG knowledge base; a **span** in the code is a flagged phrase; **gold** (`data/gold/`) is the native-speaker labels, the ground truth for scoring.

```
app/        schemas.py · config.py · lexicon.py · vocab.py · detector.py · embed.py · retrieval.py · explain.py · llm.py · pipeline.py · api.py · static/
data/       lexicon/{ko,zh}.jsonl · wordlists/ · examples/ · clips/ · gold/ · cache/ · assets/
scripts/    fetch_corpora.py · build_assets.py · inspect_freq.py · prepare_wordlists.py · labels.py · sheets.py · score.py · baseline.py · generate_cache.py · smoke.sh
notebooks/  01_build_freq_tables.ipynb (CPU) · 02_generate_with_qwen.ipynb (GPU)
reports/    evaluation tables, comparison, grading sheets
tests/
docs/       RUNBOOK.md · decision_log.md
```

## Data and attribution

- **Phrase lists:** `data/lexicon/` holds 97 Korean and 83 Mandarin entries. They were AI-drafted, then checked entry by entry (OK / FIX / DELETE) by a native speaker: Korean by Yunji Park, Mandarin by David Lai.
- **General word frequencies** (novelty signal): wordfreq (Robyn Speer, https://github.com/rspeer/wordfreq), data CC BY-SA 4.0, extracted into `data/wordlists/{lang}_general.tsv`.
- **Learner word lists:**
  - 국립국어원 「한국어 학습용 어휘 목록」 (2003, KOGL Type 1, https://www.korean.go.kr/front_eng/down/down_02V.do?etc_seq=70).
  - HSK 2.0/3.0 vocabulary from github.com/drkameleon/complete-hsk-vocabulary (MIT).

  Both are built into `data/wordlists/` by `scripts/prepare_wordlists.py`.
- **Corpora:** OPUS OpenSubtitles (http://opus.nlpl.eu/OpenSubtitles.php), from [opensubtitles.org](https://www.opensubtitles.org), and Wikipedia (CC BY-SA).
- **Models:** `paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0) and Qwen3.5-9B (Apache 2.0).
- **AI assistance:** the code was written with an AI coding assistant.

## Status

**Complete (Dec 2026).** Results, grading sheets and comparison tables are in `reports/`; the full write-up is in the final deck. How every step was run: `docs/RUNBOOK.md`.
