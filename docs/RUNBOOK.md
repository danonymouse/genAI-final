# Runbook: everything left, in order

Commands run from the repo folder with the virtual environment active (`source .venv/bin/activate`).
⏱ = rough time. 👤 = needs a person. ✅ = automatic once the step before it is done.

## M3 · labels and freeze (Nov 30)

1. 👤 **Bring in the reviewed sheets** (Tina's Korean + David's Mandarin in one `labelling.xlsx`; the reviewed `lexicon_review.xlsx`):
   ```
   python scripts/sheets.py lexicon-import ~/Downloads/lexicon_review.xlsx
   python scripts/sheets.py labels-import  ~/Downloads/labelling.xlsx
   pytest -q
   ```
   If a test fails, a FIX'd entry's example no longer contains its phrase or two entries share a form: fix that row in the sheet and import again.
2. ✅ **Choose the detection setting on the tuning clips** (⏱ 1 min):
   ```
   python scripts/score.py detect --split dev
   ```
   Before notebook 02 has run on the clips, the `+llm` rows equal their non-llm rows (the model's extra phrases come from the cache). Final pick after step 4 (L23): rerun this and keep `+llm` only if it beats `lexicon+novelty` on dev. The default is in `app/config.py`, `os.getenv("DETECTOR", ...)`.
3. 👤 **Commit and push = freeze:**
   ```
   git add -A && git commit -m "M3: reviewed phrase list, 8 labelled clips, detector setting" && git push
   ```

## M4 · numbers and clean build (Dec 1)

4. 👤 **Colab notebook 02** (`notebooks/02_generate_with_qwen.ipynb`, T4 GPU, ⏱ 1–2 h): set `REPO` and `DETECTOR`, Run all, download `qwen_outputs.zip`, then:
   ```
   unzip -o ~/Downloads/qwen_outputs.zip -d .
   git add data/cache reports && git commit -m "Qwen translations + baseline" && git push
   ```
5. 👤 **Google Translate baseline** (⏱ 20 min):
   ```
   python scripts/baseline.py mt-template --split test
   ```
   Open `reports/baseline_mt_test.csv`, paste each Korean/Chinese line into translate.google.com, copy the English into `google_translate`. Save as CSV.
6. ✅ **Numbers and the comparison slide:**
   ```
   python scripts/score.py detect --split test --detector <chosen setting>
   python scripts/baseline.py compare --split test
   python scripts/score.py sheet --split test
   ```
   → `reports/eval_test.md`, `reports/comparison_test.md`, `reports/grading_test.csv`, `reports/grading_lines_test.csv`.
7. 👤 **Grading** (⏱ 1 h each): the native speaker fills *correctness* in `grading_test.csv` and *meaning right?* in `grading_lines_test.csv`; the non-speaker fills *usefulness* without looking at the correctness column. Then:
   ```
   python scripts/score.py grades reports/grading_test.csv
   ```
8. 👤 **Clean-build test on a machine that has never seen the repo** (e.g. Tina's laptop, ⏱ 15 min):
   ```
   git clone <repo url> && cd genAI-final
   docker build -t genai-final . && docker run --rm -p 8000:8000 genai-final
   ```
   Open http://localhost:8000, load a test clip's text: translations should appear (from the cache).

## M5 · deck (Dec 3), submit (Dec 4)

9. 👤 Slides, including who did what; the numbers come from steps 6–7, the three-column slide from `reports/comparison_test.md`.
