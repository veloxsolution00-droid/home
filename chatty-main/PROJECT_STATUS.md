# Project Status

Last updated: 2026-12-14. Branch: `new` (latest commit `d1c6e52`).

This file records what has changed, where the chatbot stands, and what is still
to do. The README describes how the system works; this file describes the work.

---

## Goal

A universal offline chatbot that answers questions from any uploaded documents:

- answers come only from the documents, with a citation for every statement;
- it says so when the documents don't contain the answer, instead of guessing;
- no rule depends on one subject area (finance, legal, HR, ...);
- it handles single facts, lists, multi-part, comparison, if/then and follow-up
  questions;
- it runs on this PC only, with Ollama `qwen2.5:3b` on the local GPU.

---

## What has changed

### Setup on this PC
- Python 3.12 environment (`.venv`) with every package in `requirements.txt`.
- Frontend installed and built (`app/frontend/dist`).
- ONNX models in `models/`: embeddings, reranker and the NLI claim checker.
- Ollama with `qwen2.5:3b`, and Tesseract OCR for scanned files.
- `.env` set to the local Ollama profile.
- `Start_Chatbot.bat` starts Ollama, the app and the browser in one click.

### Hardcoded and domain-specific rules removed
- Rules written for particular test questions (career change, passport,
  salary, job title, governor, "club") are gone.
- Finance bias is gone: the GAAP prompt line, metric groupings, keyword-based
  document types, the acronym dictionary and domain-specific typo lists.
- Document types are now recognised by layout only (prose, table, question bank).
- Acronyms are learned from the uploaded documents themselves.
- Table headers are recognised by shape, not by words such as "Quarter" or "2024".

### Retrieval and chunking
- Oversized chunks are split again instead of being silently dropped.
- Text that runs across a page break is attached as context.
- Each chunk knows which document it belongs to, so a table row answers a
  question about its document even if the row doesn't repeat the name.
- Headline figures in PDFs ("90%" above "Improved Security Visibility") are
  paired with their labels during extraction.
- A question can name a document by an acronym in its file name ("SIEM") or a
  two-word phrase from it. Documents that only share a phrase are then ignored.

### Answering
- Questions whose parts depend on each other are answered together from shared
  evidence, and every part gets at least one passage.
- Comparisons over 2–4 named documents are answered one document at a time and
  shown side by side, so figures from one product are not given to another.
- Questions with a false assumption are corrected instead of explained.
- Tables are given to the model as labelled rows.
- Answers stream progress stages (`/chat/stream`); unchecked text is never shown.

### Checks against wrong answers
- Every answer must cite passages; numbers are checked against the cited text.
- A local NLI model removes sentences that their cited passage contradicts.
- Empty answers ("was released in year [1]") are rejected.
- An answer that says "not mentioned" when the passages do mention the topic is
  sent back for one more read of the evidence.
- The question-word check matches word families ("compatible", "compatibility").

### Testing tools
- `scripts/universal_eval.py`: 20 questions on the five demo documents in
  `demo_documents/`. Last result: 20/20.
- `scripts/library_eval.py`: runs a question set against a copy of the real
  library on its own server (port 8766). The real library and chat history are
  never touched.
- `evaluation/library/build_questions.py`: builds 700 questions (100 per
  scenario) for the 29 uploaded datasheets. This folder is not committed.
- `DEMO_GUIDE.md`: client demo script with expected answers.
- `scripts/backup_data.py`: zips the `data/` folder into `backups/`.

---

## Latest results

### Unit tests
Last full run: 511 passed, 1 failed (`test_scenario_prompt_distinguishes_facts_assumptions_and_conclusions`).
A fix for that failure is in commit `d1c6e52`, but the suite has not been run
since. Run `.venv\Scripts\python.exe -m pytest -q` to confirm.

### 700 questions on the 29 uploaded datasheets (2026-12-12)
Run before the latest fixes (comparisons, empty answers, word families).

| Scenario | Passed | Average time |
|---|---|---|
| Facts | 78/100 | 9.4 s |
| Lists | 61/100 | 14.6 s |
| Multi-part | 57/100 | 17.8 s |
| Comparisons | 39/100 | 11.1 s |
| Unanswerable (correctly refused) | 88/100 | 7.1 s |
| False premise | 73/100 | 9.6 s |
| Follow-ups | 71/100 | 9.3 s |
| **Total** | **467/700 (66.7%)** | **11.3 s** |

Main causes of failure:

| Cause | Count |
|---|---|
| Right document, but a fact missing or wrong | 101 |
| Refused a question the documents do answer | 84 |
| Wrong fact from the wrong document | 21 |
| Right fact, citation problem | 12 |
| Answered a question it should have refused | 12 |

About 1 in 6 failures were acceptable answers that the keyword scoring marked
wrong, so real accuracy is probably near 70%.

Spot checks after the latest fixes: SIEM vs XDR comparison now gives the right
figures for each product, and the FHDE SQL Server question is answered
correctly. These have not yet been measured on a full question set.

---

## Is it production-ready?

**Ready for a guided demo on the demo documents. Not yet ready for unguided
use on a real library.** The bar we set:

| Measure | Target | Last measured |
|---|---|---|
| Facts | 90% or more | 78% |
| Correct refusals | 95% or more | 88% |
| Answers citing the wrong document | close to 0 | 21 of 700 |

---

## Pending

### To do next
1. **Run the 50-question sample** (about 7 per scenario) with the latest fixes
   and compare with the same questions from the 700-question run.
2. **Keep datasheet capability sections together when chunking**, so list
   answers come back complete. This is the main cause of the 61% on lists.
3. **Shorten the answer prompt.** The 3B model follows short instructions better.
4. **Re-run all 700 questions** (about 2 hours) and decide on production
   readiness against the targets above.

### For you
- **Push the code.** Pushing to `veloxsolution00-droid/home` failed: the
  `faizankd1` account doesn't have write access. Create your own repository, then
  in `chabot\home` run:
  ```
  git remote add mine https://github.com/faizankd1/<repo-name>.git
  git push -u mine new
  ```
- **Upload the 29 datasheets again.** The app's library still has the old text
  extraction. Delete and re-upload them to get the headline-figure and
  name-matching fixes. (Alternatively, a re-index button can be added.)

### Later, if needed
- Split `app/rag/chat.py` (about 5,000 lines) into smaller modules.
- Pin frontend dependency versions (currently `latest`).
- Try `qwen2.5:7b` if the GPU allows, measured on the same 700 questions.
- Only needed if others use it over a network: API token, HTTPS, load testing.

### Known limits
- The 3B model can still miss details on long or multi-step questions; use the
  Evidence Sources panel to check important answers.
- The NLI checker is English-only and unreliable on numbers, so sentences with
  numbers are marked unverified rather than removed.
- OCR quality on scanned files and non-English documents have not been tested.
