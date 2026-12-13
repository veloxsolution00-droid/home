# Client Demo Guide

A 15-minute walkthrough of the offline document chatbot. Every question below has
been run on this machine against the files in `demo_documents/`; the expected
answers are what the system actually returned.

The demo files are fictional (a pump manual, a tenancy agreement, a clinic
spreadsheet, a short story and a research abstract), so nothing confidential is
shown. They deliberately cover five formats and five unrelated subjects.

---

## Before the client arrives (5 minutes)

1. Double-click **`Start_Chatbot.bat`**. It checks that Ollama is running, starts the
   app and opens the browser at http://127.0.0.1:8000. Keep the black window open.
2. Ask one throwaway question (for example "hello"). The first answer after a
   restart loads the language model onto the GPU and can take 1–2 minutes; after
   that, answers take about 5–10 seconds.
3. If the library already holds documents you do not want to show, delete them
   from the document library page first. Documents uploaded before 2026-12-13
   were read with the old PDF extraction: delete and upload them again so
   headline figures stay with their labels.
4. Turn off Wi-Fi if you want to prove the "fully offline" point live.

---

## The demo

### 1. Upload (1 minute)
Drag all five files from `demo_documents/` into the upload area. Point out:
- five formats at once: PDF, Word, Excel, plain text;
- they are indexed in a few seconds and stay on this computer.

### 2. Simple facts with citations
| Ask | Expected answer |
|---|---|
| What is the maximum head of the P-300 pump? | 31 m, citing the pump manual, page 1 |
| How much is the security deposit for the Harbourview apartment? | 2,900, citing the tenancy agreement |
| How many participants took part in the nap trial? | 48 (forty-eight) |

Open **Evidence Sources** under the answer: each numbered citation shows the file, the
page or section, and the exact passage the answer came from.

### 3. Tables and spreadsheets
| Ask | Expected answer |
|---|---|
| How many no-shows did Dermatology have in August? | 30, from the spreadsheet |
| Which pump has the higher flow rate, the P-100 or the P-200, and by how much? | P-200; 55 vs 40 L/min, difference 15 |
| What is the combined weight of the P-100 and the P-300? | 7.5 + 12.4 = 19.9 kg |

Point out that it reads the right column of the table and shows its arithmetic.

### 4. Complex and logical questions
| Ask | What it shows |
|---|---|
| Who is the tenant of Unit 3B? When is her rent due each month? | Multi-step: finds Mara Ellison, then resolves "her" — rent due on the first day of the month |
| If the tenant ends the tenancy before the fixed term expires, how much notice must she give and what fee does she pay? | Condition: 60 days' notice plus one month's rent |
| Why did Edwin Marlowe leave Gull Rock, and where did he go afterwards? | Cause and consequence from a story |
| What was the total number of Cardiology appointments in July and August combined? | Aggregation: 850 |
| What is the warranty period of the pump? What is the monthly rent for Unit 3B? | Two documents in one question: 24 months, and 1,450 |

### 5. Follow-up questions
Ask "Which pump has the higher flow rate, the P-100 or the P-200?", then
"What is its power rating?" — it understands "its" from the conversation and
answers from the manual.

### 6. It refuses to make things up (the most important part)
| Ask | Expected behaviour |
|---|---|
| What is the noise level of the P-200 pump in decibels? | Says the documents do not contain it |
| What is the landlord's telephone number? | Says it is not stated |
| Why does the pump warranty cover the shaft seals? | Corrects the false premise: seals are excluded from the warranty |
| Why did the nap group perform worse on the word-list recall test? | Corrects the premise: the nap group did better (23% more words) |

Explain the safeguards: every answer must cite its passages, numbers are checked
against the cited text, and a local language-understanding model removes any
sentence that its source contradicts.

### 7. General questions still work
"What is the capital of France?" is answered as general knowledge and is clearly
not attributed to the documents.

---

## What to say about limits (be upfront)

- It runs a small local model (qwen2.5:3b) so it works offline on ordinary
  hardware. Very long or intricate questions can still produce an incomplete
  answer; the Evidence Sources panel lets a user check any answer against the
  exact passage.
- Scanned documents are read with OCR; quality depends on the scan.
- English documents are supported best.
- A larger model can be used on a machine with a stronger GPU for harder workloads.
- On a real library of 29 product datasheets, 700 test questions scored 66.7%
  before the latest fixes. Single facts, refusals and follow-ups are strongest;
  comparisons and long lists are weakest. See `PROJECT_STATUS.md`. If the client
  asks about their own documents, keep to single-product fact questions until
  the next evaluation confirms the comparison fixes.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Ollama is not responding" when starting | Open the Ollama app from the Start menu, then run `Start_Chatbot.bat` again |
| First answer is very slow | Normal after a restart (model loading); later answers are fast |
| Browser did not open | Go to http://127.0.0.1:8000 |
| Answers say the model is unavailable | Check `ollama list` shows `qwen2.5:3b` |

## Housekeeping

- Back up your library: stop the app, then run
  `.venv\Scripts\python.exe scripts\backup_data.py` (creates `backups\data_<time>.zip`).
- Re-check quality at any time: `.venv\Scripts\python.exe scripts\universal_eval.py`
  runs the 20-question test on these demo documents in an isolated copy and
  prints a pass/fail report.
