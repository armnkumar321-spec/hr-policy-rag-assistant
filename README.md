# Project 4: Corporate HR, Compensation & Benefits Policy Assistant (RAG)

A RAG-based HR policy assistant that answers employee questions using **only** the NovaPay
*Global Human Resources, Compensation & Benefits Manual* (`data/handbook.pdf`, 50 pages).
If the answer is not in the PDF it returns exactly `[not found]`.

## RAG architecture & workflow

```
handbook.pdf ──► PDF ingestion (pypdf, per page, header/footer removed)
             ──► Chunking (600 chars, 120 overlap, word boundaries, id = p<page>_c<n>)
             ──► Embeddings (ChromaDB default: all-MiniLM-L6-v2, local ONNX)
             ──► ChromaDB PersistentClient (./chroma_db, cosine)  ◄── reloaded on next run, no re-embedding
Question ──► embed ──► top-4 similar chunks ──► distance filter (< 0.75)
         ──► grounding check (question key-term coverage in retrieved sentences ≥ 35%)
         ──► answer from retrieved text only (+ optional LLM rewrite restricted to context)
         ──► {"answer": ..., "sources": ["page N (pN_cM)"]}   or   "[not found]"
```

### Components
| Step | Implementation (`rag.py`) |
|---|---|
| PDF ingestion | `load_pdf()` – pypdf extracts each page; repeated header/footer lines are dropped; page numbers kept as metadata |
| Text chunking | `chunk_text()` – 600-character chunks with 120-character overlap, cut on word boundaries |
| Embedding generation | `chromadb.utils.embedding_functions.DefaultEmbeddingFunction` (all-MiniLM-L6-v2, runs locally) |
| Vector database | `chromadb.PersistentClient(path="chroma_db")`, collection `hr_handbook`; built only when empty, otherwise reloaded from disk |
| Retrieval | `retrieve()` – top-k = 4 by cosine distance |
| Strict grounding | Answers are sentences taken from retrieved chunks only. If `OPENAI_API_KEY` is set, an LLM rewrites the answer with a prompt that allows only the retrieved context and must reply `[not found]` otherwise |
| Source references | Every answer lists page number and chunk ID |
| Not-found handling | Weak retrieval distance or low key-term coverage → exactly `[not found]` |
| Secrets | Read from `.env` / environment (`.env.example` provided); nothing hard-coded |

### Required function
```python
from rag import answer
answer("How many weeks of paid paternity leave ...?")
# {"answer": "...6 weeks ... within 6 months (26 weeks)...", "sources": ["page 39 (p39_c0)"]}
```

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional: add OPENAI_API_KEY for LLM generation
python run_questions.py       # answers all 5 questions, writes outputs.json
python rag.py "your question"
```

## Assessment questions, generated answers & sources

| # | Question | Generated answer | Source |
|---|---|---|---|
| Q1 | What is the cliff period and total vesting schedule for ESOPs granted to Band-3 engineers? | All Band-3 ESOP grants are governed by a mandatory **1-year (12-month) cliff** period, at the completion of which 25% of the granted options vest. The **total vesting schedule is 4 years (48 months)**, with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | page 11 (p11_c0) |
| Q2 | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` | – |
| Q3 | What is the maximum daily hotel-lodging reimbursement limit, in USD, for Tier-1 international cities? | For Tier-1 international cities (London, New York, Tokyo, Zurich, Singapore), the maximum daily hotel lodging reimbursement cap is **$350 USD per night** (excluding local occupancy taxes). | page 27 (p27_c0) |
| Q4 | How many weeks of paid paternity leave, and within what period after birth must it be taken? | Full-time employees are entitled to **6 weeks (30 working days)** of 100% paid paternity leave, which must be taken **within 6 months (26 weeks)** of the date of birth or adoption placement. | page 39 (p39_c0) |
| Q5 | What APR is charged on NovaPay's consumer gold credit card? | `[not found]` | – |

Raw output: [`run_output.txt`](run_output.txt), [`outputs.json`](outputs.json).

## Expected vs actual

| # | Expected | Actual | Match |
|---|---|---|---|
| Q1 | 1-year (12-month) cliff; 4-year (48-month) total vesting — p.11 | 1-year cliff, 4-year total vesting — page 11 | ✅ |
| Q2 | `[not found]` (no cafeteria menu in the handbook) | `[not found]` | ✅ |
| Q3 | $350 USD per night — p.27 | $350 USD per night — page 27 | ✅ |
| Q4 | 6 weeks, within 6 months (26 weeks) of birth — p.39 | 6 weeks, within 6 months (26 weeks) — page 39 | ✅ |
| Q5 | `[not found]` (credit card APR is not an HR policy topic in the PDF) | `[not found]` | ✅ |

## Execution screenshot
![output](screenshots/output.png)

## Project structure
```
rag.py              # ingestion, chunking, embeddings, ChromaDB, answer()
run_questions.py    # runs the 5 assessment questions
data/handbook.pdf   # knowledge source
chroma_db/          # persisted vector database
outputs.json, run_output.txt, screenshots/output.png
requirements.txt, .env.example
```
