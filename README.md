# Financial Document RAG

A retrieval-augmented question answering system over nine SEC 10-K filings from JPMorgan Chase, Bank of America and Citigroup. It retrieves passages from a Chroma vector store and answers with GPT-3.5-turbo. A course-scale prototype, not a production system.

## Results

The original evaluation: 15 hand-written questions, scored by hand.

| Questions | n | Answer accuracy | Expected file in top 4 |
|---|---|---|---|
| All | 15 | 53.3% (6 correct, 4 partial, 5 wrong) | 86.7% |
| Factual | 10 | 65.0% | 90.0% |
| Comparative | 3 | 33.3% | 66.7% |
| Trend | 2 | 25.0% | 100.0% |

What these numbers can and cannot show:
- 15 questions are far too few for firm conclusions.
- Retrieval is scored by file, not passage. Finding the right file does not mean the right passage was retrieved, so the errors cannot be cleanly split between retrieval and generation.
- The ground truth has not been re-checked against the filings.
- `python scripts/reproduce_reported_metrics.py` recomputes the totals from the committed scores. It does not re-run retrieval or the model.

## What the code does

- Splits filings into chunks (800 characters, 150 overlap) with file, page and fiscal-year information.
- Filters by company and year when the question names them.
- Retrieves once per question, so the reported sources are the passages the model saw.
- Asks the model to cite passages and checks that each citation points to a retrieved passage.
- Includes passage-level retrieval metrics (Recall@K, MRR, nDCG) and rule-based answer checks.

These later additions are unit tested with stand-ins. **They have not been run against a real model**, so the results above come from the earlier pipeline.

## Architecture
```
User Question
    ↓
[Embedding Model] → Query Vector
    ↓
[ChromaDB Vector Store] → Retrieve Top 4 Chunks
    ↓
[GPT-3.5-turbo] → Generate Answer
    ↓
Answer + Sources
```

### Technology Stack

- **LLM:** OpenAI GPT-3.5-turbo (temperature=0)
- **Embeddings:** OpenAI text-embedding-ada-002
- **Vector Store:** ChromaDB (local, persistent)
- **Framework:** LangChain 1.2+
- **Language:** Python 3.10+

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q && ruff check .
```

Answering questions also needs an OpenAI API key and the filings, which are not committed. See [`docs/data-sources.md`](docs/data-sources.md), then run `scripts/fetch_filings.py`, `scripts/ingest.py` and `scripts/run_eval.py`.

## Next

A larger evaluation set with passage-level labels, checked by a person. A draft of 19 questions exists (`data/eval/eval_questions_v2.json`); none is validated yet. See [`docs/eval-protocol.md`](docs/eval-protocol.md) and [`docs/claim-evidence.md`](docs/claim-evidence.md).

## Author

Amina Hussein, [@Ahussein9817](https://github.com/Ahussein9817)
