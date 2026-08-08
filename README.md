# Resume RAG & Job Matching System

A RAG pipeline that indexes resumes into a vector database and matches them
against job descriptions using hybrid (semantic + keyword) search.

## Project structure

```
resume_rag_project/
├── data/
│   ├── resumes/              # 30 synthetic sample resumes (.txt)
│   └── job_descriptions/     # 5 sample job descriptions (.txt)
├── vector_store/              # ChromaDB persistent storage (auto-created)
├── generate_sample_data.py   # Regenerates the sample dataset
├── resume_rag.py              # Part A: loading, chunking, metadata, embedding, storage
├── job_matcher.py             # Part B: hybrid semantic search, scoring, filtering
├── analysis.ipynb             # Experimentation, retrieval accuracy, latency
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run of `resume_rag.py` will download the embedding model
(`all-MiniLM-L6-v2`, ~80MB) from Hugging Face — this requires an internet
connection once, then it's cached locally.

## Usage

1. **(Optional) Regenerate sample data** — 30 resumes / 5 JDs are already included:
   ```bash
   python generate_sample_data.py
   ```
   To use your own resumes, drop `.txt`, `.pdf`, or `.docx` files into `data/resumes/`.

2. **Build the vector store** (chunk + embed + store all resumes):
   ```bash
   python resume_rag.py
   ```

3. **Run job matching** against a job description:
   ```bash
   python job_matcher.py data/job_descriptions/senior_ml_engineer.txt
   ```
   Prints the match results as JSON matching the required output schema.

4. **Run the analysis notebook**:
   ```bash
   jupyter notebook analysis.ipynb
   ```

## How it works

**Chunking** — Resumes are split by recognized section headers (Summary,
Experience, Education, Skills, Projects) rather than fixed-size windows, so
retrieval can report *which section* of a resume matched a job requirement.

**Metadata extraction** — Regex-based extraction of candidate name, total
years of experience, education line, and a skill list matched against a
configurable vocabulary (`SKILL_VOCAB` in `resume_rag.py`).

**Hybrid search** — Each JD is embedded and compared against all resume
chunks via cosine similarity (semantic), and separately scored with BM25
keyword matching. The two are combined (`0.65 * semantic + 0.35 * keyword`
by default) so exact skill mentions ("Python", "5+ years") aren't lost to
purely semantic drift.

**Must-have filtering** — Patterns like "5+ years Python" are extracted from
the JD text. Candidates missing a must-have are heavily score-penalized
rather than hard-dropped, so they remain visible but ranked appropriately.

**Scoring** — Chunk-level hybrid scores are aggregated per candidate (top-3
chunks averaged) and scaled to 0–100, with reasoning text summarizing which
skills and resume sections drove the match.

## Extending

- Swap the embedding model: change `EMBEDDING_MODEL_NAME` in `resume_rag.py`
  (or point it at an OpenAI/Cohere API call instead of sentence-transformers).
- Add more skills: extend `SKILL_VOCAB` in `resume_rag.py`.
- Tune hybrid weighting: adjust `SEMANTIC_WEIGHT` / `KEYWORD_WEIGHT` in `job_matcher.py`.
- Swap vector DB: replace the `ResumeVectorStore` internals with a
  Pinecone/Weaviate client — the `build_from_resumes` / `match` interfaces
  can stay the same.
