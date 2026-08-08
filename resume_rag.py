"""
resume_rag.py — Part A: RAG System Setup

Pipeline:
  1. Load resumes from disk (.txt, .pdf, .docx)
  2. Chunk each resume section-aware (Summary, Experience, Education, Skills, Projects)
  3. Extract structured metadata (name, skills, years of experience, education)
  4. Embed each chunk using a local sentence-transformers model
  5. Store embeddings + metadata in a persistent ChromaDB collection

Run directly to (re)build the vector store:
    python resume_rag.py
"""

import os
import re
import glob
import uuid
from typing import Dict, List

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RESUME_DIR = "data/resumes"
VECTOR_STORE_DIR = "vector_store"
COLLECTION_NAME = "resumes"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # local, free, 384-dim

# Section headers we recognize when chunking (case-insensitive, start of line)
SECTION_HEADERS = [
    "SUMMARY", "OBJECTIVE", "EXPERIENCE", "WORK EXPERIENCE",
    "EDUCATION", "SKILLS", "TECHNICAL SKILLS", "PROJECTS", "CERTIFICATIONS",
]

# Known skill vocabulary used for metadata extraction / keyword matching.
# Extend this list as needed for your domain.
SKILL_VOCAB = [
    "Python", "Java", "JavaScript", "TypeScript", "SQL", "C++", "C#", "Go",
    "REST APIs", "GraphQL", "Docker", "Kubernetes", "AWS", "Azure", "GCP",
    "Terraform", "CI/CD", "Linux", "Git",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "TensorFlow", "PyTorch", "scikit-learn", "Pandas", "MLOps",
    "Statistics", "A/B Testing", "Data Visualization",
    "Product Strategy", "Agile", "Roadmapping", "Stakeholder Management", "Jira",
    "Figma", "User Research", "Prototyping", "Wireframing", "HTML/CSS",
    "Design Systems",
]


# ---------------------------------------------------------------------------
# 1. Document loading
# ---------------------------------------------------------------------------
def load_resume_text(filepath: str) -> str:
    """Load a single resume file (.txt, .pdf, .docx) and return raw text."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    elif ext == ".docx":
        import docx
        doc = docx.Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs)

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def load_all_resumes(resume_dir: str = RESUME_DIR) -> Dict[str, str]:
    """Returns {filepath: raw_text} for every supported resume in the directory."""
    paths = []
    for ext in ("*.txt", "*.pdf", "*.docx"):
        paths.extend(glob.glob(os.path.join(resume_dir, ext)))

    resumes = {}
    for path in sorted(paths):
        try:
            resumes[path] = load_resume_text(path)
        except Exception as e:
            print(f"  [warn] could not read {path}: {e}")
    return resumes


# ---------------------------------------------------------------------------
# 2. Section-aware chunking
# ---------------------------------------------------------------------------
def chunk_resume(text: str) -> List[Dict[str, str]]:
    """
    Splits resume text into chunks aligned with resume sections, instead of
    blind fixed-size splitting. Each chunk keeps its section label so we can
    report *which section* matched during retrieval.

    Returns a list of {"section": str, "text": str}.
    """
    header_pattern = re.compile(
        r"^(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")\s*$",
        re.IGNORECASE | re.MULTILINE,
    )

    matches = list(header_pattern.finditer(text))

    if not matches:
        # No recognizable headers — fall back to a single chunk.
        return [{"section": "GENERAL", "text": text.strip()}] if text.strip() else []

    chunks = []

    # Anything before the first header (e.g. name/contact line) -> HEADER chunk
    preamble = text[: matches[0].start()].strip()
    if preamble:
        chunks.append({"section": "HEADER", "text": preamble})

    for i, match in enumerate(matches):
        section_name = match.group(1).upper()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            chunks.append({"section": section_name, "text": section_text})

    return chunks


# ---------------------------------------------------------------------------
# 3. Metadata extraction
# ---------------------------------------------------------------------------
def extract_name(text: str) -> str:
    """Assumes the candidate's name is the first non-empty line of the resume."""
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return "Unknown"


def extract_years_experience(text: str) -> int:
    """
    Looks for explicit 'N years' mentions and also sums stint durations found
    in the EXPERIENCE section (e.g. '3 years'). Returns the max found, which
    is a reasonable proxy for total experience in these resumes.
    """
    years_mentions = [int(y) for y in re.findall(r"(\d+)\+?\s*years?", text, re.IGNORECASE)]
    return max(years_mentions) if years_mentions else 0


def extract_skills(text: str) -> List[str]:
    """Matches against a known skill vocabulary. Case-insensitive, whole-phrase."""
    found = []
    for skill in SKILL_VOCAB:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)
    return found


def extract_education(text: str) -> str:
    """Pulls the line(s) under the EDUCATION section, if present."""
    match = re.search(
        r"EDUCATION\s*\n(.+?)(?:\n[A-Z][A-Z ]{2,}\n|\Z)", text, re.DOTALL
    )
    if match:
        return match.group(1).strip().splitlines()[0].strip()
    return "Unknown"


def extract_metadata(text: str) -> Dict:
    """Extracts structured fields used for filtering and hybrid search."""
    skills = extract_skills(text)
    return {
        "name": extract_name(text),
        "years_experience": extract_years_experience(text),
        "education": extract_education(text),
        "skills": ", ".join(skills),  # Chroma metadata values must be scalars
    }


# ---------------------------------------------------------------------------
# 4 & 5. Embedding + vector store
# ---------------------------------------------------------------------------
class ResumeVectorStore:
    def __init__(self, persist_dir: str = VECTOR_STORE_DIR,
                 collection_name: str = COLLECTION_NAME,
                 model_name: str = EMBEDDING_MODEL_NAME):
        self.embedder = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed(self, texts: List[str]):
        return self.embedder.encode(texts, show_progress_bar=False).tolist()

    def build_from_resumes(self, resume_dir: str = RESUME_DIR, reset: bool = True):
        """Loads, chunks, embeds, and stores every resume in resume_dir."""
        if reset:
            # Wipe any existing collection so re-runs don't duplicate entries.
            self.client.delete_collection(self.collection.name)
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
            )

        resumes = load_all_resumes(resume_dir)
        print(f"Loaded {len(resumes)} resumes from {resume_dir}")

        all_ids, all_texts, all_embeddings, all_metadatas = [], [], [], []

        for filepath, text in resumes.items():
            metadata = extract_metadata(text)
            chunks = chunk_resume(text)

            for chunk in chunks:
                chunk_id = str(uuid.uuid4())
                all_ids.append(chunk_id)
                all_texts.append(chunk["text"])
                all_metadatas.append({
                    "resume_path": filepath,
                    "candidate_name": metadata["name"],
                    "years_experience": metadata["years_experience"],
                    "education": metadata["education"],
                    "skills": metadata["skills"],
                    "section": chunk["section"],
                })

        print(f"Generated {len(all_texts)} section-level chunks. Embedding...")
        all_embeddings = self.embed(all_texts)

        # Chroma has a batch size limit; add in batches to be safe.
        batch_size = 200
        for i in range(0, len(all_ids), batch_size):
            self.collection.add(
                ids=all_ids[i:i + batch_size],
                documents=all_texts[i:i + batch_size],
                embeddings=all_embeddings[i:i + batch_size],
                metadatas=all_metadatas[i:i + batch_size],
            )

        print(f"Stored {len(all_ids)} chunks in ChromaDB collection '{COLLECTION_NAME}'.")
        return len(resumes), len(all_ids)


def main():
    store = ResumeVectorStore()
    n_resumes, n_chunks = store.build_from_resumes()
    print(f"\nDone. Indexed {n_resumes} resumes into {n_chunks} chunks.")


if __name__ == "__main__":
    main()
