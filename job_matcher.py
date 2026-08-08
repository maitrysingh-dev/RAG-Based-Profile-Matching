"""
job_matcher.py — Part B: Job Matching Engine

Pipeline:
  1. Accept a job description (JD)
  2. Embed the JD and run semantic search against the resume vector store
  3. Run keyword search (BM25) over the same chunks for hybrid scoring
  4. Extract "must-have" requirements from the JD (e.g. "5+ years Python")
     and filter/penalize candidates who don't meet them
  5. Aggregate chunk-level hits into candidate-level results, score 0-100,
     and produce human-readable match reasoning

Run directly for a demo:
    python job_matcher.py data/job_descriptions/senior_ml_engineer.txt
"""

import re
import sys
import json
import time
from collections import defaultdict
from typing import Dict, List

from rank_bm25 import BM25Okapi

from resume_rag import ResumeVectorStore, SKILL_VOCAB

TOP_K = 10
SEMANTIC_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35


# ---------------------------------------------------------------------------
# Must-have requirement parsing
# ---------------------------------------------------------------------------
def extract_must_haves(jd_text: str) -> List[Dict]:
    """
    Finds patterns like '5+ years of experience in Python' or '5+ years Python'
    in the JD and returns structured requirements:
        [{"skill": "Python", "min_years": 5}, ...]
    """
    must_haves = []
    # Pattern: "<N>+ years ... <skill>" within the same line/clause
    pattern = re.compile(
        r"(\d+)\+?\s*years?[^.\n]{0,60}?\b(" + "|".join(re.escape(s) for s in SKILL_VOCAB) + r")\b",
        re.IGNORECASE,
    )
    for match in pattern.finditer(jd_text):
        years = int(match.group(1))
        skill = match.group(2)
        # Normalize to canonical casing from SKILL_VOCAB
        canonical = next(s for s in SKILL_VOCAB if s.lower() == skill.lower())
        must_haves.append({"skill": canonical, "min_years": years})
    return must_haves


def extract_jd_skills(jd_text: str) -> List[str]:
    """All recognized skills mentioned anywhere in the JD (not just must-haves)."""
    found = []
    for skill in SKILL_VOCAB:
        if re.search(r"\b" + re.escape(skill) + r"\b", jd_text, re.IGNORECASE):
            found.append(skill)
    return found


# ---------------------------------------------------------------------------
# Hybrid search
# ---------------------------------------------------------------------------
class JobMatcher:
    def __init__(self, store: ResumeVectorStore = None):
        self.store = store or ResumeVectorStore()

    def _semantic_search(self, jd_text: str, n_results: int = 50) -> Dict:
        jd_embedding = self.store.embed([jd_text])[0]
        return self.store.collection.query(
            query_embeddings=[jd_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

    def _bm25_scores(self, jd_text: str, documents: List[str]) -> List[float]:
        """Keyword relevance score for each chunk against the JD, via BM25."""
        tokenized_corpus = [doc.lower().split() for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(jd_text.lower().split())
        max_score = max(scores) if len(scores) and max(scores) > 0 else 1.0
        return [s / max_score for s in scores]  # normalize to 0-1

    def match(self, jd_text: str, top_k: int = TOP_K) -> Dict:
        must_haves = extract_must_haves(jd_text)
        jd_skills = set(extract_jd_skills(jd_text))

        # --- Semantic retrieval over chunks ---
        results = self._semantic_search(jd_text, n_results=100)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        if not documents:
            return {"job_description": jd_text, "top_matches": []}

        # Cosine distance -> similarity (Chroma returns distance = 1 - cosine_sim)
        semantic_sims = [1 - d for d in distances]

        # --- Keyword (BM25) retrieval over the SAME chunk set for hybrid scoring ---
        keyword_sims = self._bm25_scores(jd_text, documents)

        # --- Combine into hybrid chunk-level scores ---
        chunk_hits = []
        for doc, meta, sem, kw in zip(documents, metadatas, semantic_sims, keyword_sims):
            hybrid = SEMANTIC_WEIGHT * sem + KEYWORD_WEIGHT * kw
            chunk_hits.append({
                "text": doc,
                "meta": meta,
                "semantic": sem,
                "keyword": kw,
                "hybrid": hybrid,
            })

        # --- Aggregate chunk hits up to candidate level ---
        by_candidate = defaultdict(list)
        for hit in chunk_hits:
            by_candidate[hit["meta"]["resume_path"]].append(hit)

        candidates = []
        for resume_path, hits in by_candidate.items():
            hits.sort(key=lambda h: h["hybrid"], reverse=True)
            meta = hits[0]["meta"]
            candidate_skills = set(
                s.strip() for s in meta["skills"].split(",") if s.strip()
            )

            # Score = average of top 3 chunk hybrid scores for this candidate,
            # scaled to 0-100.
            top_hits = hits[:3]
            avg_score = sum(h["hybrid"] for h in top_hits) / len(top_hits)
            score_0_100 = round(min(avg_score, 1.0) * 100)

            # --- Must-have filtering ---
            meets_must_haves = True
            failed_reqs = []
            for req in must_haves:
                has_skill = req["skill"] in candidate_skills
                has_years = meta["years_experience"] >= req["min_years"]
                if not (has_skill and has_years):
                    meets_must_haves = False
                    failed_reqs.append(f"{req['min_years']}+ years {req['skill']}")

            if not meets_must_haves:
                score_0_100 = round(score_0_100 * 0.4)  # heavy penalty, not hard-drop

            matched_skills = sorted(candidate_skills & jd_skills)

            # --- Reasoning ---
            matched_sections = sorted(set(h["meta"]["section"] for h in top_hits))
            reasoning_parts = []
            if matched_skills:
                reasoning_parts.append(
                    f"Matched {len(matched_skills)} required skill(s): {', '.join(matched_skills)}"
                )
            reasoning_parts.append(
                f"Strongest alignment in: {', '.join(matched_sections)} section(s)"
            )
            if failed_reqs:
                reasoning_parts.append(f"Missing must-have(s): {', '.join(failed_reqs)}")
            reasoning = ". ".join(reasoning_parts) + "."

            candidates.append({
                "candidate_name": meta["candidate_name"],
                "resume_path": resume_path,
                "match_score": score_0_100,
                "matched_skills": matched_skills,
                "relevant_excerpts": [h["text"][:200].strip() for h in top_hits],
                "reasoning": reasoning,
                "meets_must_haves": meets_must_haves,
            })

        candidates.sort(key=lambda c: c["match_score"], reverse=True)

        return {
            "job_description": jd_text.strip(),
            "must_have_requirements": must_haves,
            "top_matches": candidates[:top_k],
        }


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r") as f:
            jd_text = f.read()
    else:
        jd_text = """Senior Machine Learning Engineer
Requirements: 5+ years of experience in Python, strong Machine Learning and
PyTorch background, AWS experience, MLOps experience preferred."""

    matcher = JobMatcher()

    start = time.time()
    result = matcher.match(jd_text)
    elapsed = time.time() - start

    print(json.dumps(result, indent=2))
    print(f"\n[latency] match() completed in {elapsed:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
