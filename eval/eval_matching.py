"""Offline evaluation: does embedding similarity rank relevant resumes above
irrelevant ones better than a plain keyword (TF-IDF) baseline?

Run from the project root:
    python eval/eval_matching.py                      # uses eval/sample_pairs.json
    python eval/eval_matching.py path/to/your_pairs.json

Input format: {"groups": [{"jd": "...", "resumes": [{"text": "...", "relevant": true}, ...]}]}

Reports, for each method:
  * ROC-AUC over all (JD, resume) pairs (1.0 = perfect, 0.5 = random)
  * Top-1: share of JDs whose highest-scoring resume is a relevant one
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity


def tfidf_scores(jd: str, texts):
    vec = TfidfVectorizer(stop_words="english").fit([jd] + texts)
    m = vec.transform([jd] + texts)
    return cosine_similarity(m[0], m[1:])[0]


def make_embedding_scorer(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer  # needs the model download once

    model = SentenceTransformer(model_name)

    def score(jd: str, texts):
        vecs = model.encode([jd] + texts, convert_to_numpy=True)
        jd_v, rest = vecs[0], vecs[1:]
        return (rest @ jd_v) / (np.linalg.norm(rest, axis=1) * np.linalg.norm(jd_v))

    return score


def evaluate(groups, scorer):
    y_true, y_score, top1_hits = [], [], []
    for g in groups:
        texts = [r["text"] for r in g["resumes"]]
        labels = [1 if r["relevant"] else 0 for r in g["resumes"]]
        scores = list(scorer(g["jd"], texts))
        y_true += labels
        y_score += scores
        top1_hits.append(labels[int(np.argmax(scores))] == 1)
    return {
        "pairs": len(y_true),
        "auc": float(roc_auc_score(y_true, y_score)),
        "top1": float(np.mean(top1_hits)),
    }


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample_pairs.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    groups = data["groups"]
    print(f"{len(groups)} job descriptions, {sum(len(g['resumes']) for g in groups)} resume-JD pairs ({path.name})")

    results = {"TF-IDF baseline": evaluate(groups, tfidf_scores)}
    try:
        results["MiniLM embeddings"] = evaluate(groups, make_embedding_scorer())
    except Exception as exc:  # model not installed / offline
        print(f"(skipping MiniLM: {exc})")

    print(f"\n{'method':<20}{'AUC':>8}{'Top-1':>8}")
    for name, r in results.items():
        print(f"{name:<20}{r['auc']:>8.2f}{r['top1']:>8.2f}")
    print("\nOnly quote numbers from a set of your own pairs, and say how many pairs it was.")


if __name__ == "__main__":
    main()
