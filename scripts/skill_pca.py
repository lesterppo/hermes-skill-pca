#!/usr/bin/env python3
"""
Skill PCA — TF-IDF version (zero heavy deps).
Uses sklearn's TfidfVectorizer + PCA instead of sentence-transformers.
Same orthogonal basis recovery, zero GPU/models/downloads.

Usage:
    python3 skill_pca.py                         # full analysis
    python3 skill_pca.py --top-redundant 20       # top N similar pairs
    python3 skill_pca.py --threshold 0.90         # stricter similarity cutoff
    python3 skill_pca.py --json                   # JSON-only output to stdout
"""
import json, os, re, sys
from collections import defaultdict
from pathlib import Path
from hermes_constants import get_hermes_home

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS_DIR = get_hermes_home() / "skills"
OUT_DIR = get_hermes_home() / "skill_analysis"

def extract_skill_text(path: Path) -> str:
    text = path.read_text(errors="replace")
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            text = parts[2]
    # Strip non-printable / binary garbage that would break TF-IDF
    text = "".join(c for c in text if c.isprintable() or c in "\n\r\t")
    return text.strip()


def load_skills(skip_archive: bool = True) -> tuple[list[str], list[str], list[str], list[str]]:
    texts, names, categories, full_paths = [], [], [], []
    for md in sorted(SKILLS_DIR.rglob("SKILL.md")):
        rel = md.parent.relative_to(SKILLS_DIR)
        if skip_archive and rel.parts[0] == ".archive":
            continue
        texts.append(extract_skill_text(md))
        names.append(str(rel))
        categories.append(rel.parts[0] if rel.parts else "root")
        full_paths.append(str(md))
    return texts, names, categories, full_paths


def find_redundant_pairs(
    names: list[str], reduced: np.ndarray, threshold: float = 0.85
) -> list[tuple[str, str, float]]:
    sim = cosine_similarity(reduced)
    pairs = []
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] > threshold:
                pairs.append((names[i], names[j], float(sim[i, j])))
    pairs.sort(key=lambda x: -x[2])
    return pairs


def top_tfidf_terms(vectorizer, pca, k: int, n_terms: int = 8) -> list[dict]:
    """Map PC loadings back to the most characteristic TF-IDF terms."""
    feature_names = vectorizer.get_feature_names_out()
    result = []
    for pc_idx in range(k):
        if pc_idx >= pca.n_components_:
            break
        loadings = pca.components_[pc_idx]
        top_pos = loadings.argsort()[-n_terms:][::-1]
        top_neg = loadings.argsort()[:n_terms]
        result.append({
            "pc": pc_idx + 1,
            "variance_pct": round(float(pca.explained_variance_ratio_[pc_idx]) * 100, 1),
            "top_terms_positive": [feature_names[i] for i in top_pos],
            "top_terms_negative": [feature_names[i] for i in top_neg],
        })
    return result


def analyze_pcs(
    pca, names: list[str], reduced: np.ndarray, top_n: int = 8
) -> list[dict]:
    pcs = []
    for k in range(min(10, pca.n_components_)):
        scores = reduced[:, k]
        pos_idx = np.argsort(-scores)[:top_n]
        neg_idx = np.argsort(scores)[:top_n]
        pcs.append({
            "pc": k + 1,
            "variance_pct": round(float(pca.explained_variance_ratio_[k]) * 100, 1),
            "positive_pole": [names[i] for i in pos_idx],
            "negative_pole": [names[i] for i in neg_idx],
        })
    return pcs


def find_outliers(reduced: np.ndarray, names: list[str], threshold: float = 2.0) -> list[str]:
    centroid = reduced.mean(axis=0)
    distances = np.linalg.norm(reduced - centroid, axis=1)
    mean_d, std_d = distances.mean(), distances.std()
    outliers = []
    for i, d in enumerate(distances):
        z = (d - mean_d) / std_d
        if z > threshold:
            outliers.append(f"{names[i]} (z={z:.1f})")
    return sorted(outliers)


def find_category_overlap(
    names: list[str], categories: list[str], reduced: np.ndarray, threshold: float = 0.75
) -> list[dict]:
    cat_to_idx = defaultdict(list)
    for i, cat in enumerate(categories):
        cat_to_idx[cat].append(i)
    sim = cosine_similarity(reduced)
    cross_pairs = []
    cats = sorted(cat_to_idx.keys())
    for a in range(len(cats)):
        for b in range(a + 1, len(cats)):
            cat_a, cat_b = cats[a], cats[b]
            max_sim = 0.0
            best_pair = ("", "")
            for ia in cat_to_idx[cat_a]:
                for ib in cat_to_idx[cat_b]:
                    if sim[ia, ib] > max_sim:
                        max_sim = sim[ia, ib]
                        best_pair = (names[ia], names[ib])
            if max_sim > threshold:
                cross_pairs.append({
                    "cat_a": cat_a, "cat_b": cat_b,
                    "similarity": round(max_sim, 3),
                    "example_a": best_pair[0], "example_b": best_pair[1],
                })
    cross_pairs.sort(key=lambda x: -x["similarity"])
    return cross_pairs


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-redundant", type=int, default=30)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    print(f"Loading skills from {SKILLS_DIR}...")
    texts, names, categories, paths = load_skills()
    print(f"  → {len(texts)} skills across {len(set(categories))} categories")

    if len(texts) < 2:
        print("  → Not enough skills for PCA (need ≥ 2). Exiting.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        result = {"n_skills": len(texts), "n_categories": len(set(categories)),
                  "error": "Need at least 2 skills for PCA", "top_redundant_pairs": [],
                  "principal_components": [], "outliers": [], "cross_category_overlaps": []}
        with open(OUT_DIR / "pca_results.json", "w") as f:
            json.dump(result, f, indent=2)
        return

    print("Vectorizing with TF-IDF (1-3 grams, max 5000 features)...")
    vec = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 3),
        stop_words="english", sublinear_tf=True,
    )
    embeddings = vec.fit_transform(texts).toarray()

    # Guard against degenerate TF-IDF (all-zero from empty/malformed docs)
    if embeddings.shape[1] == 0 or not embeddings.any():
        print("  → All documents produced empty TF-IDF vectors. Exiting.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        result = {"n_skills": len(texts), "n_categories": len(set(categories)),
                  "error": "All documents empty after TF-IDF", "top_redundant_pairs": [],
                  "principal_components": [], "outliers": [], "cross_category_overlaps": []}
        with open(OUT_DIR / "pca_results.json", "w") as f:
            json.dump(result, f, indent=2)
        return

    print(f"  → {embeddings.shape[1]}-dim TF-IDF vectors")

    print("Running PCA...")
    n_components = min(50, len(texts) - 1)
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(embeddings)
    cum_var = pca.explained_variance_ratio_.cumsum()
    pc80 = np.where(cum_var >= 0.8)[0]
    pc80_str = f"PC{pc80[0] + 1}" if len(pc80) > 0 else f"> PC{n_components} (max: {cum_var[-1]:.1%})"
    print(f"  → {n_components} PCs, 80% variance at {pc80_str}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Redundant pairs ---
    pairs = find_redundant_pairs(names, reduced, args.threshold)
    print(f"\n{'='*70}")
    print(f"REDUNDANT PAIRS (> {args.threshold} cosine, showing top {args.top_redundant}):")
    print(f"{'='*70}")
    for i, (a, b, s) in enumerate(pairs[: args.top_redundant]):
        cat_a = categories[names.index(a)]
        cat_b = categories[names.index(b)]
        cross = " ⚡CROSS-CATEGORY" if cat_a != cat_b else ""
        print(f"  {i+1:2d}. [{s:.3f}] {a}\n       {' '*(len(str(i+1))+3)} {b}{cross}")

    # --- PC axes ---
    pcs = analyze_pcs(pca, names, reduced)
    terms = top_tfidf_terms(vec, pca, 5)
    print(f"\n{'='*70}")
    print("PRINCIPAL COMPONENT AXES:")
    print(f"{'='*70}")
    for pc, tm in zip(pcs[:5], terms[:5]):
        print(f"\n  PC{pc['pc']} ({pc['variance_pct']:.1f}% var)")
        print(f"    Terms +: {', '.join(tm['top_terms_positive'])}")
        print(f"    Terms -: {', '.join(tm['top_terms_negative'])}")
        print(f"    Skills +: {', '.join(pc['positive_pole'][:3])}")
        print(f"    Skills -: {', '.join(pc['negative_pole'][:3])}")

    # --- Outliers ---
    outliers = find_outliers(reduced, names)
    print(f"\n{'='*70}")
    print(f"OUTLIER SKILLS (> 2σ from centroid, {len(outliers)} found):")
    print(f"{'='*70}")
    for o in outliers[:15]:
        print(f"  • {o}")

    # --- Category overlap ---
    cross = find_category_overlap(names, categories, reduced, threshold=0.70)
    print(f"\n{'='*70}")
    print(f"CROSS-CATEGORY OVERLAPS (> 0.70 max cosine):")
    print(f"{'='*70}")
    for c in cross[:15]:
        print(f"  [{c['similarity']:.3f}] {c['cat_a']} ↔ {c['cat_b']}")
        print(f"         {c['example_a']}")
        print(f"         {c['example_b']}")

    # --- Save ---
    results = {
        "n_skills": len(texts),
        "n_categories": len(set(categories)),
        "method": "TF-IDF + PCA",
        "cumulative_variance": {f"PC{i+1}": round(float(v), 3) for i, v in enumerate(cum_var[:10])},
        "top_redundant_pairs": [(a, b, round(s, 3)) for a, b, s in pairs[:args.top_redundant]],
        "principal_components": [
            {"pc": pc["pc"], "variance_pct": pc["variance_pct"],
             "pos_terms": tm["top_terms_positive"], "neg_terms": tm["top_terms_negative"],
             "pos_skills": pc["positive_pole"][:5], "neg_skills": pc["negative_pole"][:5]}
            for pc, tm in zip(pcs[:5], terms[:5])
        ],
        "outliers": outliers[:20],
        "cross_category_overlaps": cross[:15],
    }
    out_path = OUT_DIR / "pca_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults → {out_path}")

    np.savez(OUT_DIR / "pca_space.npz", reduced=reduced, names=np.array(names),
             categories=np.array(categories),
             explained_variance=pca.explained_variance_ratio_)
    print(f"Space  → {OUT_DIR}/pca_space.npz")


if __name__ == "__main__":
    main()
