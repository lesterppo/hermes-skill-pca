# Hermes Skill PCA

Analyze Hermes Agent skill redundancy with PCA on text embeddings.

A behavioral-proxy implementation of the AUTOSKILL paper's core insight
(arxiv 2604.17614, "Characterizing Model-Native Skills") applied to Hermes
Agent's skill library.

## What it does

- Runs PCA on all your SKILL.md files to find redundant skills
- Detects cross-category duplicates (same skill in two folders)
- Identifies outlier skills (unique, irreplaceable)
- Reveals the orthogonal semantic axes in your skill library
- Excludes `.archive/` skills by default

## Quick start

```bash
git clone https://github.com/lesterppo/hermes-skill-pca.git
cd hermes-skill-pca
./install.sh
python3 ~/.hermes/scripts/skill_pca.py
```

From Hermes: `/skill health`

## Requirements

- Hermes Agent installed
- Python 3.10+
- scikit-learn

## Output

- `~/.hermes/skill_analysis/pca_results.json` — top pairs, PC axes, outliers
- `~/.hermes/skill_analysis/pca_space.npz` — full PCA-reduced space

## Background

AUTOSKILL recovers orthogonal skill bases from model activations via PCA.
Since Hermes accesses models via API, we substitute TF-IDF text embeddings
for activation vectors. Same principle, different representation space.

Full paper: arxiv 2604.17614 (Virginia Tech, Apr 2026)

## License

MIT
