---
name: skill-pca
description: Analyze Hermes skill redundancy with PCA on embeddings.
version: 1.0.0
author: Peter (lesterppo)
license: MIT
platforms: [linux, macos, wsl]
metadata:
  hermes:
    tags: [skills, pca, analytics, redundancy, maintenance]
    category: hermes-agent
    related_skills: [hermes-agent]
---

# Skill PCA — Orthogonal Skill Basis Analysis

Recover an orthogonal skill basis from Hermes SKILL.md files using PCA on
text embeddings — a behavioral-proxy implementation of the AUTOSKILL paper's
"Characterizing Model-Native Skills" (arxiv 2604.17614, Virginia Tech).

Finds redundant skill clusters, cross-category duplicates, outlier skills,
and coverage gaps. Uses TF-IDF (zero heavy deps); optionally use
sentence-transformers for richer embeddings.

## Installation

```bash
# Clone the repo
git clone https://github.com/lesterppo/hermes-skill-pca.git
cd hermes-skill-pca

# Run the installer (copies skill + script to your Hermes installation)
./install.sh
```

Or copy manually:

```bash
cp -r SKILL.md ~/.hermes/skills/hermes-agent/skill-pca/
cp scripts/skill_pca.py ~/.hermes/scripts/
```

## Prerequisites

- Python 3.10+ with sklearn: `pip install scikit-learn`
- No GPU or heavy deps needed — TF-IDF mode is pure CPU
- Optional: `sentence-transformers` for richer embeddings

## Usage

```bash
# Full analysis
python3 ~/.hermes/scripts/skill_pca.py

# Focus on most similar pairs
python3 ~/.hermes/scripts/skill_pca.py --top-redundant 20 --threshold 0.85

# JSON output for programmatic use
python3 ~/.hermes/scripts/skill_pca.py --json
```

Or from within Hermes: `/skill health`

## Interpreting Output

**Redundant pairs (> 0.85 cosine):** Skills that encode the same underlying
capability. Merge candidates. Cross-category pairs (marked ⚡) are especially
suspicious — same content, different folders.

**Principal Components:** Each PC is a semantic axis extracted from all skills.
The top TF-IDF terms per PC show what semantic dimension it captures. Skills at
opposite poles encode contrasting behaviors — AUTOSKILL's "skill contrast"
insight.

**Outlier skills (> 2σ from centroid):** Highly specialized, non-replaceable
skills. Protect them, don't merge them.

**Cross-category overlaps:** Categories that bleed into each other. Suggests
the category taxonomy needs restructuring.

## Procedure

1. Run `python3 ~/.hermes/scripts/skill_pca.py --top-redundant 30`
2. Read `~/.hermes/skill_analysis/pca_results.json`
3. For pairs > 0.90 similarity: read both SKILL.md files, decide merge vs keep
4. For cross-category overlaps > 0.85: check if one should move categories
5. For outliers: verify useful (not stale). Consider `hermes curator pin <name>`
6. Document merges/deletions

## Quick Reference

| Finding | Meaning | Action |
|---------|---------|--------|
| Pair > 0.95 similarity | Near-identical skills | Merge or delete one |
| Pair > 0.85 similarity | Substantial overlap | Review for consolidation |
| Cross-category pair > 0.80 | Same skill in two folders | Move to single category |
| Outlier > 2σ from centroid | Highly specialized skill | Keep — don't merge |
| PC variance < 5% per PC | Skills are genuinely diverse | Good — low redundancy |

## AUTOSKILL Background

This skill implements a behavioral-proxy version of the AUTOSKILL paper's
core insight (arxiv 2604.17614, Virginia Tech, Apr 2026):

> "Skill characterization for intervention should be model-native: grounded
> in the model's own representations rather than imposed through external
> ontologies."

Since Hermes accesses models via API (no activation access), we substitute
text embeddings for activation vectors. The PCA pipeline mirrors AUTOSKILL's:
1. AUTOSKILL: PCA on hidden state activations → orthogonal skill basis
2. Hermes proxy: PCA on SKILL.md TF-IDF embeddings → orthogonal semantic basis

Same principle, different representation space. The behavioral findings
(redundant clusters, coverage gaps, axis interpretation) transfer directly.

## Pitfalls

- **TF-IDF on boilerplate.** Skills sharing template structure show high
  similarity regardless of content. Always `read_file` both before merging.
- **Low variance explained.** With 300+ diverse skills, 50 PCs may only
  capture 35% of variance. This is normal — skills ARE diverse. Focus on
  the top redundant pairs.
- **Short skills cluster artificially.** Skills with very short descriptions
  cluster due to limited vocabulary, not real overlap.
- **Archive excluded.** `.archive/` skills are excluded by default. Pass
  `skip_archive=False` to `load_skills()` to include them.

## Verification

```bash
# Should complete in < 5s
time python3 ~/.hermes/scripts/skill_pca.py --top-redundant 5

# Check output files
ls ~/.hermes/skill_analysis/pca_results.json
```
