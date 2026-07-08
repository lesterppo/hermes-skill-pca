# AUTOSKILL Paper Summary

Reference: "Characterizing Model-Native Skills"
arxiv 2604.17614, Virginia Tech, Apr 2026
Authors: Feiyang Kang, Mahavir Dabas, Myeongseob Ko, Ruoxi Jia

## Core Idea

Recover a compact orthogonal basis from sequence-level model activations via
PCA. Each principal component direction is a "model-native skill" — not a
human-defined category, but a latent axis of behavioral variation the model
itself organizes around.

## Key Findings

1. **Skills are model-native.** PCA on different models produces different
   bases from the same data pool. Human taxonomies don't align with internal
   representations.

2. **One basis, two interventions.** Same PCA directions work for SFT data
   selection (+20% Pass@1 on MATH-500) AND inference-time steering (+4.8%
   Pass@8).

3. **Jailbreaks overlap in activation space.** 1,494 textually diverse
   attacks cluster tightly — farthest-point sampling beats random/taxonomy-
   based selection for safety tuning.

4. **Different models = different axes.** Llama contrasts "symbolic calculus"
   with "conceptual discrete reasoning"; Qwen contrasts it with
   "combinatorial strategy proofs."

## Hermes Proxy

Since Hermes accesses models via API (no activation access), this skill
substitutes TF-IDF text embeddings for activation vectors:

- AUTOSKILL: PCA on hidden state activations → orthogonal skill basis
- Hermes proxy: PCA on SKILL.md TF-IDF embeddings → orthogonal semantic basis

Same principle, different representation space. The behavioral findings
transfer directly: redundant clusters, coverage gaps, axis interpretation.

## Why TF-IDF Not Sentence Transformers

The Hermes venv pins huggingface-hub tightly. sentence-transformers requires
newer versions that conflict. TF-IDF avoids this entirely while capturing
structural similarity well enough for redundancy detection.

## Related Work

- Representation Engineering (Zou et al., 2023)
- Linear Representation Hypothesis (Park et al., 2023)
- Contrastive Activation Addition (Turner et al., 2023; Rimsky et al., 2024)
