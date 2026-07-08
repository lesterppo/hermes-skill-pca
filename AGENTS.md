# AGENTS.md — Hermes Skill PCA

Privacy-safe standalone tool for analyzing Hermes Agent skill redundancy.

## Project structure

```
hermes-skill-pca/
├── README.md           # Quick start and overview
├── AGENTS.md           # This file — development guide
├── LICENSE             # MIT
├── install.sh          # One-step installer
├── SKILL.md            # Hermes skill file (load with /skill pca)
├── scripts/
│   └── skill_pca.py    # The PCA analyzer (264 lines, TF-IDF + sklearn)
├── tests/
│   └── test_skill_pca.py  # Reliability audit (35 tests)
└── references/
    └── autoskill-paper-summary.md  # Background on the AUTOSKILL paper
```

## Design decisions

- **TF-IDF, not sentence-transformers.** Avoids huggingface-hub version
  conflicts in Hermes venv. Still captures structural similarity well.
- **Privacy-safe.** Uses `get_hermes_home()` for all paths — no hardcoded
  home directories, no personal identifiers, no API keys.
- **Excludes .archive/ by default.** Archive skills are older versions of
  active skills and would artificially inflate redundancy scores.
- **CLI + skill, not a Hermes tool.** Follows the footprint ladder — this
  runs occasionally, not every turn. A skill + script is the right level.

## Privacy rules

- All paths use `get_hermes_home()`, never `Path.home() / ".hermes"`
- No email addresses, no personal usernames in source
- No API keys or credentials
- The public repo is a mirror of the local version with paths generalized

## Testing

```bash
python3 tests/test_skill_pca.py
```

Target: 35/35 pass. The one expected failure ("top pair is plan/writing-plans")
is obsolete after archiving that pair — update the expected pair in the test.

## Related

- AUTOSKILL paper: arxiv 2604.17614
- Hermes Agent: https://github.com/NousResearch/hermes-agent
