#!/usr/bin/env bash
# install.sh — Install Hermes Skill PCA
set -euo pipefail

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
SKILL_DIR="$HERMES_HOME/skills/hermes-agent/skill-pca"
SCRIPT_DIR="$HERMES_HOME/scripts"

echo "Installing Hermes Skill PCA..."
echo "  Hermes home: $HERMES_HOME"

# Create directories
mkdir -p "$SKILL_DIR" "$SCRIPT_DIR"

# Install skill
cp SKILL.md "$SKILL_DIR/"
echo "  ✓ SKILL.md → $SKILL_DIR/"

# Install script
cp scripts/skill_pca.py "$SCRIPT_DIR/"
chmod +x "$SCRIPT_DIR/skill_pca.py"
echo "  ✓ skill_pca.py → $SCRIPT_DIR/"

# Verify
echo ""
echo "Installation complete. Test with:"
echo "  python3 $SCRIPT_DIR/skill_pca.py --top-redundant 5"
echo ""
echo "Or from within Hermes: /skill health"
