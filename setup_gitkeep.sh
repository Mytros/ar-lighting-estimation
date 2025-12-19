#!/bin/bash
# Create .gitkeep files to preserve empty directory structure on GitHub

echo "Creating .gitkeep files..."

# Data directories
touch data/generated/images/.gitkeep
touch data/generated/labels/.gitkeep
touch data/raw/hdri/.gitkeep

# Model directories
touch checkpoints/.gitkeep
touch models_onnx/.gitkeep

# Output directories
touch results/.gitkeep
touch runs/.gitkeep

# Lens Studio
touch lens_studio/.gitkeep

echo "✓ Directory structure preserved!"
echo "Now you can commit and push to GitHub without large files"