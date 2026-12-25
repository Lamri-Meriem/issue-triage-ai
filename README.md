# \# issue-triage-ai

# 

# An AI tool that reads GitHub issues and classifies them as \*\*bug\*\*, \*\*feature\*\* or \*\*question\*\*, using NLP and the GitHub REST API.

# 

# \## How it works

# 

# 1\. Fetches recent issues from any public repository with the GitHub REST API

# 2\. Cleans the text and removes code blocks

# 3\. Classifies each issue with a zero-shot model (DeBERTa-v3-xsmall)

# 4\. Saves the predictions and confidence scores to a CSV file

# 

# \## Usage

# 

# ```

# pip install requests transformers torch

# python triage.py --repo huggingface/datasets --limit 20

# ```

# 

# \## Status

# 

# In development. v1 is a zero-shot baseline that has not been formally evaluated yet. It tends to confuse some bug reports with feature requests or questions.

# 

# \## Roadmap

# 

# \- \[x] v1: zero-shot baseline

# \- \[ ] v2: fine-tuned model, evaluated against v1

# \- \[ ] v3: duplicate issue detection

# \- \[ ] v4: GitHub Action that labels new issues

