# issue-triage-ai

An AI tool that reads GitHub issues and classifies them as **bug**, **feature** or **question**, using NLP and the GitHub REST API.

## Example output

```
bug       92%  #9397 [Bug]: Data files with uppercase extensions (e.g. train.CSV) are silen
bug       95%  #9337 IterableDataset crashes when an empty torch directory is mistaken for
```

## How it works

1. Fetches recent issues from any public repository with the GitHub REST API
2. Cleans the text and removes code blocks
3. Classifies each issue with a zero-shot model (DeBERTa-v3-xsmall)
4. Saves the predictions and confidence scores to a CSV file

## Usage

```
pip install requests transformers torch
python triage.py --repo huggingface/datasets --limit 20
```

Options:

- `--repo`: the repository to read (default: `huggingface/datasets`)
- `--limit`: the number of issues (default: 20)
- `--output`: the CSV file name (default: `predictions.csv`)

If you set a `GITHUB_TOKEN` environment variable, the script uses it to get a higher GitHub API limit.

## Status

In development. v1 is a zero-shot baseline that has not been formally evaluated yet. It tends to confuse some bug reports with feature requests or questions.

## Roadmap

- [x] v1: zero-shot baseline
- [ ] v2: fine-tuned model, evaluated against v1
- [ ] v3: duplicate issue detection
- [ ] v4: GitHub Action that labels new issues
