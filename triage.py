"""issue-triage-ai v1: fetch GitHub issues and classify them with a zero-shot model.

Usage:
    python triage.py --repo huggingface/datasets --limit 20
"""

import argparse
import csv
import os
import re

import requests

MODEL_NAME = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"

# The model reads the description on the left; we save the short name on the right.
CATEGORIES = {
    "a bug report about something broken": "bug",
    "a request for a new feature or improvement": "feature",
    "a question asking for help": "question",
}


def fetch_issues(repo, limit):
    """Return the most recent issues of a public repo, without pull requests."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")  # optional: raises the rate limit
    if token:
        headers["Authorization"] = f"Bearer {token}"

    issues = []
    page = 1
    while len(issues) < limit:
        response = requests.get(
            f"https://api.github.com/repos/{repo}/issues",
            headers=headers,
            params={"state": "all", "per_page": 100, "page": page},
            timeout=30,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        # GitHub's API returns pull requests as issues too, so we skip them.
        issues.extend(item for item in batch if "pull_request" not in item)
        page += 1
    return issues[:limit]


def build_text(issue):
    """Join title and body, removing code blocks and extra spaces."""
    body = re.sub(r"```.*?```", " ", issue["body"] or "", flags=re.DOTALL)
    text = f"{issue['title']}. {body}"
    return re.sub(r"\s+", " ", text).strip()[:1500]


def classify(classifier, text):
    """Return (category, confidence) for one issue."""
    result = classifier(
        text,
        candidate_labels=list(CATEGORIES),
        hypothesis_template="This text is {}.",
    )
    return CATEGORIES[result["labels"][0]], result["scores"][0]


def main():
    parser = argparse.ArgumentParser(description="Classify GitHub issues with NLP.")
    parser.add_argument("--repo", default="huggingface/datasets", help="owner/name")
    parser.add_argument("--limit", type=int, default=20, help="number of issues")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    print(f"Fetching issues from {args.repo}...")
    issues = fetch_issues(args.repo, args.limit)
    print(f"Got {len(issues)} issues. Loading the model...")

    from transformers import pipeline  # imported here because it is slow to load

    classifier = pipeline("zero-shot-classification", model=MODEL_NAME)

    rows = []
    for issue in issues:
        category, confidence = classify(classifier, build_text(issue))
        rows.append(
            {
                "repo": args.repo,
                "number": issue["number"],
                "created_at": issue["created_at"],
                "title": issue["title"],
                "original_labels": "|".join(l["name"] for l in issue["labels"]),
                "predicted": category,
                "confidence": round(confidence, 3),
                "url": issue["html_url"],
            }
        )
        print(f"{category:<9} {confidence:.0%}  #{issue['number']} {issue['title'][:70]}")

    if not rows:
        print("No issues found.")
        return

    with open(args.output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()