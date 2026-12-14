"""Integrity and quality checks for the benchmark dataset.

Errors are problems that make the dataset unusable or inconsistent with the
pipeline (missing columns, duplicate keys, invalid answer keys, processed CSV
diverging from the interim one). Warnings are extraction heuristics: they point
to questions worth checking against the original PDFs, and do not fail the run.

No model is called and no file is modified. The dataset schema stays in
Portuguese, like the rest of the persisted data.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed" / "provas_tjdft_com_gabarito.csv"
INTERIM = ROOT / "data" / "interim" / "provas_tjdft.csv"
KEYS = ["id_prova", "Nquestao"]
OPTIONS = list("ABCDE")
REQUIRED = [*KEYS, "enunciado", *OPTIONS, "gabarito"]
VALID_ANSWER_KEYS = set(OPTIONS) | {"X"}
QUESTIONS_PER_EXAM = 100
# Text that belongs to the exam booklet layout, not to the question itself.
LAYOUT_MARKERS = re.compile(
    r"CESPE\s*\|\s*CEBRASPE|\|\|\s*\w*TJDFT\w*\s*\|\||\bBLOCO\s+[IVX]+\b|\bQUESTÃO\s+\d+\b|\f"
)
MAX_EXAMPLES = 5


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def format_keys(rows):
    keys = [f"{r['id_prova']} Q{r['Nquestao']}" for _, r in rows.iterrows()]
    extra = f" (+{len(keys) - MAX_EXAMPLES})" if len(keys) > MAX_EXAMPLES else ""
    return ", ".join(keys[:MAX_EXAMPLES]) + extra


def validate_dataset(processed_path=PROCESSED, interim_path=INTERIM):
    """Returns (errors, warnings, stats). stats has one row per exam."""
    errors, warnings = [], []
    try:
        df = read_csv(processed_path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return [f"Could not read {processed_path}: {exc}"], [], []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [f"Missing required columns: {', '.join(missing)}."], [], []
    if df.empty:
        return ["The dataset has no questions."], [], []

    for column in [*KEYS, "enunciado"]:
        empty = df[df[column].str.strip() == ""]
        if len(empty):
            errors.append(f"Empty `{column}` in {len(empty)} question(s): {format_keys(empty)}.")
    keys = df[KEYS].apply(lambda c: c.str.strip())
    duplicated = df[keys.duplicated(keep=False)]
    if len(duplicated):
        errors.append(f"Duplicate keys {KEYS}: {format_keys(duplicated)}.")
    answer_key = df["gabarito"].str.strip().str.upper()
    invalid = df[~answer_key.isin(VALID_ANSWER_KEYS)]
    if len(invalid):
        errors.append(f"Answer key outside A–E/X in {len(invalid)} question(s): {format_keys(invalid)}.")

    if interim_path is not None and Path(interim_path).exists():
        interim = read_csv(interim_path)
        shared = [c for c in interim.columns if c in df.columns]
        if list(interim.columns) != [c for c in df.columns if c != "gabarito"]:
            errors.append("The processed CSV columns are not the interim columns plus `gabarito`.")
        elif not interim.equals(df[shared]):
            errors.append("The processed CSV diverges from the interim CSV outside `gabarito`; "
                          "regenerate it with `src/gabaritos.py`.")

    for letter in OPTIONS:
        empty = df[df[letter].str.strip() == ""]
        if len(empty):
            warnings.append(f"Empty option {letter} in {len(empty)} question(s): {format_keys(empty)}.")
    for column in ["enunciado", *OPTIONS]:
        noisy = df[df[column].str.contains(LAYOUT_MARKERS)]
        if len(noisy):
            warnings.append(f"Page header/footer or question marker inside `{column}` in {len(noisy)} "
                            f"question(s): {format_keys(noisy)}.")
    options = df[OPTIONS].apply(lambda c: c.str.strip())
    repeated = df[options.apply(lambda r: len(set(r[r != ""])) < (r != "").sum(), axis=1)]
    if len(repeated):
        warnings.append(f"Identical options in {len(repeated)} question(s): {format_keys(repeated)}.")

    stats = []
    for exam, group in df.groupby(df["id_prova"].str.strip(), sort=True):
        numbers = pd.to_numeric(group["Nquestao"], errors="coerce")
        if len(group) != QUESTIONS_PER_EXAM:
            warnings.append(f"Exam {exam} has {len(group)} questions (expected {QUESTIONS_PER_EXAM}).")
        if numbers.isna().any() or sorted(numbers) != list(range(1, len(group) + 1)):
            warnings.append(f"Exam {exam}: question numbers are not the sequence 1..{len(group)}.")
        group_key = group["gabarito"].str.strip().str.upper()
        stats.append({
            "id_prova": exam,
            "questions": len(group),
            "evaluable": int(group_key.isin(OPTIONS).sum()),
            "annulled": int((group_key == "X").sum()),
            "distribution": " ".join(f"{l}:{int((group_key == l).sum())}" for l in OPTIONS),
        })
    return errors, warnings, stats


def build_summary(path, errors, warnings, stats):
    status = "❌ errors" if errors else ("⚠️ warnings" if warnings else "✅ ok")
    lines = [f"## Dataset validation: {status}", "", f"`{path}`", ""]
    if stats:
        lines += ["| Exam | Questions | Evaluable | Annulled (X) | Answer key distribution |",
                  "| --- | ---: | ---: | ---: | --- |"]
        lines += [f"| {s['id_prova']} | {s['questions']} | {s['evaluable']} | {s['annulled']} | {s['distribution']} |"
                  for s in stats]
        lines += [f"| **Total** | {sum(s['questions'] for s in stats)} | {sum(s['evaluable'] for s in stats)} | "
                  f"{sum(s['annulled'] for s in stats)} | |", ""]
    if errors:
        lines += ["### Errors", "", *[f"- {e}" for e in errors], ""]
    if warnings:
        lines += ["### Warnings (extraction heuristics, not blocking)", "",
                  *[f"- {w}" for w in warnings], "",
                  "Warnings do not prove an extraction error; check the questions against the original PDFs.", ""]
    return "\n".join(lines) + "\n"


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT)
    except ValueError:
        return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROCESSED, help="Processed CSV to check.")
    parser.add_argument("--interim", type=Path, default=INTERIM,
                        help="Interim CSV the processed one must match (outside `gabarito`).")
    parser.add_argument("--summary", type=Path,
                        help="Appends the Markdown report to this file (e.g. $GITHUB_STEP_SUMMARY).")
    args = parser.parse_args(argv)
    errors, warnings, stats = validate_dataset(args.dataset, args.interim)
    summary = build_summary(relative(args.dataset), errors, warnings, stats)
    print(summary)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(summary)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
