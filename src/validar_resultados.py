"""Consistency and traceability checks for committed benchmark results.

Each run is a pair `resultados_*.csv` + `*.progresso.json` under `resultados/`.
The progress JSON is the source of truth; for every run this script checks that:

- the JSON has the structure written by `src/teste_modelo_aut.py`, and the file
  names match the model, input, provider and reasoning recorded in it;
- `entrada_sha256` identifies a version of the input dataset, either the current
  file or one from the Git history, with LF or CRLF line endings (a Windows
  checkout converts the CSV to CRLF, which changes the hash but not the data);
- `prompts_sha256` is reproduced from that dataset and the recorded template;
- every record belongs to the dataset, appears once and has a `letra` equal to
  what the current extractor reads from `resposta_bruta`;
- the CSV is exactly the one rebuilt from the JSON (same merge, same `acertou`),
  ignoring only line endings.

Errors fail the run. Warnings (partial runs, inference failures, a protocol that
differs from the current script, prompts sent with CRLF) are reported but do not
fail it. `resultados/invalidos` is skipped: it is documented as invalid history.
No model is called and no file is modified.
"""

import argparse
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src import teste_modelo_aut as b

RESULTS_DIR = b.OUTPUT_DIR
SKIPPED_DIRS = ("invalidos",)
REQUIRED_CONFIG = ("versao", "modelo", "arquivo", "entrada_sha256", "system", "template",
                   "opcoes", "raciocinio", "prompts_sha256")
REASONING = {"desligado": False, "padrao_do_modelo_sem_override": True}
LOADING_STATES = {"GPU", "CPU", "CPU/GPU parcial", "desconhecido"}
NUMERIC_FIELDS = ("tempo_s", "tokens_prompt", "tokens_saida")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def line_ending_variants(data):
    """The bytes as stored plus their LF and CRLF forms, labelled."""
    lf = data.replace(b"\r\n", b"\n")
    return {"LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}


def git_versions(path, root):
    """(short commit, bytes) for every committed version of `path`, newest first."""
    try:
        relative = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        commits = subprocess.run(
            ["git", "log", "--format=%H", "--", relative], cwd=root,
            capture_output=True, text=True, check=True,
        ).stdout.split()
    except (ValueError, OSError, subprocess.CalledProcessError):
        return
    for commit in commits:
        try:
            data = subprocess.run(["git", "show", f"{commit}:{relative}"], cwd=root,
                                  capture_output=True, check=True).stdout
        except subprocess.CalledProcessError:
            continue  # The file did not exist at this commit (e.g. deleted).
        yield commit[:7], data


class DatasetResolver:
    """Finds the dataset version whose hash a run recorded; caches by hash."""

    def __init__(self, csv_dir=b.CSV_DIR, root=b.ROOT):
        self.csv_dir, self.root = Path(csv_dir), Path(root)
        self.found = {}
        self.searched_history = set()

    def _register(self, file, origin, data):
        for ending, variant in line_ending_variants(data).items():
            self.found.setdefault((file, sha256(variant)), (f"{origin}, {ending}", ending, variant))

    def resolve(self, file, digest):
        """Returns (origin, line ending, DataFrame) or None."""
        if Path(file).name != file or "\\" in file:
            return None
        path = self.csv_dir / f"{file}.csv"
        if (file, digest) not in self.found and path.exists():
            self._register(file, "current file", path.read_bytes())
        if (file, digest) not in self.found and file not in self.searched_history:
            self.searched_history.add(file)
            for commit, data in git_versions(path, self.root):
                self._register(file, f"commit {commit}", data)
        if (file, digest) not in self.found:
            return None
        origin, ending, data = self.found[(file, digest)]
        return origin, ending, parse_dataset(data)


def parse_dataset(data):
    """Same reading rules as `load_input` in the benchmark."""
    df = pd.read_csv(io.BytesIO(data), dtype={key: str for key in [*b.KEYS, "enunciado"]})
    for key in b.KEYS:
        df[key] = df[key].str.strip()
    return df


def prompts_hash(df, template):
    """`build_prompt` with the template recorded in the run instead of the current one."""
    prompts = []
    for _, row in df.iterrows():
        alternatives = "\n".join(f"{l}) {row[l]}" for l in "ABCDE" if pd.notna(row.get(l)))
        prompts.append(template.format(enunciado=row["enunciado"], alternativas=alternatives))
    return sha256(json.dumps(prompts, ensure_ascii=False).encode())


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def check_records(results, config, df, openrouter):
    errors = []
    valid_keys = set(df[b.KEYS].itertuples(index=False, name=None))
    seen = set()
    for i, r in enumerate(results):
        where = f"record {i + 1}"
        if not isinstance(r, dict) or set(r) != set(b.RESULT_FIELDS):
            errors.append(f"{where}: fields differ from {b.RESULT_FIELDS}.")
            continue
        key = (r["id_prova"], r["Nquestao"])
        where = f"record {i + 1} ({key[0]} Q{key[1]})"
        if r["modelo"] != config["modelo"] or r["arquivo"] != config["arquivo"]:
            errors.append(f"{where}: `modelo`/`arquivo` differ from the configuration.")
        if key not in valid_keys:
            errors.append(f"{where}: question not in the dataset.")
        elif key in seen:
            errors.append(f"{where}: duplicate question.")
        seen.add(key)
        if r["erro"] is not None and not (isinstance(r["erro"], str) and r["erro"]):
            errors.append(f"{where}: `erro` must be null or a non-empty text.")
        if r["erro"] and (r["resposta_bruta"] is not None or r["letra"] is not None):
            errors.append(f"{where}: a failed attempt cannot have an answer or a letter.")
        if r["letra"] != b.extract_letter(r["resposta_bruta"]):
            errors.append(f"{where}: `letra` {r['letra']!r} differs from the extractor's "
                          f"{b.extract_letter(r['resposta_bruta'])!r}.")
        for field in NUMERIC_FIELDS:
            if r[field] is not None and not is_number(r[field]):
                errors.append(f"{where}: `{field}` must be null or a non-negative number.")
        if r["possivel_truncamento"] not in (None, True, False):
            errors.append(f"{where}: `possivel_truncamento` must be null or boolean.")
        expected_loading = {"openrouter"} if openrouter else LOADING_STATES
        if r["carregamento"] not in expected_loading:
            errors.append(f"{where}: `carregamento` {r['carregamento']!r} is not valid for this provider.")
        if len(errors) >= 20:
            errors.append("Too many record errors; stopping here.")
            break
    return errors


def compare_csv(csv_path, expected):
    """Compares as text cell by cell, ignoring only line endings."""
    def normalize(text):
        return pd.read_csv(io.StringIO(text.replace("\r\n", "\n")), dtype=str, keep_default_na=False)
    try:
        actual = normalize(csv_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return [f"Could not read the CSV: {exc}"]
    rebuilt = normalize(expected.to_csv(index=False))
    if list(actual.columns) != list(rebuilt.columns):
        return ["CSV columns differ from the ones rebuilt from the JSON."]
    if actual.shape != rebuilt.shape:
        return [f"CSV has {len(actual)} rows; the JSON rebuilds {len(rebuilt)}."]
    different = [c for c in rebuilt.columns if not actual[c].equals(rebuilt[c])]
    if different:
        return [f"CSV differs from the one rebuilt from the JSON in: {', '.join(different)}. "
                "Rebuild it with `uv run benchmark --resume` using the same arguments."]
    return []


def validate_run(progress_path, resolver, results_dir=RESULTS_DIR):
    """Returns a dict with the run identification, metrics, errors and warnings."""
    progress_path = Path(progress_path)
    csv_path = progress_path.with_name(progress_path.name.replace(".progresso.json", ".csv"))
    run = {"path": progress_path.parent.relative_to(results_dir).as_posix() if progress_path.is_relative_to(results_dir)
           else progress_path.parent.as_posix(),
           "file": csv_path.name, "errors": [], "warnings": [], "report": None}
    errors, warnings = run["errors"], run["warnings"]
    try:
        state = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"Progress JSON missing or unreadable: {exc}")
        return run
    config = state.get("configuracao") if isinstance(state, dict) else None
    results = state.get("resultados") if isinstance(state, dict) else None
    if not isinstance(config, dict) or not isinstance(results, list):
        errors.append("Progress JSON must have `configuracao` (object) and `resultados` (list).")
        return run
    missing = [k for k in REQUIRED_CONFIG if k not in config]
    if missing:
        errors.append(f"Configuration without: {', '.join(missing)}.")
        return run
    run.update(model=config["modelo"], provider=config.get("provedor", "ollama"),
               reasoning=config["raciocinio"])
    if config["versao"] != 1:
        errors.append(f"Unknown configuration version {config['versao']!r}.")
    if config["raciocinio"] not in REASONING:
        errors.append(f"Unknown `raciocinio` value {config['raciocinio']!r}.")
        return run
    if config.get("provedor") not in (None, "openrouter"):
        errors.append(f"Unknown `provedor` {config['provedor']!r}.")
        return run
    openrouter = config.get("provedor") == "openrouter"
    reasoning = REASONING[config["raciocinio"]]

    expected_name = b.output_path(config["modelo"], config["arquivo"], ".", openrouter, reasoning).name
    if csv_path.name != expected_name:
        errors.append(f"File name `{csv_path.name}` does not match the configuration (expected `{expected_name}`).")
    if not csv_path.exists():
        errors.append(f"CSV `{csv_path.name}` is missing next to the progress JSON.")

    current = {"system": b.SYSTEM, "template": b.TEMPLATE, "opcoes": b.options(openrouter)}
    changed = [k for k, v in current.items() if config[k] != v]
    if not openrouter and config.get("keep_alive") != "30m":
        changed.append("keep_alive")
    if changed:
        warnings.append(f"Protocol differs from the current script in: {', '.join(changed)}. "
                        "Not comparable with runs of the current protocol.")

    found = resolver.resolve(config["arquivo"], config["entrada_sha256"])
    if found is None:
        errors.append(f"No version of the input `{config['arquivo']}` (current file or Git history, "
                      f"LF or CRLF) has the recorded `entrada_sha256` {config['entrada_sha256'][:12]}….")
        return run
    origin, ending, df = found
    run["dataset"] = origin
    if prompts_hash(df, config["template"]) != config["prompts_sha256"]:
        errors.append("`prompts_sha256` is not reproduced from the dataset and the recorded template.")
    elif ending == "CRLF":
        warnings.append("Run made on a CRLF checkout of the dataset (Windows): the prompts carry `\\r\\n` "
                        "line breaks. Same questions, but prompts not byte-identical to LF runs.")
    if origin.startswith("commit"):
        warnings.append(f"Made on an older dataset version ({origin}); not comparable with the current dataset.")

    record_errors = check_records(results, config, df, openrouter)
    errors.extend(record_errors)
    if record_errors:
        return run
    total = b.merge_results(df, results)
    if csv_path.exists():
        errors.extend(compare_csv(csv_path, total))
    report = b.build_report(total)
    run["report"] = report
    if report["partial"]:
        warnings.append(f"Partial run: {report['processed']}/{report['total_questions']} questions processed.")
    if report["inference_failures"]:
        warnings.append(f"{report['inference_failures']} inference failure(s), counted as incorrect; "
                        "redo with `--resume --redo-errors`.")
    return run


def find_runs(results_dir=RESULTS_DIR):
    """Progress JSONs, plus result CSVs left without one (reported as errors)."""
    results_dir = Path(results_dir)
    def skipped(p):
        return p.relative_to(results_dir).parts[0] in SKIPPED_DIRS
    progresses = sorted(p for p in results_dir.rglob("*.progresso.json") if not skipped(p))
    expected_csvs = {p.with_name(p.name.replace(".progresso.json", ".csv")) for p in progresses}
    orphans = sorted(p for p in results_dir.rglob("resultados_*.csv")
                     if not skipped(p) and p not in expected_csvs)
    return progresses, orphans


def validate_all(results_dir=RESULTS_DIR, csv_dir=b.CSV_DIR, root=b.ROOT):
    results_dir = Path(results_dir)
    resolver = DatasetResolver(csv_dir, root)
    progresses, orphans = find_runs(results_dir)
    runs = [validate_run(p, resolver, results_dir) for p in progresses]
    for csv in orphans:
        runs.append({"path": csv.parent.relative_to(results_dir).as_posix(), "file": csv.name,
                     "errors": ["Result CSV without its `.progresso.json`: it cannot be checked or resumed."],
                     "warnings": [], "report": None})
    return runs


def format_accuracy(report):
    return f"{report['accuracy']:.2%}" if report and report["accuracy"] is not None else "–"


def build_summary(runs):
    n_errors = sum(1 for r in runs if r["errors"])
    n_warnings = sum(1 for r in runs if r["warnings"] and not r["errors"])
    status = "❌ errors" if n_errors else ("⚠️ warnings" if n_warnings else "✅ ok")
    lines = [f"## Results validation: {status}", "",
             f"{len(runs)} run(s): {len(runs) - n_errors - n_warnings} ok, {n_warnings} with warnings, "
             f"{n_errors} with errors.", "",
             "| Run | Model | Provider | Reasoning | Processed | Evaluated | Correct | Accuracy | "
             "No valid letter | Failures | Status |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in sorted(runs, key=lambda r: r["path"]):
        rep = r["report"]
        status = "❌" if r["errors"] else ("⚠️" if r["warnings"] else "✅")
        reasoning = {"desligado": "off", "padrao_do_modelo_sem_override": "model default"}.get(r.get("reasoning"), "–")
        cells = [f"`{r['path']}`", f"`{r.get('model', '–')}`", r.get("provider", "–"), reasoning]
        if rep:
            cells += [f"{rep['processed']}/{rep['total_questions']}", str(rep["evaluated"]), str(rep["correct"]),
                      format_accuracy(rep), str(rep["no_valid_letter"]), str(rep["inference_failures"])]
        else:
            cells += ["–"] * 6
        lines.append("| " + " | ".join(cells + [status]) + " |")
    lines.append("")
    details = [r for r in sorted(runs, key=lambda r: r["path"]) if r["errors"] or r["warnings"]]
    if details:
        lines += ["### Details", ""]
        for r in details:
            lines.append(f"**`{r['path']}/{r['file']}`**")
            lines += [f"- ❌ {e}" for e in r["errors"]]
            lines += [f"- ⚠️ {w}" for w in r["warnings"]]
            lines.append("")
    lines += ["Accuracy counts only questions with an A–E answer key. Runs with different models, providers, "
              "reasoning modes or dataset versions are not directly comparable.", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Folder with the result runs.")
    parser.add_argument("--data-dir", type=Path, default=b.CSV_DIR,
                        help="Folder with the input datasets (`arquivo` in each run).")
    parser.add_argument("--summary", type=Path,
                        help="Appends the Markdown report to this file (e.g. $GITHUB_STEP_SUMMARY).")
    args = parser.parse_args(argv)
    runs = validate_all(args.results_dir.resolve(), args.data_dir.resolve())
    summary = build_summary(runs)
    print(summary)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(summary)
    return 1 if any(r["errors"] for r in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
