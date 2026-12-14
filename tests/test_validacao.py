import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src import teste_modelo_aut as b
from src import validar_base as vb
from src import validar_resultados as vr


def question(exam="p1", number="1", answer_key="C"):
    return {"Nquestao": number, "enunciado": f"Question {exam}/{number}\nsecond line",
            **{letter: f"Option {letter}" for letter in "ABCDE"},
            "questao_completa": f"Question {exam}/{number}", "id_prova": exam, "gabarito": answer_key}


ROWS = [question("p1", "1", "C"), question("p1", "2", "A"), question("p2", "1", "X")]


class FakeClient:
    """Answers every question with the next text; no network, no Ollama."""

    def __init__(self, answers):
        self.answers = iter(answers)

    def chat(self, **kwargs):
        if kwargs["messages"][1]["content"] == "Oi":
            return {"message": {"content": "Olá"}}
        return {"message": {"content": next(self.answers)}, "total_duration": 1e9,
                "prompt_eval_count": 10, "eval_count": 2}

    def show(self, model):
        return {}

    def ps(self):
        return {"models": [{"model": "model:latest", "size": 100, "size_vram": 100}]}


class ResultsValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data_dir = self.root / "data"
        self.results = self.root / "resultados"
        self.data_dir.mkdir()
        self.dataset = self.data_dir / "input.csv"
        pd.DataFrame(ROWS).to_csv(self.dataset, index=False, lineterminator="\n")

    def run_benchmark(self, answers=("Resposta: C", "Resposta: B", "Resposta: A"), folder="run", **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            b.run_model(models=("model",), files=("input",), csv_dir=self.data_dir,
                        output_dir=self.results / folder, client=FakeClient(answers), **kwargs)
        csv = b.output_path("model", "input", self.results / folder)
        return csv, csv.with_suffix(".progresso.json")

    def validate(self):
        return vr.validate_all(self.results, self.data_dir, self.root)

    def edit_progress(self, path, change):
        state = json.loads(path.read_text(encoding="utf-8"))
        change(state)
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def assert_single_run(self, errors=(), warnings=()):
        runs = self.validate()
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(len(run["errors"]), len(errors), run["errors"])
        for text, message in zip(errors, run["errors"]):
            self.assertIn(text, message)
        self.assertEqual(len(run["warnings"]), len(warnings), run["warnings"])
        for text, message in zip(warnings, run["warnings"]):
            self.assertIn(text, message)
        return run

    def test_untouched_run_is_valid_and_metrics_are_recomputed(self):
        self.run_benchmark()
        run = self.assert_single_run()
        report = run["report"]
        self.assertEqual((report["processed"], report["evaluated"], report["correct"]), (3, 2, 1))
        self.assertEqual(report["accuracy"], 0.5)

    def test_edited_letter_in_json_is_an_error(self):
        _, progress = self.run_benchmark()
        self.edit_progress(progress, lambda s: s["resultados"][1].update(letra="A"))
        self.assert_single_run(errors=["differs from the extractor"])

    def test_edited_csv_is_an_error(self):
        csv, _ = self.run_benchmark()
        df = pd.read_csv(csv, dtype=str, keep_default_na=False)
        df.loc[1, "acertou"] = "True"
        df.to_csv(csv, index=False)
        self.assert_single_run(errors=["CSV differs from the one rebuilt from the JSON in: acertou"])

    def test_csv_with_crlf_line_endings_is_accepted(self):
        csv, _ = self.run_benchmark()
        csv.write_bytes(csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        self.assert_single_run()

    def test_missing_csv_and_orphan_csv_are_errors(self):
        csv, _ = self.run_benchmark()
        orphan = self.results / "other" / csv.name
        orphan.parent.mkdir()
        shutil.move(csv, orphan)
        runs = sorted(self.validate(), key=lambda r: r["path"])
        self.assertIn("is missing next to the progress JSON", " ".join(runs[1]["errors"]))
        self.assertIn("without its `.progresso.json`", runs[0]["errors"][0])

    def test_duplicate_and_unknown_questions_are_errors(self):
        _, progress = self.run_benchmark()
        self.edit_progress(progress, lambda s: s["resultados"].append(dict(s["resultados"][0])))
        self.assert_single_run(errors=["duplicate question"])
        self.edit_progress(progress, lambda s: s["resultados"][-1].update(id_prova="p9"))
        self.assert_single_run(errors=["question not in the dataset"])

    def test_unknown_dataset_hash_is_an_error(self):
        _, progress = self.run_benchmark()
        self.edit_progress(progress, lambda s: s["configuracao"].update(entrada_sha256="0" * 64))
        self.assert_single_run(errors=["has the recorded `entrada_sha256`"])

    def test_prompt_hash_and_protocol_are_checked(self):
        _, progress = self.run_benchmark()
        self.edit_progress(progress, lambda s: s["configuracao"].update(template=b.TEMPLATE + " "))
        self.assert_single_run(errors=["`prompts_sha256` is not reproduced"],
                               warnings=["Protocol differs from the current script in: template"])

    def test_file_name_must_match_configuration(self):
        csv, progress = self.run_benchmark()
        renamed = csv.with_name(csv.name.replace("_sem_raciocinio", ""))
        csv.rename(renamed)
        progress.rename(renamed.with_suffix(".progresso.json"))
        self.assert_single_run(errors=["does not match the configuration"])

    def test_partial_run_and_failures_are_warnings(self):
        _, progress = self.run_benchmark()
        self.edit_progress(progress, lambda s: s["resultados"].pop())
        csv = progress.with_name(progress.name.replace(".progresso.json", ".csv"))
        df = b.merge_results(vr.parse_dataset(self.dataset.read_bytes()),
                             json.loads(progress.read_text(encoding="utf-8"))["resultados"])
        df.to_csv(csv, index=False)
        self.assert_single_run(warnings=["Partial run: 2/3"])

    def test_run_on_crlf_checkout_is_accepted_with_a_warning(self):
        self.dataset.write_bytes(self.dataset.read_bytes().replace(b"\n", b"\r\n"))
        self.run_benchmark()
        self.dataset.write_bytes(self.dataset.read_bytes().replace(b"\r\n", b"\n"))
        run = self.assert_single_run(warnings=["CRLF checkout"])
        self.assertEqual(run["dataset"], "current file, CRLF")

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_run_on_an_older_committed_dataset_is_found_in_git_history(self):
        def git(*args):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=self.root,
                           check=True, capture_output=True)
        git("init", "-q")
        git("add", "data/input.csv")
        git("commit", "-q", "-m", "old dataset")
        self.run_benchmark()
        rows = [{**ROWS[0], "enunciado": "Changed"}, *ROWS[1:]]
        pd.DataFrame(rows).to_csv(self.dataset, index=False, lineterminator="\n")
        run = self.assert_single_run(warnings=["older dataset version"])
        self.assertTrue(run["dataset"].startswith("commit "))

    def test_invalid_results_folder_is_skipped(self):
        csv, _ = self.run_benchmark(folder="invalidos")
        self.assertEqual(self.validate(), [])

    def test_summary_lists_runs_and_cli_exit_code(self):
        _, progress = self.run_benchmark()
        summary_file = self.root / "summary.md"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(vr.main(["--results-dir", str(self.results), "--data-dir", str(self.data_dir),
                                     "--summary", str(summary_file)]), 0)
        self.assertIn("| `run` | `model` | ollama | off | 3/3 | 2 | 1 | 50.00% |", summary_file.read_text("utf-8"))
        self.edit_progress(progress, lambda s: s["resultados"][0].update(letra="E"))
        summary = vr.build_summary(self.validate())
        self.assertIn("## Results validation: ❌ errors", summary)


class DatasetValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.processed = self.root / "processed.csv"
        self.interim = self.root / "interim.csv"

    def write(self, rows, interim_rows=None):
        df = pd.DataFrame(rows)
        df.to_csv(self.processed, index=False)
        interim = pd.DataFrame(interim_rows if interim_rows is not None else rows).drop(columns="gabarito")
        interim.to_csv(self.interim, index=False)
        return vb.validate_dataset(self.processed, self.interim)

    def test_clean_dataset(self):
        rows = [question("p1", str(n), "A") for n in range(1, 101)]
        errors, warnings, stats = self.write(rows)
        self.assertEqual((errors, warnings), ([], []))
        self.assertEqual(stats[0]["evaluable"], 100)

    def test_errors(self):
        cases = [
            ([question(answer_key="F")], "Answer key outside A–E/X"),
            ([question(), question()], "Duplicate keys"),
            ([{**question(), "enunciado": ""}], "Empty `enunciado`"),
        ]
        for rows, message in cases:
            with self.subTest(message=message):
                errors, _, _ = self.write(rows)
                self.assertIn(message, " ".join(errors))

    def test_processed_must_match_interim(self):
        errors, _, _ = self.write([question()], [{**question(), "A": "Other"}])
        self.assertIn("diverges from the interim CSV", errors[0])

    def test_extraction_warnings(self):
        rows = [{**question(number="1"), "E": "Text\n\x0cCESPE | CEBRASPE – TJDFT – Aplicação: 2014"},
                {**question(number="2"), "B": ""},
                {**question(number="3"), "C": "Option A"}]
        errors, warnings, _ = self.write(rows)
        self.assertEqual(errors, [])
        joined = " ".join(warnings)
        for message in ["inside `E` in 1 question(s): p1 Q1", "Empty option B in 1 question(s): p1 Q2",
                        "Identical options in 1 question(s): p1 Q3", "has 3 questions (expected 100)"]:
            self.assertIn(message, joined)


if __name__ == "__main__":
    unittest.main()
