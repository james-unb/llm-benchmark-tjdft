"""Testes do dashboard com os dados reais do repositório.

Executar na raiz:  python -m unittest discover -s dashboard/tests -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

DASH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASH))

from core import data as D  # noqa: E402
from core import metrics as M  # noqa: E402

B = D.carregar()
R, EX = B.respostas, B.execucoes
FULL = {p: (1, 100) for p in R["id_prova"].unique()}


class TestDados(unittest.TestCase):
    def test_uma_execucao_por_pasta(self):
        self.assertEqual(EX["nome"].nunique(), len(EX))
        self.assertTrue(R.groupby("nome").size().eq(300).all())
        self.assertNotIn("invalidos", set(EX["execucao"]))

    def test_raciocinio_lido_do_progresso(self):
        self.assertEqual(set(EX["raciocinio"]), {"Com", "Sem"})
        self.assertTrue(EX.loc[EX["execucao"].str.contains("sem_raciocinio"), "raciocinio"].eq("Sem").all())

    def test_quantizacoes_e_repeticoes(self):
        nomes = set(EX["nome"])
        for n in ["12B · MXFP8", "12B · NVFP4", "31B · MXFP8", "31B · OpenRouter",
                  "E4B · Q8_0 · exec. 1", "E4B · Q8_0 · exec. 2", "E4B · Q8_0 (com raciocínio)"]:
            self.assertIn(n, nomes)

    def test_regra_original_sem_divergencia(self):
        self.assertEqual(B.alertas, [])


class TestMetricas(unittest.TestCase):
    def _res(self, nomes, iv=FULL):
        return M.resumo(M.filtrar(R, nomes, iv)).set_index("nome")

    def test_acuracias_conferidas(self):
        res = self._res(list(EX["nome"]))
        for nome, (k, n) in {"31B · MXFP8": (190, 278), "26B-A4B · OpenRouter (com raciocínio)": (171, 278),
                             "E4B · Q8_0 · exec. 2": (113, 278)}.items():
            self.assertEqual((res.loc[nome, "acertos"], res.loc[nome, "avaliadas"]), (k, n))

    def test_intervalos_por_prova(self):
        df = M.filtrar(R, ["31B · MXFP8"], {"2014": (1, 25), "2015_1": (40, 80)})
        self.assertEqual(len(df), 25 + 41)
        self.assertTrue(M.resumo(M.filtrar(R, ["31B · MXFP8"], {"2014": (3, 4)}))["acuracia"].isna().all())

    def test_agregado_e_razao_global(self):
        df = M.filtrar(R, ["12B · MXFP8"], FULL)
        pp = M.por_prova(df)
        self.assertAlmostEqual(M.resumo(df).iloc[0]["acuracia"], pp["acertos"].sum() / pp["avaliadas"].sum())

    def test_estatistica(self):
        self.assertAlmostEqual(M.mcnemar_exato(0, 5), 0.0625)
        lo, hi = M.wilson(171, 278)
        self.assertAlmostEqual(lo, 0.5565, places=3)
        self.assertAlmostEqual(hi, 0.6704, places=3)


class TestInterface(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(DASH / "app.py"), default_timeout=90)
        self.at.run()

    def _html(self):
        return " ".join(m.value for m in self.at.markdown)

    def _kpi(self, rot):
        m = re.search(rf'kpi-label">{rot}</div><div class="kpi-value[^"]*">(.*?)</div>', self._html())
        return m.group(1) if m else ""

    def _slider(self, prova):
        return next(w for w in self.at.select_slider if w.label == f"Prova {prova}")

    def _so_provas(self, ids):
        for p in FULL:
            self.at.checkbox(key=f"p_{p}").set_value(p in ids)

    def _so_modelos(self, nomes):
        for e, n in zip(EX["execucao"], EX["nome"]):
            if any(w.key == f"m_{e}" for w in self.at.checkbox):
                self.at.checkbox(key=f"m_{e}").set_value(n in nomes)

    def test_padrao_sem_raciocinio(self):
        self.assertFalse(self.at.exception)
        self.assertIn(">17</b> modelos", self._html())
        self.assertEqual(self._kpi("Questões avaliadas"), "278")
        self.assertIn("31B · MXFP8", self._kpi("Melhor modelo"))

    def test_filtro_raciocinio(self):
        self.at.segmented_control(key="f_rac").set_value("Ambos").run()
        self.assertIn(f">{len(EX)}</b> modelos", self._html())
        self.at.segmented_control(key="f_rac").set_value("Com").run()
        self.assertIn(f">{(EX['raciocinio'] == 'Com').sum()}</b> modelos", self._html())
        self.assertFalse(self.at.exception)

    def test_listas_selecionar_tudo(self):
        self.at.checkbox(key="all_mod").set_value(False).run()
        self.assertIn("Marque ao menos um modelo", self._html())
        self.at.checkbox(key="all_mod").set_value(True).run()
        self.assertIn(">17</b> modelos", self._html())

    def test_intervalos_e_restaurar(self):
        self._so_provas(["2014"])
        self._slider("2014").set_value((1, 25))
        self.at.run()
        q = B.questoes
        esperado = int(q[(q["id_prova"] == "2014") & q["Nquestao"].between(1, 25)]["avaliavel"].sum())
        self.assertEqual(self._kpi("Questões avaliadas"), str(esperado))
        self.at.button(key="rst_2014").click().run()
        self.assertEqual(self._slider("2014").value, (1, 100))
        self.assertFalse(self.at.exception)

    def test_um_modelo(self):
        self._so_modelos(["31B · MXFP8"])
        self.at.run()
        self.assertIn("Marque dois ou mais modelos", self._html())
        self.assertFalse(self.at.exception)

    def test_so_anuladas(self):
        self._so_provas(["2014"])
        self._slider("2014").set_value((3, 4))
        self.at.run()
        self.assertFalse(self.at.exception)
        self.assertIn("só tem questões anuladas", self._html())


if __name__ == "__main__":
    unittest.main()
