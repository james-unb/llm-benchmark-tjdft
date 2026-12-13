"""Carregamento e validação dos dados do benchmark (somente leitura).

Fontes:
- data/processed/provas_tjdft_com_gabarito.csv  -> questões e gabarito oficial
- resultados/<pasta>/*.csv + *.progresso.json    -> uma execução por pasta
  (resultados/invalidos/ é ignorada, conforme o README dessa pasta)

Cada PASTA é uma execução. O nome exibido combina tamanho, quantização,
provedor, raciocínio (campo `raciocinio` do .progresso.json) e, quando a mesma
configuração foi rodada mais de uma vez (sufixo _v2 na pasta), o nº da execução.

Regra de acerto = src/teste_modelo_aut.py (merge_results): gabarito X (anulada)
fica fora; acerto = letra == gabarito sem erro; sem letra / falha = não acerto.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
QUESTOES_CSV = REPO / "data" / "processed" / "provas_tjdft_com_gabarito.csv"
RESULTADOS_DIR = REPO / "resultados"
PASTAS_IGNORADAS = {"invalidos"}
LETRAS = list("ABCDE")
ORDEM_TAMANHO = ["E2B", "E4B", "12B", "26B", "31B"]

ACERTO, ERRO, SEM_LETRA, FALHA, ANULADA = (
    "Acerto", "Erro", "Sem letra válida", "Falha de inferência", "Anulada")


@dataclass
class Benchmark:
    questoes: pd.DataFrame
    respostas: pd.DataFrame
    execucoes: pd.DataFrame
    familia: str | None = None
    alertas: list[str] = field(default_factory=list)


def rotulo_prova(id_prova: str) -> str:
    return id_prova.replace("_", "/")


def chave_prova(id_prova: str) -> tuple:
    return tuple(int(p) for p in re.findall(r"\d+", id_prova))


def descrever_modelo(modelo: str) -> dict:
    """Família, tamanho e quantização a partir do identificador do modelo."""
    base = modelo.split("/")[-1].lower()
    familia = "Gemma 4" if re.search(r"gemma-?4", base) else modelo.split(":")[0]
    m = re.search(r"(?<![a-z0-9])(e\d+b|\d+b-a\d+b|\d+b)(?![a-z0-9])", base.replace(":", " "))
    tamanho = m.group(1).upper() if m else "?"
    if "mlx-bf16" in base:
        quant = "MLX BF16"
    elif "mxfp8" in base:
        quant = "MXFP8"
    elif "nvfp4" in base:
        quant = "NVFP4"
    elif "q4_k_m" in base:
        quant = "Q4_K_M"
    elif "q8_0" in base:
        quant = "Q8_0"
    elif "bf16" in base:
        quant = "BF16"
    else:
        quant = ""
    grupo = re.match(r"(E?\d+B)", tamanho)
    return {"familia": familia, "tamanho": tamanho, "quant": quant,
            "grupo": grupo.group(1) if grupo else tamanho}


def carregar_questoes(caminho: Path = QUESTOES_CSV) -> pd.DataFrame:
    q = pd.read_csv(caminho, dtype={"id_prova": str})
    q["gabarito"] = q["gabarito"].astype(str).str.strip().str.upper()
    q["avaliavel"] = q["gabarito"].isin(LETRAS)
    q["prova"] = q["id_prova"].map(rotulo_prova)
    q["alternativas_ausentes"] = q[LETRAS].isna().sum(axis=1)
    return q[["id_prova", "prova", "Nquestao", "enunciado", *LETRAS, "gabarito", "avaliavel",
              "alternativas_ausentes"]]


def _config(csv: Path) -> dict:
    js = csv.with_name(csv.name.replace(".csv", ".progresso.json"))
    if not js.exists():
        return {}
    with open(js, encoding="utf-8") as fh:
        return json.load(fh).get("configuracao", {})


def _bool(s: pd.Series) -> pd.Series:
    return s.map({True: True, False: False, "True": True, "False": False}).astype("boolean")


def carregar(resultados_dir: Path = RESULTADOS_DIR, questoes_csv: Path = QUESTOES_CSV) -> Benchmark:
    questoes = carregar_questoes(questoes_csv)
    alertas: list[str] = []
    frames, metas = [], []

    for csv in sorted(resultados_dir.glob("*/*.csv")):
        pasta = csv.parent.name
        if pasta in PASTAS_IGNORADAS:
            continue
        r = pd.read_csv(csv, dtype={"id_prova": str, "letra": str})
        cfg = _config(csv)
        modelo = r["modelo"].mode().iat[0]
        provedor = cfg.get("provedor") or ("openrouter" if (r["carregamento"] == "openrouter").all() else "ollama")
        rac = cfg.get("raciocinio")
        raciocinio = "Sem" if rac == "desligado" else ("Com" if rac else "Não informado")
        n_exec = int(m.group(1)) if (m := re.search(r"_v(\d+)$", pasta)) else 1
        info = descrever_modelo(modelo)
        opc = cfg.get("opcoes", {})
        metas.append({"execucao": pasta, "modelo": modelo, "provedor": provedor, "raciocinio": raciocinio,
                      "n_exec": n_exec, **info, "temperatura": opc.get("temperature"),
                      "seed": opc.get("seed"), "num_ctx": opc.get("num_ctx"),
                      "entrada_sha256": cfg.get("entrada_sha256")})
        frames.append(r.assign(execucao=pasta))

    if not frames:
        raise FileNotFoundError(f"Nenhum CSV de resultados em {resultados_dir}")

    ex = pd.DataFrame(metas)
    # ---- nomes de exibição ----------------------------------------------------
    familias = ex["familia"].unique()
    familia = familias[0] if len(familias) == 1 else None
    ex["base"] = [(f"{f} " if familia is None else "") + t + (f" · {q}" if q else "")
                  + (" · OpenRouter" if p == "openrouter" else "")
                  for f, t, q, p in zip(ex["familia"], ex["tamanho"], ex["quant"], ex["provedor"])]
    repetidas = ex.groupby(["base", "raciocinio"])["execucao"].transform("size") > 1
    ex["nome"] = (ex["base"] + [f" · exec. {n}" if rep else "" for n, rep in zip(ex["n_exec"], repetidas)]
                  + [" (com raciocínio)" if r == "Com" else "" for r in ex["raciocinio"]])
    if ex["nome"].duplicated().any():
        dup = ex.loc[ex["nome"].duplicated(keep=False), "execucao"].tolist()
        alertas.append(f"Execuções com mesmo rótulo, diferenciadas pela pasta: {dup}")
        ex.loc[ex["nome"].duplicated(keep=False), "nome"] += " [" + ex["execucao"] + "]"
    ex["ordem_tam"] = ex["grupo"].map({g: i for i, g in enumerate(ORDEM_TAMANHO)}).fillna(99)
    ex = ex.sort_values(["ordem_tam", "tamanho", "provedor", "quant", "raciocinio", "n_exec"]).reset_index(drop=True)

    r = pd.concat(frames, ignore_index=True)
    r = r.drop(columns=[c for c in ("prova",) if c in r.columns])
    r = r.rename(columns={"gabarito": "gabarito_execucao", "acertou": "acertou_gravado",
                          "avaliavel": "avaliavel_execucao"})
    r = r.merge(ex[["execucao", "nome", "raciocinio", "grupo"]], on="execucao", how="left")

    # ---- validação contra o gabarito oficial ---------------------------------------
    r = r.merge(questoes[["id_prova", "Nquestao", "gabarito", "avaliavel", "prova"]],
                on=["id_prova", "Nquestao"], how="left", validate="many_to_one", indicator=True)
    sem_par = int((r["_merge"] != "both").sum())
    if sem_par:
        alertas.append(f"{sem_par} respostas sem questão correspondente foram descartadas.")
        r = r[r["_merge"] == "both"]
    r = r.drop(columns="_merge")
    div = int((r["gabarito_execucao"].astype(str).str.strip().str.upper() != r["gabarito"]).sum())
    if div:
        alertas.append(f"{div} respostas gravadas com gabarito diferente do oficial atual.")

    # ---- situação de cada resposta (regra original) ---------------------------------
    r["letra"] = r["letra"].where(r["letra"].isin(LETRAS))
    r["processada"] = _bool(r["processada"]).fillna(False).astype(bool)
    falha = r["erro"].notna()
    r["situacao"] = ERRO
    r.loc[r["letra"].isna() & ~falha, "situacao"] = SEM_LETRA
    r.loc[falha, "situacao"] = FALHA
    r.loc[(r["letra"] == r["gabarito"]) & ~falha, "situacao"] = ACERTO
    r.loc[~r["avaliavel"], "situacao"] = ANULADA
    r["acertou"] = (r["situacao"] == ACERTO).astype(int)

    aval = r["avaliavel"] & r["processada"]
    inconsist = int((_bool(r["acertou_gravado"])[aval].astype(int) != r.loc[aval, "acertou"]).sum())
    if inconsist:
        alertas.append(f"{inconsist} respostas com `acertou` gravado diferente da regra original.")
    if (~r["processada"]).any():
        alertas.append(f"{int((~r['processada']).sum())} questões não processadas (execução parcial).")

    for c in ["tempo_s", "tokens_prompt", "tokens_saida"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")

    cols = ["nome", "execucao", "raciocinio", "grupo", "modelo", "id_prova", "prova", "Nquestao", "gabarito",
            "avaliavel", "processada", "letra", "situacao", "acertou", "resposta_bruta", "erro", "tempo_s",
            "tokens_prompt", "tokens_saida"]
    return Benchmark(questoes=questoes, respostas=r[cols].reset_index(drop=True), execucoes=ex,
                     familia=familia, alertas=alertas)


def notas_qualidade(b: Benchmark) -> list[str]:
    """Inconsistências dos dados — documentadas, não corrigidas. Frases curtas."""
    notas = list(b.alertas)
    q, r, ex = b.questoes, b.respostas, b.execucoes
    for _, row in q[q["alternativas_ausentes"] > 0].iterrows():
        falt = ", ".join(l for l in LETRAS if pd.isna(row[l]))
        notas.append(f"Prova {row['prova']}, Q{row['Nquestao']}: alternativa {falt} ausente no dataset.")
    for _, row in r[r["situacao"] == FALHA].iterrows():
        notas.append(f"{row['nome']}: falha de inferência em {row['prova']} Q{row['Nquestao']}.")
    if ex["entrada_sha256"].nunique() > 1:
        ref = ex["entrada_sha256"].mode().iat[0]
        outras = ex.loc[ex["entrada_sha256"] != ref, "nome"].tolist()
        notas.append("Hash da base de entrada diferente das demais (enunciados e gabaritos gravados são "
                     f"iguais aos oficiais, salvo quebras de linha): {', '.join(outras)}.")
    return notas
