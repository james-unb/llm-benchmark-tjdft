"""Métricas. Funções puras sobre o recorte filtrado.

- Denominador = questões válidas (gabarito A–E) processadas; anuladas ficam fora.
- Sem letra válida e falha de inferência contam como não acerto (regra original),
  mas são contadas à parte.
- Acurácia agregada = acertos ÷ questões válidas (razão global), nunca média
  das acurácias por prova.
"""
from __future__ import annotations

import math

import pandas as pd

from .data import ANULADA, ERRO, FALHA, SEM_LETRA


def filtrar(respostas: pd.DataFrame, nomes: list[str], intervalos: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Recorte único da aplicação: execuções selecionadas × intervalo [ini, fim] de cada prova."""
    if not nomes or not intervalos:
        return respostas.iloc[0:0]
    por_prova = pd.Series(False, index=respostas.index)
    for id_prova, (ini, fim) in intervalos.items():
        por_prova |= (respostas["id_prova"] == id_prova) & respostas["Nquestao"].between(ini, fim)
    return respostas[respostas["nome"].isin(nomes) & por_prova]


def avaliaveis(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["avaliavel"] & df["processada"]]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC de Wilson para proporção binomial."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exato(b: int, c: int) -> float:
    """p-valor bilateral do teste exato de McNemar."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por execução, ordenada pela acurácia."""
    if df.empty:
        return pd.DataFrame()
    linhas = []
    for nome, g in df.groupby("nome"):
        ev = avaliaveis(g)
        n, k = len(ev), int(ev["acertou"].sum())
        lo, hi = wilson(k, n)
        linhas.append({
            "nome": nome, "raciocinio": g["raciocinio"].iat[0], "grupo": g["grupo"].iat[0],
            "avaliadas": n, "acertos": k, "acuracia": k / n if n else math.nan, "ic_inf": lo, "ic_sup": hi,
            "erros": int((ev["situacao"] == ERRO).sum()), "sem_letra": int((ev["situacao"] == SEM_LETRA).sum()),
            "falhas": int((ev["situacao"] == FALHA).sum()), "anuladas": int((g["situacao"] == ANULADA).sum()),
            "tempo_mediano": g["tempo_s"].median(), "tokens_saida_med": g["tokens_saida"].median(),
        })
    return (pd.DataFrame(linhas).sort_values(["acuracia", "nome"], ascending=[False, True], na_position="last")
            .reset_index(drop=True))


def por_prova(df: pd.DataFrame) -> pd.DataFrame:
    """Acurácia por execução × prova, cada prova com seu próprio denominador."""
    ev = avaliaveis(df)
    if ev.empty:
        return pd.DataFrame(columns=["nome", "grupo", "id_prova", "prova", "avaliadas", "acertos", "acuracia"])
    g = ev.groupby(["nome", "grupo", "id_prova", "prova"], as_index=False).agg(
        avaliadas=("acertou", "size"), acertos=("acertou", "sum"))
    g["acuracia"] = g["acertos"] / g["avaliadas"]
    return g


def comparacao_pareada(df: pd.DataFrame, a: str, b: str) -> dict:
    """A × B nas mesmas questões válidas; McNemar exato nos pares discordantes."""
    ev = avaliaveis(df)
    w = ev[ev["nome"].isin([a, b])].pivot_table(index=["id_prova", "Nquestao"], columns="nome",
                                                 values="acertou", aggfunc="first")
    if a not in w or b not in w:
        return {}
    w = w.dropna()
    if w.empty:
        return {}
    so_a = int(((w[a] == 1) & (w[b] == 0)).sum())
    so_b = int(((w[a] == 0) & (w[b] == 1)).sum())
    return {"n": len(w), "acc_a": w[a].mean(), "acc_b": w[b].mean(), "diferenca": w[a].mean() - w[b].mean(),
            "so_a": so_a, "so_b": so_b, "p_valor": mcnemar_exato(so_a, so_b)}


def consistencia(pp: pd.DataFrame) -> pd.DataFrame:
    """Amplitude (máx − mín) das acurácias por prova de cada execução."""
    if pp.empty:
        return pd.DataFrame(columns=["nome", "amplitude"])
    g = pp.groupby("nome")["acuracia"].agg(maximo="max", minimo="min")
    g["amplitude"] = g["maximo"] - g["minimo"]
    return g.reset_index()


def variacao_execucoes(df: pd.DataFrame, execucoes: pd.DataFrame) -> pd.DataFrame:
    """Compara execuções repetidas da mesma configuração (exec. 1 × exec. 2) nas mesmas questões válidas."""
    ev = avaliaveis(df)
    ex = execucoes[execucoes["nome"].isin(ev["nome"].unique())]
    linhas = []
    for (base, rac), g in ex.groupby(["base", "raciocinio"]):
        if len(g) < 2:
            continue
        g = g.sort_values("n_exec")
        a, b = g["nome"].iat[0], g["nome"].iat[1]
        w = ev[ev["nome"].isin([a, b])]
        letra = w.pivot_table(index=["id_prova", "Nquestao"], columns="nome", values="letra", aggfunc="first",
                              dropna=False)
        ac = w.pivot_table(index=["id_prova", "Nquestao"], columns="nome", values="acertou", aggfunc="first")
        ac = ac.dropna()
        if ac.empty:
            continue
        letra = letra.reindex(ac.index).fillna("—")
        linhas.append({
            "Modelo": base + (" (com raciocínio)" if rac == "Com" else ""), "exec1": a, "exec2": b,
            "Questões": len(ac), "Acurácia exec. 1": ac[a].mean(), "Acurácia exec. 2": ac[b].mean(),
            "Respostas diferentes": int((letra[a] != letra[b]).sum()),
            "Só exec. 1 acertou": int(((ac[a] == 1) & (ac[b] == 0)).sum()),
            "Só exec. 2 acertou": int(((ac[a] == 0) & (ac[b] == 1)).sum()),
        })
    return pd.DataFrame(linhas)
