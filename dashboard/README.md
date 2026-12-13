# Dashboard — Benchmark de LLMs nas provas do TJDFT

Dashboard em Streamlit com os resultados de `resultados/`. Ele só lê os arquivos; não altera nenhum.

## Rodar no computador

Execute na raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r dashboard\requirements.txt
streamlit run dashboard\app.py
```

Testes: `python -m unittest discover -s dashboard/tests`

## Seções

| Seção | O que mostra |
|---|---|
| Indicadores | Melhor modelo, acurácia média, questões avaliadas, provas e tempo mediano |
| 01 Ranking de acurácia | Acurácia geral com IC 95%, ao lado da comparação direta A × B (teste de McNemar) |
| 02 Desempenho por prova | Linhas com a acurácia em cada prova e tabela com a amplitude entre provas |
| 03 Ranking por prova | Corrida de barras (▶) com o ranking em cada prova |
| 04 Tamanho × acurácia | Acurácia de cada variante por tamanho (E2B → 31B), com a média de cada tamanho |
| 05 Variação entre execuções | Quantas respostas mudaram entre exec. 1 e exec. 2 da mesma configuração |
| 06 Tempo e eficiência | Tempo × acurácia e distribuição dos tempos |
| 07 Tabela de resultados | Visões agregada e por prova, com download em CSV |
| 08 Sobre os modelos selecionados | Descrição de cada tamanho e empresas com uso público documentado (`core/modelos_info.py`) |
| Metodologia | Seção recolhível com regras de cálculo e notas sobre os dados |

**Filtros:**
- **Raciocínio:** botões Sem / Com / Ambos; abre em "Sem".
- **Modelos e Provas:** listas de seleção no estilo do Power BI, com "Selecionar tudo".
- **Intervalo de questões:** fica em "Filtro avançado", recolhido por padrão, porque recortes pequenos deixam a acurácia instável.

Todas as seções usam o mesmo recorte.

## Regras

- Cada pasta em `resultados/` é uma execução; `resultados/invalidos/` é ignorada.
- **Raciocínio:** vem do campo `raciocinio` do `.progresso.json`. O valor `desligado` corresponde a "Sem".
- **exec. 1 / exec. 2:** a mesma configuração rodada duas vezes (pasta `_v2`).
- **Acurácia:** acertos ÷ questões válidas (gabarito A–E). As anuladas ficam fora. Respostas sem letra válida e falhas contam como erro, como no benchmark original.
- **Acurácia geral:** é a razão global sobre todas as questões do recorte, não a média das acurácias por prova.
- **Cores e traços:** a cor indica o tamanho do modelo (E2B, E4B, 12B, 26B, 31B). O traço e o marcador diferenciam as variantes dentro de cada tamanho.

## Limitações

- O repositório não tem datas de lançamento dos modelos, então a evolução é mostrada por edição da prova.
- Há só 3 provas (2014, 2015/1, 2015/2).
- Os tempos foram medidos em máquinas diferentes.
- Não há dados de custo nem classificação das questões por área do Direito.
