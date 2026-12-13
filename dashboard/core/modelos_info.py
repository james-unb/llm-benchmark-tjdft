"""Informações públicas sobre a família Gemma 4, usadas no resumo do fim da página.

Conteúdo estático, pesquisado em dez/2026 em fontes oficiais (links abaixo).
Atualize este arquivo se surgirem novos modelos ou casos de uso.
"""

FAMILIA = {
    "Gemma 4": (
        "Família de modelos abertos (pesos disponíveis, licença Apache 2.0) do Google DeepMind, lançada em "
        "2 de abril de 2026 e construída com a mesma pesquisa do Gemini 3. Pode ser baixada no Hugging Face, "
        "Kaggle e Ollama, ou usada em nuvem (Google Cloud; OpenRouter, nas execuções deste benchmark)."
    ),
}

# Por tamanho: descrição curta e empresas com uso público documentado (None = nenhum caso encontrado).
TAMANHOS = {
    "E2B": {
        "descricao": "cerca de 2 bilhões de parâmetros efetivos; feito para celulares e dispositivos de borda.",
        "uso": "HubX: app BetterSpeak, tutor de inglês que funciona offline no celular.",
    },
    "E4B": {
        "descricao": "cerca de 4 bilhões de parâmetros efetivos; também voltado a dispositivos móveis.",
        "uso": None,
    },
    "12B": {
        "descricao": "tamanho intermediário, listado no model card oficial do Gemma 4.",
        "uso": None,
    },
    "26B": {
        "descricao": "Mixture of Experts: 26 bilhões de parâmetros no total, cerca de 4 bilhões ativos por "
                     "resposta, com foco em velocidade.",
        "uso": None,
    },
    "31B": {
        "descricao": "modelo denso de 31 bilhões de parâmetros, com foco em qualidade máxima.",
        "uso": "Noah Labs: sistema Sentinel, que moderniza código legado, rodando no Google Cloud.",
    },
}

FONTES = [
    ("Google — anúncio do Gemma 4", "https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/"),
    ("Google AI — model card do Gemma 4", "https://ai.google.dev/gemma/docs/core/model_card_4"),
    ("Google — projetos feitos com Gemma 4 (HubX)",
     "https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4-builders/"),
    ("Google Cloud — caso Noah Labs", "https://cloud.google.com/customers/noah-labs"),
]
