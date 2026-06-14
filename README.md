# Trabalho Final — Inteligência Artificial (PUCRS)

**Análise Crítica de Modelos de IA aplicados em datasets supervisionados.**

Disciplina: Inteligência Artificial
Profª: Katherine Bianchini Esper
Entrega: 25/06/2026

---

## Escopo

Aplicação e análise comparativa de modelos supervisionados em 2 datasets:

| Dataset | Modelo obrigatório | Modelo escolhido |
|---|---|---|
| **Estimation of Obesity Levels** | Naive Bayes | Árvore de Decisão |
| **Wine Quality** | KNN | Regressão Logística |

Os 4 modelos são todos diferentes (atende a exigência adicional da turma). As variações de hiperparâmetros (item 4 do enunciado) são feitas em:

- **Obesity** → Árvore de Decisão (`max_depth` em múltiplos valores).
- **Wine** → KNN (`n_neighbors` em múltiplos valores).

---

## Estrutura

```
trabalho-ia/
├── data/                       # Datasets brutos (não versionar)
│   ├── obesity/
│   └── wine/
├── notebooks/                  # Notebooks de exploração e modelagem
│   ├── 01_obesity_eda.ipynb
│   ├── 02_obesity_modelos.ipynb
│   ├── 03_wine_eda.ipynb
│   ├── 04_wine_modelos.ipynb
│   └── 99_comparacao_final.ipynb
├── utils/                      # Funções reutilizáveis
│   └── metrics.py
├── figures/                    # Gráficos exportados pro relatório
├── relatorio/                  # Relatório em markdown
│   └── relatorio.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

Requer Python 3.10+.

```bash
# 1. Clonar o repo
git clone <url-do-repo>
cd trabalho-ia

# 2. Criar ambiente virtual
python -m venv .venv
source .venv/bin/activate     # macOS / Linux
# .venv\Scripts\activate      # Windows

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Abrir notebooks
jupyter lab
```

---

## Ordem de execução sugerida

1. `01_obesity_eda.ipynb` — exploração e pré-processamento do Obesity.
2. `02_obesity_modelos.ipynb` — Naive Bayes + Árvore de Decisão + variações.
3. `03_wine_eda.ipynb` — exploração e pré-processamento do Wine Quality.
4. `04_wine_modelos.ipynb` — KNN + Regressão Logística + variações.
5. `99_comparacao_final.ipynb` — consolidação de métricas e gráficos pro relatório.

---

## Datasets

Ambos vêm do UCI Machine Learning Repository e são baixados via `ucimlrepo`:

- **Obesity Levels** — ID `544`. ~2.111 instâncias, 17 atributos, 7 classes.
- **Wine Quality** — ID `186`. ~6.497 instâncias (vinho tinto + branco), 11 features numéricas, qualidade de 0 a 10.

---

## Critérios de avaliação (do enunciado)

| Critério | Peso |
|---|---|
| Clareza e organização do relatório | 25% |
| Seguimento das especificações | 15% |
| **Discussão crítica e análise comparativa** | **35%** |
| Apresentação oral | 25% |
