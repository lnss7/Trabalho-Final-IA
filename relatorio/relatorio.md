# Análise Crítica de Modelos de IA

**Disciplina:** Inteligência Artificial
**Professora:** Katherine Bianchini Esper
**Grupo:** [nomes]
**Data:** [data de entrega]

---

## Sumário

1. [Descrição dos datasets](#1-descrição-dos-datasets)
2. [Modelos aplicados](#2-modelos-aplicados)
3. [Hiperparâmetros testados e impacto nos resultados](#3-hiperparâmetros-testados-e-impacto-nos-resultados)
4. [Comparação entre modelos](#4-comparação-entre-modelos)
5. [Discussão crítica](#5-discussão-crítica)
6. [Conclusão](#6-conclusão)

---

## 1. Descrição dos datasets

### 1.1 Estimation of Obesity Levels

- **Fonte:** UCI Machine Learning Repository (ID 544).
- **Tamanho:** 2.111 instâncias × 17 atributos.
- **Target:** `NObeyesdad` — variável categórica com 7 níveis de obesidade.
- **Natureza das features:** mistura de variáveis numéricas (idade, peso, altura, etc.) e categóricas (gênero, frequência de consumo de certos alimentos, meio de transporte, etc.).
- **Distribuição do target:** [completar com observação da EDA — balanceado ou não]

> [Adicionar gráfico da distribuição do target — `figures/obesity_target_dist.png`]

### 1.2 Wine Quality

- **Fonte:** UCI Machine Learning Repository (ID 186).
- **Tamanho:** 6.497 instâncias (vinhos tinto + branco) × 11 atributos.
- **Target:** `quality` — nota de 0 a 10 (na prática, 3 a 9). Tratada como classificação multiclasse.
- **Natureza das features:** todas numéricas, físico-químicas (acidez, álcool, açúcar residual, pH, sulfatos, etc.).
- **Distribuição do target:** fortemente desbalanceado — a maioria dos vinhos é nota 5 ou 6.

> [Adicionar gráfico — `figures/wine_target_dist.png`]

---

## 2. Modelos aplicados

| Dataset | Modelo obrigatório | Modelo escolhido | Justificativa da escolha |
|---|---|---|---|
| Obesity | Naive Bayes (GaussianNB) | Árvore de Decisão | Permite contrastar uma abordagem probabilística com suposição de independência contra uma simbólica capaz de capturar interações entre features. Árvore também oferece interpretabilidade visual e ranking de importância. |
| Wine Quality | KNN | Regressão Logística (multinomial) | Ambos são sensíveis a escala — pipeline de pré-processamento idêntico (StandardScaler), o que torna a comparação mais justa. Logística é paramétrica e linear; KNN é não-paramétrica e baseada em instâncias. Contraste rico para discussão. |

### 2.1 Pré-processamento

**Obesity:**
- One-hot encoding das variáveis categóricas (`pd.get_dummies(drop_first=True)`).
- Label encoding do target (7 classes).
- Split estratificado treino/teste 80/20.
- *(Naive Bayes não exige normalização; árvores também não. Não escalamos.)*

**Wine Quality:**
- `StandardScaler` aplicado dentro de um `Pipeline` (evita data leakage no cross-validation).
- Split estratificado treino/teste 80/20.

---

## 3. Hiperparâmetros testados e impacto nos resultados

### 3.1 Obesity — `max_depth` da Árvore de Decisão

| `max_depth` | Accuracy | F1 weighted | CV F1 (5-fold) |
|---|---|---|---|
| 3 | [...] | [...] | [...] |
| 5 | [...] | [...] | [...] |
| 8 | [...] | [...] | [...] |
| 12 | [...] | [...] | [...] |
| 20 | [...] | [...] | [...] |
| None | [...] | [...] | [...] |

> [Adicionar curva de validação — `figures/obesity_tree_validation_curve.png`]

**Análise:**
[Descrever o que se observa. Em que profundidade o gap treino/validação abre? Qual a profundidade ótima? Como ela se relaciona com o número de classes (7) e features?]

### 3.2 Wine — `n_neighbors` do KNN

| `k` | Accuracy | F1 macro | CV F1 macro (5-fold) |
|---|---|---|---|
| 1 | [...] | [...] | [...] |
| 3 | [...] | [...] | [...] |
| 5 | [...] | [...] | [...] |
| 7 | [...] | [...] | [...] |
| 11 | [...] | [...] | [...] |
| 15 | [...] | [...] | [...] |
| 21 | [...] | [...] | [...] |
| 31 | [...] | [...] | [...] |

> [Adicionar curva de validação — `figures/wine_knn_validation_curve.png`]

**Análise:**
[Trade-off viés-variância: k baixo → alta variância (memoriza ruído); k alto → alto viés (suaviza demais). Onde está o ponto ótimo? Como a degradação se compara com o que era esperado teoricamente?]

---

## 4. Comparação entre modelos

> [Tabela consolidada — gerar a partir de `figures/consolidado_geral.csv`]

| Dataset | Modelo | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Obesity | Naive Bayes | [...] | [...] | [...] | [...] |
| Obesity | Árvore (default) | [...] | [...] | [...] | [...] |
| Obesity | Árvore (otimizada) | [...] | [...] | [...] | [...] |
| Wine | KNN (k=5) | [...] | [...] | [...] | [...] |
| Wine | KNN (k otimizado) | [...] | [...] | [...] | [...] |
| Wine | Regressão Logística | [...] | [...] | [...] | [...] |

> [Gráfico comparativo — `figures/comparacao_geral.png`]

### 4.1 Matrizes de confusão

> [Inserir as 4-6 matrizes geradas em `figures/`]

---

## 5. Discussão crítica

### 5.1 Generalização

[Discutir CV vs hold-out. Os resultados em teste foram consistentes com o cross-validation? Há sinais de que algum modelo "teve sorte" com o split?]

### 5.2 Overfitting / Underfitting

**Obesity (Árvore):** [analisar a curva de validação — em qual `max_depth` o treino dispara para perto de 1.0 enquanto validação estagna ou cai?]

**Wine (KNN):** [analisar o caso k=1 vs k=31 — sinais clássicos dos dois extremos.]

### 5.3 Interpretabilidade

- **Naive Bayes:** dá probabilidades por classe, mas a suposição de independência condicional limita a explicação real.
- **Árvore de Decisão:** altamente interpretável — regras explícitas e importância de features (ver `figures/obesity_tree_importance.png`).
- **KNN:** baixíssima interpretabilidade — não há "modelo" treinado, apenas memória.
- **Regressão Logística:** coeficientes lineares dão direção e magnitude do efeito de cada feature (ver `figures/wine_lr_coefs.png`).

### 5.4 Impacto das decisões de pré-processamento

- A normalização foi **essencial** para o KNN (features com escalas muito diferentes — `total sulfur dioxide` vs `pH`).
- O encoding das categóricas no Obesity foi feito com one-hot drop-first; alternativas como ordinal encoding poderiam ter dado resultados diferentes.
- Não tratamos desbalanceamento de classes no Wine (poderia-se aplicar SMOTE ou class_weight); isso é uma limitação assumida.

---

## 6. Conclusão

### 6.1 Aprendizados

[Listar os principais takeaways:]
- O melhor modelo para [dataset X] foi [Y], com F1 = [...].
- A suposição de independência do Naive Bayes [se mostrou/não se mostrou] uma limitação importante neste dataset.
- A escolha do `k` no KNN tem impacto direto na qualidade — e a curva de validação é a ferramenta certa para essa escolha.
- Métrica importa: em datasets desbalanceados como o Wine, accuracy esconde problemas que F1 macro evidencia.

### 6.2 Limitações

- Não foi explorado tuning automático (GridSearch / RandomizedSearch) — apenas variação manual de um hiperparâmetro por modelo.
- Não foram tratadas técnicas de balanceamento de classes.
- O dataset Wine combina tinto e branco sem distinção — pode mascarar padrões específicos de cada tipo.
- A avaliação se baseou em um único split (com cross-validation), mas não foi feita validação cruzada repetida (`RepeatedStratifiedKFold`).

### 6.3 Trabalhos futuros

[Se quiser, mencionar: ensemble methods (Random Forest, Gradient Boosting), feature engineering, tratamento de desbalanceamento.]

---

## Anexos

### A. Reprodução

Ver `README.md` para instruções de setup. Notebooks devem ser executados na ordem:
1. `01_obesity_eda.ipynb`
2. `02_obesity_modelos.ipynb`
3. `03_wine_eda.ipynb`
4. `04_wine_modelos.ipynb`
5. `99_comparacao_final.ipynb`

### B. Referências dos datasets

- Palechor, F. M., & de la Hoz Manotas, A. (2019). *Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico*. UCI ML Repository.
- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems, 47(4), 547-553.
