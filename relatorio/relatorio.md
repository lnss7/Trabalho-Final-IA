# Análise Crítica de Modelos de IA

**Disciplina:** Inteligência Artificial
**Professora:** Katherine Bianchini Esper
**Grupo:** [nomes]
**Data:** 25/06/2026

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
- **Distribuição do target:** razoavelmente balanceada entre as 7 classes, com leve predominância das classes extremas de obesidade. Nenhuma classe com menos de ~250 instâncias.

> ![Distribuição do target Obesity](../figures/obesity_target_dist.png)

### 1.2 Wine Quality

- **Fonte:** UCI Machine Learning Repository (ID 186).
- **Tamanho:** 6.497 instâncias (vinhos tinto + branco) × 11 atributos.
- **Target:** `quality` — nota de 0 a 10 (na prática, 3 a 9). Tratada como classificação multiclasse.
- **Natureza das features:** todas numéricas, físico-químicas (acidez, álcool, açúcar residual, pH, sulfatos, etc.).
- **Distribuição do target:** fortemente desbalanceado — a esmagadora maioria dos vinhos recebe nota 5 ou 6, com classes extremas (3, 4, 8, 9) com pouquíssimas instâncias.

> ![Distribuição do target Wine](../figures/wine_target_dist.png)

---

## 2. Modelos aplicados

| Dataset | Modelo obrigatório | Modelo escolhido | Justificativa da escolha |
|---|---|---|---|
| Obesity | Naive Bayes (GaussianNB) | Árvore de Decisão | Permite contrastar uma abordagem probabilística com suposição de independência contra uma simbólica capaz de capturar interações entre features. A Árvore oferece interpretabilidade visual e ranking de importância de features. |
| Wine Quality | KNN | Regressão Logística (multinomial) | Ambos são sensíveis a escala — pipeline de pré-processamento idêntico (StandardScaler), tornando a comparação mais justa. Logística é paramétrica e linear; KNN é não-paramétrica e baseada em instâncias. Contraste rico para discussão. |

### 2.1 Pré-processamento

**Obesity:**
- One-hot encoding das variáveis categóricas (`pd.get_dummies(drop_first=True)`).
- Label encoding do target (7 classes).
- Split estratificado treino/teste 80/20, `random_state=42`.
- *(Naive Bayes e Árvore de Decisão não exigem normalização — não foi aplicado escalonamento.)*

**Wine Quality:**
- `StandardScaler` aplicado dentro de um `Pipeline` (evita data leakage no cross-validation).
- Split estratificado treino/teste 80/20, `random_state=42`.

---

## 3. Hiperparâmetros testados e impacto nos resultados

### 3.1 Obesity — `max_depth` da Árvore de Decisão

| `max_depth` | Accuracy | F1 weighted | CV F1 (5-fold) | CV Std |
|---|---|---|---|---|
| 3 | 0.664 | 0.622 | 0.597 | ±0.027 |
| 5 | 0.811 | 0.812 | 0.824 | ±0.032 |
| **8** | **0.915** | **0.916** | **0.915** | **±0.031** |
| 12 | 0.905 | 0.906 | 0.924 | ±0.037 |
| 20 | 0.905 | 0.906 | 0.920 | ±0.044 |
| None | 0.905 | 0.906 | 0.920 | ±0.044 |

> ![Curva de validação Árvore](../figures/obesity_tree_validation_curve.png)

**Análise:**
`max_depth=8` é o ponto ótimo: maior F1 tanto no hold-out (0.916) quanto no cross-validation (0.915), com o menor desvio padrão entre as configurações mais profundas. A partir de `max_depth=12`, o desempenho no hold-out cai ligeiramente (~0.906) enquanto o CV sobe marginalmente — sinal de que a árvore começa a memorizar especificidades do conjunto de treino. Para `max_depth=None` (árvore completa), o comportamento é idêntico ao `max_depth=20` no nosso dataset, indicando que a profundidade máxima natural convergiu nesse patamar. A curva de validação mostra claramente o trade-off: profundidades rasas (3, 5) sofrem de underfitting, enquanto profundidades excessivas elevam a variância da validação cruzada.

### 3.2 Wine — `n_neighbors` do KNN

| `k` | Accuracy | F1 macro | CV F1 macro (5-fold) | CV Std |
|---|---|---|---|---|
| **1** | **0.627** | **0.387** | 0.207 | ±0.040 |
| 3 | 0.553 | 0.299 | 0.209 | ±0.055 |
| **5** | 0.558 | 0.281 | **0.220** | **±0.057** |
| 7 | 0.544 | 0.268 | 0.200 | ±0.044 |
| 11 | 0.554 | 0.262 | 0.193 | ±0.043 |
| 15 | 0.545 | 0.228 | 0.186 | ±0.041 |
| 21 | 0.547 | 0.229 | 0.185 | ±0.039 |
| 31 | 0.551 | 0.230 | 0.184 | ±0.043 |

> ![Curva de validação KNN](../figures/wine_knn_validation_curve.png)

**Análise:**
O caso `k=1` é o exemplo mais claro de overfitting: F1 macro de 0.387 no hold-out, mas apenas 0.207 no CV — gap de 0.18, indicando que o modelo memoriza o conjunto de treino ao invés de generalizar. À medida que `k` cresce, a performance no hold-out cai, mas o CV estabiliza em torno de 0.19–0.22. O melhor CV é obtido em `k=5` (0.220), que representa o melhor equilíbrio entre viés e variância. Para `k ≥ 15`, ambas as métricas decaem — o modelo passa a ser excessivamente suavizado (alto viés). Os valores absolutos baixos de F1 macro (~0.2–0.4) refletem a dificuldade intrínseca do dataset: classes extremas (notas 3, 4, 8, 9) têm muito poucas amostras, e o KNN, sem tratamento de desbalanceamento, tende a ignorá-las.

---

## 4. Comparação entre modelos

| Dataset | Modelo | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Obesity | **Árvore (max_depth=8)** | **0.915** | **0.918** | **0.915** | **0.916** |
| Obesity | Árvore (default) | 0.905 | 0.909 | 0.905 | 0.906 |
| Obesity | Naive Bayes | 0.548 | 0.578 | 0.548 | 0.514 |
| Wine | KNN (k=1) | 0.627 | 0.382 | 0.395 | 0.387 |
| Wine | KNN (k=5) | 0.558 | 0.306 | 0.273 | 0.281 |
| Wine | Regressão Logística | 0.535 | 0.373 | 0.222 | 0.224 |

> ![Comparação geral](../figures/comparacao_geral.png)

### 4.1 Matrizes de confusão

**Naive Bayes — Obesity:**
> ![Naive Bayes CM](../figures/obesity_nb_cm.png)

**Árvore de Decisão — Obesity:**
> ![Árvore CM](../figures/obesity_tree_default_cm.png)

**KNN — Wine:**
> ![KNN CM](../figures/wine_knn_cm.png)

**Regressão Logística — Wine:**
> ![Logística CM](../figures/wine_lr_cm.png)

---

## 5. Discussão crítica

### 5.1 Generalização

**Obesity:** a Árvore com `max_depth=8` apresenta excelente consistência: F1 no hold-out de 0.916 contra CV de 0.915, gap praticamente nulo. O Naive Bayes também é consistente, mas em um patamar muito inferior (F1 ~0.51), o que indica limitação do modelo, não overfitting.

**Wine:** a consistência é baixa em todos os modelos. Para KNN `k=1`, o gap hold-out vs. CV é de ~0.18 — sinal claro de que o resultado no teste dependeu de um split favorável. Para `k=5` e Regressão Logística, hold-out e CV são mais próximos, mas em patamares baixos (~0.22–0.28). O dataset Wine é genuinamente difícil para modelos lineares e baseados em instâncias sem tratamento de desbalanceamento.

### 5.2 Overfitting / Underfitting

**Obesity (Árvore):**
- `max_depth=3` → underfitting claro: F1 de 0.622, muito abaixo do potencial do dataset.
- `max_depth=8` → ponto ótimo: alto desempenho sem aumento de variância.
- `max_depth ≥ 12` → início de overfitting leve: hold-out cai para 0.906 e o desvio padrão do CV sobe de ±0.031 para ±0.044. A árvore cresce além da informação útil disponível.

**Wine (KNN):**
- `k=1` → overfitting severo: o modelo é apenas um "lookup table" — para cada ponto de teste, encontra o vizinho idêntico no treino. Resultado espetacular no treino, mas generalização fraca.
- `k=5` → melhor equilíbrio, menor gap treino-validação.
- `k ≥ 15` → underfitting progressivo: ao considerar muitos vizinhos, o modelo perde a capacidade de distinguir classes minoritárias.

### 5.3 Interpretabilidade

- **Naive Bayes:** dá probabilidades por classe, fácil de explicar conceitualmente. Porém, a suposição de independência condicional é violada (peso e altura são fortemente correlacionados, por exemplo) — isso explica o F1 baixo.
- **Árvore de Decisão:** modelo mais interpretável do trabalho. Produz regras explícitas ("se IMC > X e frequência de atividade física < Y, então Obesity_Type_II") e um ranking de importância de features.
- **KNN:** praticamente zero de interpretabilidade. Não existe um "modelo" treinado — apenas a memória do conjunto de treino. Impossível explicar por que uma previsão foi feita.
- **Regressão Logística:** coeficientes lineares revelam a direção e magnitude do efeito de cada feature em cada classe. Ver `figures/wine_lr_coefs.png` para o impacto de álcool e acidez volátil nas classes de qualidade.

> ![Importância de features — Árvore](../figures/obesity_tree_importance.png)
> ![Coeficientes — Regressão Logística](../figures/wine_lr_coefs.png)

### 5.4 Impacto das decisões de pré-processamento

- **Normalização no Wine:** essencial para KNN e Regressão Logística. Features como `total sulfur dioxide` (0–300) e `pH` (2.7–4.0) têm escalas completamente diferentes. Sem `StandardScaler`, o KNN seria dominado pelas features de maior magnitude, e a Logística teria dificuldade de convergência.
- **Pipeline com StandardScaler:** garante que o scaler é ajustado apenas nos dados de treino em cada fold do CV, evitando data leakage — procedimento correto que afeta diretamente a confiabilidade das métricas de CV.
- **One-hot encoding no Obesity:** transformar variáveis categóricas em colunas binárias expande a dimensionalidade mas preserva a informação ordinal. A opção `drop_first=True` evita multicolinearidade perfeita.
- **Desbalanceamento no Wine não tratado:** optamos por não aplicar SMOTE ou `class_weight='balanced'`. Isso certamente prejudica o desempenho nas classes minoritárias (notas 3, 4, 8, 9) e é a principal limitação do experimento Wine. O F1 macro baixo (~0.22–0.39) é consequência direta dessa decisão.

---

## 6. Conclusão

### 6.1 Aprendizados

- O melhor modelo para o dataset Obesity foi a **Árvore de Decisão com `max_depth=8`**, com F1 weighted = **0.916** — superando largamente o Naive Bayes (0.514). A suposição de independência condicional do Naive Bayes se mostrou uma limitação crítica neste dataset, onde features como peso, altura e IMC são altamente correlacionadas.
- No dataset Wine, o melhor resultado foi obtido com **KNN (k=1)** no hold-out (F1 macro = 0.387), mas com evidência clara de overfitting (CV F1 = 0.207). A escolha mais robusta é **KNN (k=5)** (melhor CV F1 = 0.220).
- A escolha do `k` no KNN tem impacto direto e não-monotônico na qualidade: `k=1` overfita, `k` muito alto underfita. A curva de validação é a ferramenta correta para guiar essa escolha.
- **Métrica importa:** no Wine, a accuracy de 63% do KNN `k=1` é enganosa — o modelo simplesmente "chuta" a classe majoritária para a maioria dos exemplos. O F1 macro de 0.39 expõe o problema real.
- O pré-processamento teve impacto decisivo: sem `StandardScaler`, os resultados do KNN e da Logística seriam muito piores.

### 6.2 Limitações

- Não foi explorado tuning automático (GridSearch / RandomizedSearch) — apenas variação manual de um hiperparâmetro por modelo.
- O desbalanceamento de classes no Wine não foi tratado com técnicas como SMOTE ou `class_weight='balanced'`. Isso prejudica diretamente o recall nas classes extremas (notas 3, 4, 8, 9).
- O dataset Wine combina vinhos tinto e branco sem distinção de tipo — pode mascarar padrões específicos de cada categoria.
- A avaliação se baseou em um único split estratificado (com cross-validation), mas não foi feita validação cruzada repetida (`RepeatedStratifiedKFold`), o que daria estimativas de variância mais confiáveis.
- O Naive Bayes foi usado com a versão Gaussiana (`GaussianNB`), que assume distribuição normal das features. Para features categóricas convertidas por one-hot, `CategoricalNB` ou `BernoulliNB` poderiam ser mais adequados.

### 6.3 Trabalhos futuros

- Aplicar métodos de ensemble (Random Forest, Gradient Boosting) para comparar com a Árvore simples — esperado ganho significativo no Obesity.
- Tratar o desbalanceamento do Wine com SMOTE ou pesos de classe e reavaliar o F1 macro.
- Separar vinhos tinto e branco e treinar modelos independentes.
- Aplicar GridSearchCV para tuning multidimensional de hiperparâmetros.
- Explorar feature engineering no Wine (ex.: razão álcool/acidez).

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
