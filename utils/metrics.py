
"""
Funções utilitárias para avaliação e visualização de modelos.

Centraliza a lógica de métricas e gráficos para manter os notebooks limpos
e garantir consistência entre os experimentos.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import learning_curve, validation_curve


def avaliar_modelo(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nome_modelo: str = "modelo",
    media: str = "weighted",
) -> dict[str, Any]:
    """
    Calcula um conjunto padrão de métricas de classificação.

    Args:
        y_true: rótulos verdadeiros.
        y_pred: rótulos previstos.
        nome_modelo: identificador do modelo (vai no dict de saída).
        media: 'weighted' (default), 'macro' ou 'micro' para multiclasse.

    Returns:
        Dicionário com accuracy, precision, recall, f1 e nome do modelo.
    """
    return {
        "modelo": nome_modelo,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=media, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=media, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=media, zero_division=0),
    }


def relatorio_completo(y_true: np.ndarray, y_pred: np.ndarray, labels=None) -> str:
    """Wrapper do classification_report do sklearn (precision/recall/F1 por classe)."""
    return classification_report(y_true, y_pred, labels=labels, zero_division=0)


def plotar_matriz_confusao(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
    titulo: str = "Matriz de Confusão",
    normalizar: bool = False,
    salvar_em: str | None = None,
) -> None:
    """
    Plota matriz de confusão como heatmap.

    Args:
        y_true: rótulos verdadeiros.
        y_pred: rótulos previstos.
        labels: nomes das classes (opcional).
        titulo: título do gráfico.
        normalizar: se True, normaliza por linha (proporções).
        salvar_em: caminho para salvar a figura (opcional).
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalizar:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title(titulo)
    plt.ylabel("Verdadeiro")
    plt.xlabel("Previsto")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    if salvar_em:
        plt.savefig(salvar_em, dpi=150, bbox_inches="tight")
    plt.show()


def plotar_curva_validacao(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    param_nome: str,
    param_range: list,
    cv: int = 5,
    scoring: str = "f1_weighted",
    titulo: str | None = None,
    salvar_em: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Plota curva de validação para um hiperparâmetro — útil para discutir
    overfitting vs underfitting.

    Returns:
        Tupla (scores_treino, scores_validacao) — cada um shape (n_params, cv).
    """
    train_scores, val_scores = validation_curve(
        estimator, X, y,
        param_name=param_nome,
        param_range=param_range,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(9, 5))
    plt.plot(param_range, train_mean, "o-", label="Treino", color="#1f77b4")
    plt.fill_between(param_range, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color="#1f77b4")
    plt.plot(param_range, val_mean, "o-", label="Validação", color="#d62728")
    plt.fill_between(param_range, val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color="#d62728")
    plt.xlabel(param_nome)
    plt.ylabel(scoring)
    plt.title(titulo or f"Curva de validação ({param_nome})")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if salvar_em:
        plt.savefig(salvar_em, dpi=150, bbox_inches="tight")
    plt.show()

    return train_scores, val_scores


def plotar_curva_aprendizado(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = "f1_weighted",
    train_sizes: np.ndarray | None = None,
    titulo: str = "Curva de aprendizado",
    salvar_em: str | None = None,
) -> None:
    """
    Plota curva de aprendizado — útil para discutir se o modelo se beneficiaria
    de mais dados (gap entre treino e validação).
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 8)

    sizes, train_scores, val_scores = learning_curve(
        estimator, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    plt.figure(figsize=(9, 5))
    plt.plot(sizes, train_mean, "o-", label="Treino", color="#1f77b4")
    plt.plot(sizes, val_mean, "o-", label="Validação", color="#d62728")
    plt.xlabel("Tamanho do treino")
    plt.ylabel(scoring)
    plt.title(titulo)
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if salvar_em:
        plt.savefig(salvar_em, dpi=150, bbox_inches="tight")
    plt.show()


def comparar_modelos(resultados: list[dict]) -> pd.DataFrame:
    """
    Recebe uma lista de dicts (saídas de `avaliar_modelo`) e devolve um
    DataFrame ordenado por F1.
    """
    df = pd.DataFrame(resultados)
    return df.sort_values("f1", ascending=False).reset_index(drop=True)
