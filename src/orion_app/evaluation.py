"""Métricas de detecção (classe positiva = ataque), importância e agrupamento."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.pipeline import Pipeline

from orion_app.training import predict

#: Nomes das métricas exibidas em cartões, na ordem de exibição. AUC-PR e
#: AUC-ROC também são calculadas, mas aparecem só na legenda das curvas.
METRIC_LABELS: dict[str, str] = {
    "precision": "Precisão",
    "recall": "Recall",
    "f1": "F1",
    "fpr": "FPR",
    "mcc": "MCC",
    "recall_unseen": "Não visto",
}


@dataclass(frozen=True)
class Evaluation:
    """Avaliação de um modelo num limiar.

    Attributes
    ----------
    threshold : float
        Limiar usado (``score > limiar`` = ataque).
    y_pred : numpy.ndarray
        Decisão binária no teste.
    metrics : dict
        Precisão, recall, F1, FPR, MCC, AUC-PR, AUC-ROC e, com um ataque não
        visto, ``recall_unseen``.
    confusion : numpy.ndarray
        Matriz 2 × 2 de contagens ``[[TN, FP], [FN, TP]]``.
    detection : pandas.DataFrame
        Taxa de detecção por classe do rótulo multiclasse.
    """

    threshold: float
    y_pred: np.ndarray
    metrics: dict[str, float]
    confusion: np.ndarray
    detection: pd.DataFrame


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriz de confusão binária ``[[TN, FP], [FN, TP]]``."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def row_percentages(confusion: np.ndarray) -> np.ndarray:
    """Percentual por linha da matriz de confusão (cada linha soma 100)."""
    totals = confusion.sum(axis=1, keepdims=True)
    return np.divide(100.0 * confusion, totals, out=np.zeros(confusion.shape), where=totals > 0)


def mcc(confusion: np.ndarray) -> float:
    """Coeficiente de correlação de Matthews a partir de ``[[TN, FP], [FN, TP]]``.

    Vai de -1 a 1 (0 = acaso). Vale 0 quando uma linha ou coluna da matriz é
    vazia, a mesma convenção do ``sklearn.metrics.matthews_corrcoef``. As
    contagens viram ``float`` para o produto do denominador não estourar.
    """
    (tn, fp), (fn, tp) = np.asarray(confusion, dtype=float)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den else 0.0


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Precisão, recall, F1, FPR, MCC, AUC-PR e AUC-ROC (classe positiva = ataque).

    Parameters
    ----------
    y_true, y_pred : numpy.ndarray
        Rótulo binário real e previsto.
    scores : numpy.ndarray
        Scores contínuos (P(ataque) ou score de anomalia), para as áreas sob
        as curvas, que não dependem do limiar.

    Returns
    -------
    dict of str to float
        ``fpr = FP / (FP + TN)``. A AUC-PR é a *average precision*. As duas
        áreas valem NaN se o teste não tiver as duas classes.
    """
    confusion = confusion_counts(y_true, y_pred)
    (tn, fp), (fn, tp) = confusion
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    has_both = len(np.unique(y_true)) == 2
    nan = float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "fpr": _ratio(fp, fp + tn),
        "mcc": mcc(confusion),
        "auc_pr": float(average_precision_score(y_true, scores)) if has_both else nan,
        "auc_roc": float(roc_auc_score(y_true, scores)) if has_both else nan,
    }


def recall_on(strata: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> float:
    """Fração dos fluxos de ``labels`` marcada como ataque (recall só nessas classes).

    Parameters
    ----------
    strata : numpy.ndarray
        Rótulo multiclasse de cada fluxo do teste.
    y_pred : numpy.ndarray
        Decisão binária (1 = ataque).
    labels : sequence of str
        Classes consideradas (ex.: DoS SYN e DDoS SYN).

    Returns
    -------
    float
        Recall nessas classes; NaN se nenhuma estiver presente.
    """
    mask = np.isin(strata, list(labels))
    return float(y_pred[mask].mean()) if mask.any() else float("nan")


def detection_by_class(
    strata: np.ndarray,
    y_pred: np.ndarray,
    order: Sequence[str] | None = None,
    highlight: Sequence[str] = (),
) -> pd.DataFrame:
    """Fluxos marcados como ataque em cada classe do teste (contagem e %).

    No benigno, esse percentual é a FPR; nos ataques, é o recall da classe.
    É a matriz de confusão por classe: real = classe, previsto = benigno ou
    ataque (``Fluxos no teste`` − ``Marcados como ataque`` e
    ``Marcados como ataque``).

    Parameters
    ----------
    strata : numpy.ndarray
        Rótulo multiclasse de cada fluxo do teste.
    y_pred : numpy.ndarray
        Decisão binária.
    order : sequence of str, optional
        Ordem das linhas (classes ausentes do teste são ignoradas).
    highlight : sequence of str
        Classes do ataque não visto (coluna ``Não visto``).
    """
    frame = pd.DataFrame({"Classe": strata, "pred": y_pred})
    table = frame.groupby("Classe", sort=True).agg(
        n=("pred", "size"), attacks=("pred", "sum"), rate=("pred", "mean")
    )
    if order is not None:
        table = table.reindex([c for c in order if c in table.index])
    return pd.DataFrame({
        "Classe": table.index.astype(str),
        "Fluxos no teste": table["n"].to_numpy(dtype=int),
        "Marcados como ataque": table["attacks"].to_numpy(dtype=int),
        "Marcados como ataque (%)": 100.0 * table["rate"].to_numpy(dtype=float),
        "Não visto": table.index.isin(list(highlight)),
    })


def evaluate(
    scores: np.ndarray,
    y_true: np.ndarray,
    strata: np.ndarray,
    threshold: float,
    order: Sequence[str] | None = None,
    unseen_labels: Sequence[str] = (),
) -> Evaluation:
    """Avalia scores guardados num limiar (não retreina nada).

    Parameters
    ----------
    scores : numpy.ndarray
        Scores do teste.
    y_true : numpy.ndarray
        Rótulo binário do teste.
    strata : numpy.ndarray
        Rótulo multiclasse do teste.
    threshold : float
        ``score > limiar`` = ataque.
    order : sequence of str, optional
        Ordem das classes na tabela de detecção.
    unseen_labels : sequence of str
        Classes do ataque não visto; se houver, entra ``recall_unseen``.
    """
    y_pred = predict(scores, threshold)
    metrics = binary_metrics(y_true, y_pred, scores)
    if unseen_labels:
        metrics["recall_unseen"] = recall_on(strata, y_pred, unseen_labels)
    return Evaluation(
        threshold=float(threshold),
        y_pred=y_pred,
        metrics=metrics,
        confusion=confusion_counts(y_true, y_pred),
        detection=detection_by_class(strata, y_pred, order, unseen_labels),
    )


def pr_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Curva precisão × recall: devolve ``(precision, recall)``."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return precision, recall


def roc_points(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Curva ROC: devolve ``(fpr, tpr)``, com os pontos colineares removidos."""
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=True)
    return fpr, tpr


# --------------------------------------------------------------------------
# Importância das features
# --------------------------------------------------------------------------

def native_importance(pipeline: Pipeline, feature_names: Sequence[str]) -> pd.DataFrame:
    """Importância nativa (``feature_importances_``) de RF e XGBoost, em ordem decrescente."""
    values = pipeline.named_steps["model"].feature_importances_
    table = pd.DataFrame({"feature": list(feature_names), "importance": values})
    return table.sort_values("importance", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------
# Agrupamento
# --------------------------------------------------------------------------

def silhouette_curve(
    X: np.ndarray, k_values: Sequence[int], seed: int, n_init: int = 10, init: str = "k-means++"
) -> pd.DataFrame:
    """Silhouette média do K-means para cada k.

    Parameters
    ----------
    X : numpy.ndarray
        Dados já pré-processados (no app: 5 000 benignos do treino).
    k_values : sequence of int
        Valores de k a testar.
    seed : int
        Semente do K-means.
    n_init, init
        Repassados ao ``KMeans``.

    Returns
    -------
    pandas.DataFrame
        Colunas ``k`` e ``silhouette`` (maior é melhor; varia de -1 a 1).
    """
    rows = []
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=n_init, init=init, random_state=seed).fit_predict(X)
        score = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan
        rows.append({"k": int(k), "silhouette": float(score)})
    return pd.DataFrame(rows)


def best_k(curve: pd.DataFrame) -> int:
    """k de maior silhouette (o menor k em caso de empate)."""
    return int(curve.loc[curve["silhouette"].idxmax(), "k"])


# --------------------------------------------------------------------------
# PCA (visualização)
# --------------------------------------------------------------------------

def pca_variance(pipeline: Pipeline) -> pd.DataFrame:
    """Variância explicada por componente do passo ``pca`` (em %), com a acumulada."""
    ratio = 100.0 * pipeline.named_steps["pca"].explained_variance_ratio_
    return pd.DataFrame({
        "Componente": [f"PC{i + 1}" for i in range(ratio.size)],
        "Variância explicada (%)": ratio,
        "Acumulada (%)": np.cumsum(ratio),
    })
