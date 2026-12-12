"""Treino dos modelos, scores do teste e limiar por percentil.

* Supervisionado: ajusta com benignos e ataques do Dia 3; limiar fixo de
  0,5 sobre P(ataque).
* Não supervisionado: ajusta com a parte de treino do Dia 2, só benigno e
  sem rótulos (detecção de novidade); limiar = percentil p dos scores da
  parte de calibração do Dia 2, que o modelo não viu no ajuste.

Depois do treino, os scores ficam guardados: mudar o percentil do limiar só
recalcula as previsões, sem retreinar.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from orion_app.data import stratified_positions
from orion_app.models import BuildContext, ModelSpec
from orion_app.preprocessing import build_pipeline
from orion_app.splits import SplitData

#: Limiar fixo do supervisionado sobre P(ataque).
SUPERVISED_THRESHOLD = 0.5


@dataclass(frozen=True)
class ModelRun:
    """Resultado do treino de um modelo numa divisão.

    Attributes
    ----------
    key, label, family : str
        Identificação do modelo (de :class:`~orion_app.models.ModelSpec`).
    params : dict
        Hiperparâmetros usados.
    summary : str
        Resumo legível dos hiperparâmetros.
    pipeline : sklearn.pipeline.Pipeline
        Pipeline ajustado (``log1p`` → ``StandardScaler`` → modelo).
    fit_seconds : float
        Tempo de ajuste.
    n_fit : int
        Fluxos usados no ajuste.
    test_scores : numpy.ndarray
        P(ataque) ou score de anomalia de cada fluxo do teste.
    calibration_scores : numpy.ndarray or None
        Scores dos fluxos de calibração (base do limiar por percentil); só
        no não supervisionado.
    """

    key: str
    label: str
    family: str
    params: dict[str, Any]
    summary: str
    pipeline: Pipeline
    fit_seconds: float
    n_fit: int
    test_scores: np.ndarray
    calibration_scores: np.ndarray | None

    def threshold(self, percentile: float | None = None) -> float:
        """Limiar de decisão: 0,5 no supervisionado; percentil no não supervisionado."""
        if self.family == "supervised":
            return SUPERVISED_THRESHOLD
        if percentile is None:
            raise ValueError("O não supervisionado precisa do percentil do limiar.")
        return percentile_threshold(self.calibration_scores, percentile)


def fit_rows(spec: ModelSpec, data: SplitData, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Linhas de ajuste de um modelo.

    No não supervisionado, a parte de treino do Dia 2 (sem rótulo). No
    supervisionado, o Dia 3, limitado a ``spec.max_train_rows`` por uma
    subamostra estratificada pelo rótulo multiclasse (caso do KNN).

    Parameters
    ----------
    spec : ModelSpec
        Modelo a treinar (família e limite de linhas).
    data : SplitData
        Matrizes da divisão.
    seed : int
        Semente da subamostra do KNN.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray or None)
        Matriz de ajuste e rótulo binário (``None`` no não supervisionado).
    """
    if spec.family == "unsupervised":
        return data.X_unsup, None
    X, y = data.X_sup, data.y_sup
    if spec.max_train_rows is not None and len(X) > spec.max_train_rows:
        pos = stratified_positions(data.strata_sup, spec.max_train_rows, seed=seed)
        X, y = X[pos], y[pos]
    return X, y


def train_model(
    spec: ModelSpec,
    params: dict[str, Any],
    use_log1p: bool,
    data: SplitData,
    heavy_tail_mask: Sequence[bool],
    seed: int,
) -> ModelRun:
    """Ajusta o pipeline de um modelo e calcula os scores do teste.

    Parameters
    ----------
    spec : ModelSpec
        Modelo do registro.
    params : dict
        Hiperparâmetros (os que faltarem usam o padrão).
    use_log1p : bool
        Aplica ``log1p`` nas features de cauda longa antes do
        ``StandardScaler``; os dois são ajustados só nas linhas de ajuste.
    data : SplitData
        Matrizes da divisão.
    heavy_tail_mask : sequence of bool
        Features que recebem ``log1p``.
    seed : int
        Semente dos modelos e das subamostras.

    Returns
    -------
    ModelRun
        Pipeline ajustado, tempos e scores.
    """
    params = spec.defaults() | dict(params)
    X_fit, y_fit = fit_rows(spec, data, seed)
    n_pos = int(y_fit.sum()) if y_fit is not None else 0
    context = BuildContext(seed=seed, n_neg=len(X_fit) - n_pos, n_pos=n_pos)
    pipeline = build_pipeline(spec.build(params, context), heavy_tail_mask, use_log1p)

    start = time.perf_counter()
    pipeline.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - start

    unsupervised = spec.family == "unsupervised"
    calibration_scores = spec.score(pipeline, data.X_calib) if unsupervised else None
    return ModelRun(
        key=spec.key,
        label=spec.label,
        family=spec.family,
        params=params,
        summary=spec.summarize(params),
        pipeline=pipeline,
        fit_seconds=fit_seconds,
        n_fit=len(X_fit),
        test_scores=spec.score(pipeline, data.X_test),
        calibration_scores=calibration_scores,
    )


def percentile_threshold(benign_scores: np.ndarray, percentile: float) -> float:
    """Percentil ``p`` dos scores benignos da calibração.

    Com a regra ``score > limiar``, cerca de (100 − p)% desses benignos
    ficam acima do limiar: é a FPR esperada em benignos novos.

    Parameters
    ----------
    benign_scores : numpy.ndarray
        Scores de anomalia dos benignos da calibração.
    percentile : float
        Percentil p, entre 0 e 100.
    """
    return float(np.percentile(benign_scores, percentile))


def predict(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Decisão binária: 1 (ataque) quando ``score > limiar``."""
    return (np.asarray(scores) > threshold).astype(np.int8)
