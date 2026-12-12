"""Simulador: fluxos de referência, valores dos sliders e inferência de um fluxo.

O simulador não treina nada: edita algumas features de um fluxo de
referência e pede a decisão aos dois modelos do último treino.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from orion_app.models import ModelSpec
from orion_app.training import predict

#: Nome da referência benigna no selectbox (as de ataque usam o rótulo da classe).
BENIGN_REFERENCE_LABEL = "Benigno típico"


def reference_flows(
    X: np.ndarray, strata: np.ndarray, feature_names: Sequence[str], order: Sequence[str]
) -> pd.DataFrame:
    """Fluxo de referência de cada classe: a mediana de cada feature no teste.

    Parameters
    ----------
    X : numpy.ndarray
        Features do conjunto de teste, em unidades originais.
    strata : numpy.ndarray
        Rótulo multiclasse de cada fluxo.
    feature_names : sequence of str
        Nomes das colunas de ``X``.
    order : sequence of str
        Ordem das linhas (classes ausentes do teste são ignoradas).

    Returns
    -------
    pandas.DataFrame
        Uma linha por classe e uma coluna por feature. A mediana resiste aos
        valores extremos das features de cauda longa.
    """
    frame = pd.DataFrame(np.asarray(X, dtype=float), columns=list(feature_names))
    medians = frame.groupby(np.asarray(strata), sort=False).median()
    return medians.reindex([c for c in order if c in medians.index])


def _round_significant(values: np.ndarray, digits: int) -> np.ndarray:
    magnitude = np.floor(np.log10(np.abs(values)))
    factor = 10.0 ** (digits - 1 - magnitude)
    return np.round(values * factor) / factor


def slider_grid(
    values: np.ndarray,
    log_scale: bool,
    n_points: int = 100,
    low: float = 0.5,
    high: float = 99.5,
) -> np.ndarray:
    """Valores possíveis de um slider, entre os percentis ``low`` e ``high``.

    Parameters
    ----------
    values : numpy.ndarray
        A feature na subamostra.
    log_scale : bool
        Grade geométrica (features de cauda longa). Com grade linear, valores
        pequenos ficariam inalcançáveis: a duração vai de 0 a ~10⁸ µs. O zero
        entra como primeiro valor quando é o percentil ``low``.
    n_points : int
        Tamanho da grade (as grades de inteiros usam todos os inteiros da
        faixa, se couberem).
    low, high : float
        Percentis que limitam a faixa.

    Returns
    -------
    numpy.ndarray
        Valores ordenados e únicos, com pelo menos dois elementos. Os da grade
        geométrica têm 3 algarismos significativos.
    """
    v = np.asarray(values, dtype=float)
    lo, hi = (float(p) for p in np.percentile(v, [low, high]))
    if log_scale:
        positive = v[v > 0]
        start = max(lo, float(np.percentile(positive, low))) if positive.size else 1.0
        stop = max(hi, start * 10)
        grid = _round_significant(np.geomspace(start, stop, n_points), 3)
        if lo <= 0:
            grid = np.r_[0.0, grid]
    elif np.all(v == np.round(v)) and hi - lo <= n_points:
        grid = np.arange(np.floor(lo), np.ceil(hi) + 1)
    else:
        grid = np.linspace(lo, hi, n_points)
    grid = np.unique(grid)
    return grid if grid.size >= 2 else np.r_[grid, grid[-1] + 1]


def slider_options(grid: np.ndarray, reference: float) -> tuple[float, ...]:
    """Opções do slider: a grade mais o valor da referência (valor inicial exato).

    Se a referência cair fora dos percentis, a faixa se estende até ela.

    Parameters
    ----------
    grid : numpy.ndarray
        Grade da feature (ver :func:`slider_grid`).
    reference : float
        Valor da feature no fluxo de referência.

    Returns
    -------
    tuple of float
        Valores em ordem crescente, sem repetição.
    """
    return tuple(float(x) for x in np.unique(np.r_[np.asarray(grid, dtype=float), reference]))


def score_flow(spec: ModelSpec, pipeline: Pipeline, x: np.ndarray) -> float:
    """Score de um único fluxo (P(ataque) ou score de anomalia).

    Parameters
    ----------
    spec : ModelSpec
        Modelo, que define a função de score.
    pipeline : sklearn.pipeline.Pipeline
        Pipeline ajustado no último treino.
    x : numpy.ndarray
        As 17 features do fluxo, em unidades originais.
    """
    return float(spec.score(pipeline, np.asarray(x, dtype=float).reshape(1, -1))[0])


def is_attack(score: float, threshold: float) -> bool:
    """Decisão para um fluxo: ``score > limiar`` = ataque (a mesma regra da avaliação)."""
    return bool(predict(np.array([score]), threshold)[0])
