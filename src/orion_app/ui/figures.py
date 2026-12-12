"""Gráficos renderizados em PNG com cache, para exibir com ``st.image``.

Cada gráfico é renderizado por uma função com ``st.cache_data`` (os
argumentos são arrays e valores simples), na resolução de tela.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from orion_app import plots
from orion_app.plots import ClassStyle


@st.cache_data(max_entries=64, show_spinner=False)
def confusion_png(confusion: np.ndarray) -> bytes:
    """PNG da matriz de confusão compacta (cache pela matriz)."""
    return plots.figure_to_png(plots.confusion_figure(confusion))


@st.cache_data(max_entries=64, show_spinner=False)
def class_confusion_png(
    classes: tuple[str, ...], totals: tuple[int, ...], attacks: tuple[int, ...],
    unseen: tuple[bool, ...],
) -> bytes:
    """PNG da matriz de confusão por classe."""
    return plots.figure_to_png(plots.class_confusion_figure(classes, totals, attacks, unseen))


@st.cache_data(max_entries=64, show_spinner=False)
def curves_png(
    y_true: np.ndarray, scores: np.ndarray, operating_point: tuple[float, float, float],
    areas: tuple[float, float], threshold: float, title: str,
) -> bytes:
    """PNG das curvas PR e ROC com o ponto de operação atual."""
    fig = plots.curves_figure(y_true, scores, operating_point, areas, threshold, title)
    return plots.figure_to_png(fig)


@st.cache_data(max_entries=64, show_spinner=False)
def raincloud_png(
    scores: np.ndarray, strata: np.ndarray, order: tuple[str, ...],
    styles: tuple[tuple[str, str, str], ...], threshold: float, xlabel: str, title: str,
    bounds: tuple[float, float] | None, highlight: tuple[str, ...],
    points_per_class: int, density_per_class: int, seed: int,
) -> bytes:
    """PNG do raincloud por classe, com a linha do limiar."""
    fig = plots.raincloud_figure(
        scores, strata, order, _style_map(styles), threshold, xlabel, title, bounds=bounds,
        highlight=highlight, points_per_class=points_per_class,
        density_per_class=density_per_class, seed=seed,
    )
    return plots.figure_to_png(fig)


@st.cache_data(max_entries=32, show_spinner=False)
def importance_png(table: pd.DataFrame, title: str, xlabel: str) -> bytes:
    """PNG das barras de importância das features."""
    return plots.figure_to_png(plots.importance_figure(table, title, xlabel))


@st.cache_data(max_entries=32, show_spinner=False)
def silhouette_png(curve: pd.DataFrame, current_k: int, best_k: int) -> bytes:
    """PNG da curva silhouette × k do K-means."""
    return plots.figure_to_png(plots.silhouette_figure(curve, current_k, best_k))


@st.cache_data(max_entries=8, show_spinner=False)
def pca_png(
    coords: np.ndarray, labels: np.ndarray, order: tuple[str, ...],
    styles: tuple[tuple[str, str, str], ...], variance: tuple[float, ...], title: str,
) -> bytes:
    """PNG da dispersão do PCA 2D colorida por classe."""
    fig = plots.pca_scatter_figure(coords, labels, order, _style_map(styles), variance, title)
    return plots.figure_to_png(fig)


@st.cache_data(max_entries=64, show_spinner=False)
def simulator_pca_png(
    coords: np.ndarray, labels: np.ndarray, order: tuple[str, ...],
    styles: tuple[tuple[str, str, str], ...], variance: tuple[float, ...],
    reference_xy: tuple[float, float], edited_xy: tuple[float, float], reference_label: str,
) -> bytes:
    """PNG do plano do PCA com a referência e o fluxo editado."""
    fig = plots.simulator_pca_figure(coords, labels, order, _style_map(styles), variance,
                                     reference_xy, edited_xy, reference_label)
    return plots.figure_to_png(fig)


def _style_map(styles: tuple[tuple[str, str, str], ...]) -> dict[str, ClassStyle]:
    return {label: ClassStyle(color, marker) for label, color, marker in styles}


def styles_tuple(styles: dict[str, ClassStyle]) -> tuple[tuple[str, str, str], ...]:
    """Estilos em forma hashável, para a chave do cache."""
    return tuple((label, s.color, s.marker) for label, s in styles.items())
