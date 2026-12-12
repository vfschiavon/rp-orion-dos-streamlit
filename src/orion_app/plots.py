"""Gráficos em matplotlib + seaborn (backend Agg, sem Streamlit).

Cada função devolve uma ``Figure``; :func:`figure_to_png` a converte em PNG
(resolução de tela) e fecha a figura.

Cores
-----
Paleta seaborn ``"colorblind"``. O benigno é cinza (neutro) e cada vetor de
ataque tem uma cor fixa, em ordem validada para daltonismo (protanopia e
deuteranopia) entre vetores vizinhos. ``DoS X`` e ``DDoS X`` compartilham a
cor do vetor ``X`` e se distinguem pelo marcador (círculo e triângulo) e pelo
rótulo: 16 classes de ataque não cabem numa paleta categórica legível.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from orion_app.evaluation import pr_curve, roc_points, row_percentages
from orion_app.formatting import fmt_float, fmt_general, fmt_int, fmt_pct

DISPLAY_DPI = 150

_PALETTE = sns.color_palette("colorblind").as_hex()
#: Posições na paleta "colorblind" para os vetores, na ordem de settings.yaml
#: (ACK, FIN, ICMP, PSH, RST, SYN, UDP, URG). Ordem escolhida pelo validador de
#: paletas: ΔE ≥ 20 entre vetores vizinhos sob protanopia e deuteranopia.
_VECTOR_SLOTS = (5, 0, 3, 9, 1, 4, 8, 2)
_BENIGN_SLOT = 7  # cinza
_MARKERS = ("o", "^", "s", "D")

TEXT = "#262730"
MUTED = "#8a8a8a"
CURVE = _PALETTE[0]   # azul: curvas e barras de série única
ACCENT = _PALETTE[3]  # vermelhão: ponto de operação e marcações


def apply_style() -> None:
    """Tema discreto: grade fina, eixos recessivos e texto escuro."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=0.85,
        rc={
            "grid.color": "#ebebeb",
            "grid.linewidth": 0.6,
            "axes.edgecolor": "#cfcfcf",
            "axes.linewidth": 0.6,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "text.color": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.frameon": False,
            "figure.dpi": DISPLAY_DPI,
        },
    )


apply_style()


@dataclass(frozen=True)
class ClassStyle:
    """Cor e marcador fixos de uma classe."""

    color: str
    marker: str


def class_styles(
    attack_vectors: Mapping[str, Sequence[str]], benign_value: str
) -> dict[str, ClassStyle]:
    """Estilo fixo de cada classe: cor pelo vetor, marcador pela posição no vetor.

    Raises
    ------
    ValueError
        Se houver mais de 8 vetores (a paleta categórica não tem mais cores
        legíveis).
    """
    if len(attack_vectors) > len(_VECTOR_SLOTS):
        raise ValueError(f"No máximo {len(_VECTOR_SLOTS)} vetores de ataque têm cor própria.")
    styles = {benign_value: ClassStyle(_PALETTE[_BENIGN_SLOT], "o")}
    for slot, labels in zip(_VECTOR_SLOTS, attack_vectors.values(), strict=False):
        for i, label in enumerate(labels):
            styles[label] = ClassStyle(_PALETTE[slot], _MARKERS[i % len(_MARKERS)])
    return styles


def figure_to_png(fig: Figure, dpi: int = DISPLAY_DPI) -> bytes:
    """Converte a figura em PNG e a fecha (libera memória do matplotlib).

    Sem ``bbox_inches="tight"``: o PNG mantém o tamanho da figura, para que
    gráficos do mesmo tipo tenham o mesmo tamanho nas duas colunas (o layout
    "constrained" já mantém rótulos e legendas dentro da figura).
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Resultados
# --------------------------------------------------------------------------

def confusion_figure(confusion: np.ndarray) -> Figure:
    """Matriz de confusão 2 × 2 compacta, com contagens e percentual por linha.

    Pequena para caber ao lado das métricas: sem título (a coluna já diz o
    modelo) e com rótulos curtos.
    """
    pct = row_percentages(np.asarray(confusion))
    fig, ax = plt.subplots(figsize=(2.6, 2.4), layout="constrained")
    cmap = sns.light_palette(CURVE, as_cmap=True)
    sns.heatmap(pct, vmin=0, vmax=100, cmap=cmap, cbar=False, square=True,
                linewidths=1.5, linecolor="white", ax=ax)
    for (row, col), count in np.ndenumerate(confusion):
        ax.text(col + 0.5, row + 0.5, f"{fmt_int(count)}\n({fmt_pct(pct[row, col])})",
                ha="center", va="center", fontsize=9,
                color="white" if pct[row, col] > 55 else TEXT)
    names = ["Benigno", "Ataque"]
    ax.set_xticks([0.5, 1.5], names, fontsize=8.5)
    ax.set_yticks([0.5, 1.5], names, rotation=90, va="center", fontsize=8.5)
    ax.set_xlabel("Previsto", fontsize=9)
    ax.set_ylabel("Real", fontsize=9)
    ax.tick_params(length=0, pad=2)
    return fig


def class_confusion_figure(
    classes: Sequence[str], totals: Sequence[int], attacks: Sequence[int],
    unseen: Sequence[bool],
) -> Figure:
    """Matriz de confusão por classe: uma linha por classe real, colunas previstas.

    Mesmo estilo da matriz 2 × 2 (contagem e percentual da linha, cor pelo
    percentual). Na linha do benigno, a coluna Ataque é a FPR; em cada
    ataque, é o recall da classe. O ataque não visto aparece em negrito.

    Parameters
    ----------
    classes : sequence of str
        Classes do teste, na ordem das linhas.
    totals, attacks : sequence of int
        Fluxos da classe no teste e quantos foram marcados como ataque.
    unseen : sequence of bool
        ``True`` nas classes do ataque não visto.
    """
    attacks = np.asarray(attacks, dtype=int)
    counts = np.column_stack([np.asarray(totals, dtype=int) - attacks, attacks])
    pct = row_percentages(counts)
    n_rows = len(classes)
    fig, ax = plt.subplots(figsize=(3.9, 0.3 * n_rows + 0.75), layout="constrained")
    cmap = sns.light_palette(CURVE, as_cmap=True)
    sns.heatmap(pct, vmin=0, vmax=100, cmap=cmap, cbar=False, linewidths=1.5,
                linecolor="white", ax=ax)
    for (row, col), count in np.ndenumerate(counts):
        ax.text(col + 0.5, row + 0.5, f"{fmt_int(count)} ({fmt_pct(pct[row, col])})",
                ha="center", va="center", fontsize=8,
                color="white" if pct[row, col] > 55 else TEXT)
    labels = [f"{c} (não visto)" if flag else c for c, flag in zip(classes, unseen, strict=True)]
    ax.set_yticks(np.arange(n_rows) + 0.5, labels, rotation=0, fontsize=8)
    for tick, flag in zip(ax.get_yticklabels(), unseen, strict=True):
        if flag:
            tick.set_fontweight("bold")
    ax.set_xticks([0.5, 1.5], ["Benigno", "Ataque"], fontsize=8)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Previsto", fontsize=8.5)
    ax.set_ylabel("")
    ax.tick_params(length=0, pad=3)
    return fig


def curves_figure(
    y_true: np.ndarray,
    scores: np.ndarray,
    operating_point: tuple[float, float, float],
    areas: tuple[float, float],
    threshold: float,
    title: str,
) -> Figure:
    """Curva precisão × recall e curva ROC lado a lado, com o ponto de operação.

    Parameters
    ----------
    y_true : numpy.ndarray
        Rótulo binário do teste.
    scores : numpy.ndarray
        P(ataque) ou score de anomalia de cada fluxo.
    operating_point : tuple of (float, float, float)
        ``(recall, precisão, FPR)`` no limiar atual, marcado nas duas curvas.
    areas : tuple of (float, float)
        ``(AUC-PR, AUC-ROC)``, mostradas nas legendas.
    threshold : float
        Limiar atual, citado no rótulo do ponto de operação.
    title : str
        Título da figura.
    """
    op_recall, op_precision, op_fpr = operating_point
    auc_pr, auc_roc = areas
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(6.6, 3.4), layout="constrained")
    point = {"s": 60, "color": ACCENT, "edgecolors": "white", "linewidths": 2, "zorder": 5,
             "label": f"Ponto de operação (limiar = {fmt_general(threshold)})"}

    precision, recall = pr_curve(y_true, scores)
    prevalence = float(np.mean(y_true))
    ax_pr.axhline(prevalence, color=MUTED, ls=":", lw=1,
                  label=f"Sem habilidade (prevalência = {fmt_float(prevalence)})")
    ax_pr.plot(recall, precision, color=CURVE, lw=2, drawstyle="steps-post",
               label=f"AUC-PR = {fmt_float(auc_pr)}")
    ax_pr.scatter([op_recall], [op_precision], **point)
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(min(0.0, prevalence - 0.05), 1.04)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precisão")
    ax_pr.set_title("Precisão × recall", fontsize=10)
    ax_pr.legend(loc="lower left", fontsize=7)

    fpr, tpr = roc_points(y_true, scores)
    ax_roc.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1, label="Sem habilidade")
    ax_roc.plot(fpr, tpr, color=CURVE, lw=2, label=f"AUC-ROC = {fmt_float(auc_roc)}")
    ax_roc.scatter([op_fpr], [op_recall], **point)
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.04)
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("Recall (TPR)")
    ax_roc.set_title("ROC", fontsize=10)
    ax_roc.legend(loc="lower right", fontsize=7)

    for ax in (ax_pr, ax_roc):
        sns.despine(ax=ax)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    return fig


def _scott_bandwidth(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return 1.06 * float(np.std(values)) * len(values) ** (-1 / 5)


def _kde(values: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    """Densidade gaussiana simples (sem SciPy), estável para valores repetidos."""
    z = (grid[:, None] - values[None, :]) / bandwidth
    return np.exp(-0.5 * z**2).mean(axis=1)


def raincloud_figure(
    scores: np.ndarray,
    strata: np.ndarray,
    order: Sequence[str],
    styles: Mapping[str, ClassStyle],
    threshold: float,
    xlabel: str,
    title: str,
    bounds: tuple[float, float] | None = None,
    highlight: Sequence[str] = (),
    points_per_class: int = 400,
    density_per_class: int = 5000,
    seed: int = 28,
) -> Figure:
    """Raincloud horizontal: meio violino + boxplot estreito + pontos com jitter.

    Parameters
    ----------
    scores : numpy.ndarray
        P(ataque) ou score de anomalia de cada fluxo do teste.
    strata : numpy.ndarray
        Rótulo multiclasse de cada fluxo (uma linha por classe).
    order : sequence of str
        Ordem das linhas.
    styles : mapping of str to ClassStyle
        Cor e marcador de cada classe.
    threshold : float
        Limiar de decisão (linha vertical tracejada).
    xlabel, title : str
        Textos do gráfico.
    bounds : tuple of float, optional
        Domínio do score (ex.: (0, 1) para P(ataque)); corta a densidade.
    highlight : sequence of str
        Classes destacadas no eixo y (ataque não visto).
    points_per_class, density_per_class : int
        Subamostras de pontos e da densidade (estratificadas, semente fixa).
    seed : int
        Semente das subamostras e do jitter.
    """
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    strata = np.asarray(strata)
    classes = [c for c in order if np.any(strata == c)]
    span = float(np.ptp(scores)) or 1.0

    fig, ax = plt.subplots(figsize=(6.4, 1.1 + 0.52 * len(classes)), layout="constrained")
    for row, cls in enumerate(classes):
        values = scores[strata == cls]
        style = styles.get(cls, ClassStyle(MUTED, "o"))
        dens = values if len(values) <= density_per_class else rng.choice(
            values, density_per_class, replace=False)
        bw = max(_scott_bandwidth(dens), 0.01 * span)
        lo, hi = dens.min() - 3 * bw, dens.max() + 3 * bw
        if bounds is not None:
            lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
        grid = np.linspace(lo, hi, 256)
        height = _kde(dens, grid, bw)
        height = 0.42 * height / height.max()
        ax.fill_between(grid, row - height, row, color=style.color, alpha=0.6, lw=0)
        ax.plot(grid, row - height, color="#4a4a4a", lw=0.5)

        ax.boxplot(values, positions=[row + 0.1], widths=0.08, orientation="horizontal",
                   showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": "white", "edgecolor": TEXT, "linewidth": 0.8},
                   medianprops={"color": TEXT, "linewidth": 1.4},
                   whiskerprops={"color": TEXT, "linewidth": 0.8},
                   capprops={"color": TEXT, "linewidth": 0.8})

        points = values if len(values) <= points_per_class else rng.choice(
            values, points_per_class, replace=False)
        jitter = row + 0.2 + rng.uniform(0, 0.22, size=len(points))
        ax.scatter(points, jitter, s=6, color=style.color, marker=style.marker, alpha=0.55,
                   linewidths=0.25, edgecolors="#33333380")

    ax.axvline(threshold, color=TEXT, ls="--", lw=1.1, label=f"Limiar = {fmt_general(threshold)}")
    labels = [f"{c} (não visto)" if c in highlight else c for c in classes]
    ax.set_yticks(range(len(classes)), labels)
    for tick, cls in zip(ax.get_yticklabels(), classes, strict=True):
        if cls in highlight:
            tick.set_fontweight("bold")
    ax.set_ylim(len(classes) - 0.45, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    sns.despine(ax=ax, left=True)
    ax.tick_params(axis="y", length=0)
    return fig


def silhouette_figure(curve: pd.DataFrame, current_k: int, best_k: int) -> Figure:
    """Curva silhouette × k, com o k atual e o de maior silhouette marcados."""
    fig, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
    ax.plot(curve["k"], curve["silhouette"], color=CURVE, lw=2, marker="o", ms=5)
    ax.axvline(current_k, color=ACCENT, ls="--", lw=1.2, label=f"k atual = {current_k}")
    best = curve.loc[curve["k"] == best_k, "silhouette"]
    ax.scatter([best_k], best, s=140, facecolors="none", edgecolors=TEXT, linewidths=1.5,
               zorder=5, label=f"Maior silhouette (k = {best_k})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("k (número de grupos)")
    ax.set_ylabel("Silhouette média")
    ax.set_title("Silhouette × k nos benignos do treino")
    ax.legend(loc="upper right", fontsize=8)
    sns.despine(ax=ax)
    return fig


def importance_figure(table: pd.DataFrame, title: str, xlabel: str) -> Figure:
    """Barras horizontais ordenadas (maior importância no topo)."""
    ordered = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 0.9 + 0.28 * len(ordered)), layout="constrained")
    xerr = ordered["std"] if "std" in ordered.columns else None
    ax.barh(ordered["feature"], ordered["importance"], color=CURVE, height=0.62, xerr=xerr,
            error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 0})
    ax.axvline(0, color="#cfcfcf", lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    sns.despine(ax=ax, left=True)
    ax.tick_params(axis="y", length=0)
    return fig


# --------------------------------------------------------------------------
# Dados e Simulador: PCA
# --------------------------------------------------------------------------

def _pc_label(index: int, variance: Sequence[float]) -> str:
    return f"PC{index + 1} ({fmt_float(variance[index], 1)}% da variância)"


def _scatter_classes(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    order: Sequence[str],
    styles: Mapping[str, ClassStyle],
    size: float,
) -> None:
    """Pontos coloridos pela classe, na ordem dada (o benigno, primeiro, fica por baixo)."""
    for cls in order:
        mask = labels == cls
        if not mask.any():
            continue
        style = styles.get(cls, ClassStyle(MUTED, "o"))
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size, color=style.color,
                   marker=style.marker, alpha=0.6, linewidths=0,
                   label=f"{cls} ({fmt_int(mask.sum())})")


def pca_scatter_figure(
    coords: np.ndarray,
    labels: np.ndarray,
    order: Sequence[str],
    styles: Mapping[str, ClassStyle],
    variance: Sequence[float],
    title: str,
) -> Figure:
    """Dispersão no plano do PCA, colorida pela classe (contagem na legenda).

    Parameters
    ----------
    coords : numpy.ndarray
        Coordenadas ``(n, 2)`` em PC1 e PC2.
    labels : numpy.ndarray
        Classe de cada ponto.
    order : sequence of str
        Ordem das classes (desenho e legenda).
    styles : mapping of str to ClassStyle
        Cor e marcador fixos de cada classe.
    variance : sequence of float
        Variância explicada (%) de PC1 e PC2, para os rótulos dos eixos.
    title : str
        Título do gráfico.
    """
    coords = np.asarray(coords, dtype=float)
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    _scatter_classes(ax, coords, np.asarray(labels), order, styles, size=9)
    ax.set_xlabel(_pc_label(0, variance))
    ax.set_ylabel(_pc_label(1, variance))
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, markerscale=1.8,
              handletextpad=0.3, borderaxespad=0)
    sns.despine(ax=ax)
    return fig


def simulator_pca_figure(
    coords: np.ndarray,
    labels: np.ndarray,
    order: Sequence[str],
    styles: Mapping[str, ClassStyle],
    variance: Sequence[float],
    reference_xy: tuple[float, float],
    edited_xy: tuple[float, float],
    reference_label: str,
) -> Figure:
    """Plano do PCA da aba Dados ao fundo, com a referência e o fluxo editado.

    A referência é um círculo vazado e o fluxo editado, uma estrela; uma seta
    liga os dois quando o fluxo foi alterado.

    Parameters
    ----------
    coords, labels : numpy.ndarray
        Pontos de fundo no plano do PCA e a classe de cada um.
    order : sequence of str
        Ordem das classes na legenda.
    styles : mapping of str to ClassStyle
        Cor e marcador fixos de cada classe.
    variance : sequence of float
        Variância explicada (%) por PC1 e PC2.
    reference_xy, edited_xy : tuple of (float, float)
        Projeções do fluxo de referência e do fluxo editado.
    reference_label : str
        Nome da referência na legenda.
    """
    coords = np.asarray(coords, dtype=float)
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    for cls in order:
        mask = labels == cls
        if mask.any():
            style = styles.get(cls, ClassStyle(MUTED, "o"))
            ax.scatter(coords[mask, 0], coords[mask, 1], s=7, color=style.color,
                       marker=style.marker, alpha=0.18, linewidths=0, label=cls)
    moved = not np.allclose(reference_xy, edited_xy)
    if moved:
        ax.annotate("", xy=edited_xy, xytext=reference_xy, zorder=6,
                    arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 1.1,
                                "shrinkA": 7, "shrinkB": 9})
    ax.scatter(*reference_xy, s=170, facecolors="none", edgecolors=TEXT, linewidths=2,
               zorder=7, label=f"Referência: {reference_label}")
    ax.scatter(*edited_xy, s=320, marker="*", color=ACCENT, edgecolors="white",
               linewidths=1.2, zorder=8, label="Fluxo editado")
    ax.set_xlabel(_pc_label(0, variance))
    ax.set_ylabel(_pc_label(1, variance))
    ax.set_title("Fluxo simulado no plano do PCA")
    handles, names = ax.get_legend_handles_labels()
    legend = ax.legend(handles[-2:] + handles[:-2], names[-2:] + names[:-2], loc="upper left",
                       bbox_to_anchor=(1.01, 1.0), fontsize=7.5, handletextpad=0.3,
                       borderaxespad=0)
    for handle in legend.legend_handles[2:]:  # classes: opacas na legenda, claras no fundo
        handle.set_alpha(0.8)
        handle.set_sizes([30])
    sns.despine(ax=ax)
    return fig
