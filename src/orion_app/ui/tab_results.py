"""Aba Resultados: um supervisionado à esquerda e um não supervisionado à direita.

O slider do percentil do limiar não retreina: as métricas e os gráficos são
recalculados a partir dos scores guardados no experimento.
"""

from __future__ import annotations

import streamlit as st

from orion_app import evaluation
from orion_app.evaluation import METRIC_LABELS, Evaluation
from orion_app.formatting import fmt_float, fmt_general, fmt_int, fmt_seconds
from orion_app.models import THRESHOLD_PARAM, ModelSpec
from orion_app.training import SUPERVISED_THRESHOLD, ModelRun
from orion_app.ui import figures, state
from orion_app.ui.sidebar import CHANGED_MESSAGE
from orion_app.ui.widgets import param_widget

PLOT_OPTIONS = {"curves": "Curvas", "raincloud": "Raincloud"}
CLASS_MATRIX_WIDTH = 400  # px: texto da matriz por classe no tamanho do texto da página
METRIC_HELP = {
    "precision": "Dos fluxos marcados como ataque, a fração que era ataque (TP / (TP + FP)).",
    "recall": "Dos ataques do teste, a fração detectada (TP / (TP + FN)).",
    "f1": "Média harmônica entre precisão e recall.",
    "fpr": "Taxa de falsos positivos. Fração dos benignos marcados como ataque "
           "(FP / (FP + TN)).",
    "mcc": "Coeficiente de correlação de Matthews, de −1 a 1 (0 = acaso, 1 = perfeito). Usa as "
           "quatro células da matriz de confusão, inclusive os benignos acertados, que o F1 "
           "ignora.",
    "recall_unseen": "Recall só nos fluxos do vetor retirado do treino do supervisionado "
                     "(a versão DDoS, no teste).",
}
FIXED_THRESHOLD_HELP = (
    "No supervisionado o limiar é fixo, e o fluxo é marcado como ataque quando P(ataque) > 0,5. "
    "O limiar ajustável fica com o não supervisionado, que não tem probabilidade calibrada."
)


def render(ctx: state.AppContext, current: state.ExperimentConfig) -> None:
    """Desenha a aba Resultados.

    Parameters
    ----------
    ctx : AppContext
        Contexto do app: configuração, features, registro de modelos e dados.
    current : ExperimentConfig
        Configuração atual da sidebar; se diferir da treinada, a aba mostra o
        aviso de configuração alterada.
    """
    experiment = state.current_experiment()
    if experiment is None:
        st.info(
            "Ainda não há resultados. Escolha os dois modelos (e, se quiser, um ataque não "
            "visto) na barra lateral e clique em **Treinar**.",
            icon=":material/info:",
        )
        return
    if experiment.config != current:
        st.warning(CHANGED_MESSAGE, icon=":material/warning:")
    st.markdown(_header(ctx, experiment))

    if st.session_state.get(state.PLOT_KEY) not in PLOT_OPTIONS:
        st.session_state[state.PLOT_KEY] = "curves"
    plot = st.segmented_control(
        "Gráfico", list(PLOT_OPTIONS), format_func=PLOT_OPTIONS.get, key=state.PLOT_KEY,
        required=True,
        help="O mesmo tipo de gráfico é mostrado nas duas colunas. Curvas mostra precisão × "
             "recall e ROC, com o ponto de operação no limiar atual. Raincloud mostra a "
             "distribuição dos scores por classe.",
    )
    _model_columns(ctx, experiment, plot)
    if experiment.split.unseen_labels:
        st.caption("(*) Recall no ataque não visto. Só aparece quando um vetor sai do treino "
                   "do supervisionado.")


def _header(ctx: state.AppContext, exp: state.Experiment) -> str:
    cfg = exp.config
    unseen = (f"{cfg.unseen_vector} ({' + '.join(exp.split.unseen_labels)})"
              if cfg.unseen_vector else "nenhum")
    return (
        f"**Teste:** {ctx.settings.test_day.label}, {fmt_int(exp.split.test_idx.size)} fluxos · "
        f"**ataque não visto:** {unseen} · **pré-processamento:** {cfg.preprocessing_label}"
    )


def _row() -> list:
    """Uma linha com duas colunas: o mesmo bloco dos dois modelos fica alinhado."""
    return list(st.columns(2, gap="large"))


def _model_columns(ctx: state.AppContext, exp: state.Experiment, plot: str) -> None:
    """Desenha os dois modelos lado a lado, bloco a bloco (cabeçalho, limiar, métricas…)."""
    runs = (exp.supervised, exp.unsupervised)
    unseen = bool(exp.split.unseen_labels)
    for column, run in zip(_row(), runs, strict=True):
        with column:
            _model_header(ctx, run)
    results = []
    for column, run in zip(_row(), runs, strict=True):
        with column:
            threshold = _threshold_control(run)
        results.append(evaluation.evaluate(
            run.test_scores, exp.y_test, exp.strata_test, threshold, exp.order,
            exp.split.unseen_labels,
        ))
    for column, run, result in zip(_row(), runs, results, strict=True):
        with column:
            tiles, matrix = st.columns(2, gap="small", vertical_alignment="center")
            with tiles:
                _metric_tiles(result.metrics, unseen)
            with matrix:
                st.image(figures.confusion_png(result.confusion), width="content")
                _class_matrix(result, run.key)
    for column, run, result in zip(_row(), runs, results, strict=True):
        with column:
            _chart(ctx, exp, run, ctx.registry[run.key], result, plot)
    for column, run in zip(_row(), runs, strict=True):
        with column:
            if ctx.registry[run.key].native_importance:
                with st.expander("Importância das features"):
                    _importance(ctx, run)
            elif run.key == "kmeans":
                with st.expander("Escolher k"):
                    _choose_k(ctx, exp)


def _model_header(ctx: state.AppContext, run: ModelRun) -> None:
    supervised = run.family == "supervised"
    day = ctx.settings.supervised_day if supervised else ctx.settings.unsupervised_day
    st.subheader(f"{'Supervisionado' if supervised else 'Não supervisionado'}: {run.label}")
    st.caption(
        f"{run.summary}  \nTreino em {fmt_seconds(run.fit_seconds)} com "
        f"{fmt_int(run.n_fit)} fluxos do {day.label}" + ("" if supervised else ", sem rótulos")
    )


def _threshold_control(run: ModelRun) -> float:
    if run.family == "supervised":
        st.slider("Limiar sobre P(ataque)", 0.0, 1.0, value=SUPERVISED_THRESHOLD, disabled=True,
                  help=FIXED_THRESHOLD_HELP, key=f"fixed_threshold_{run.key}")
        st.caption("limiar = 0,5 (fixo)")
        return SUPERVISED_THRESHOLD
    percentile = param_widget(THRESHOLD_PARAM, state.THRESHOLD_KEY)
    threshold = run.threshold(percentile)
    st.caption(
        f"limiar bruto = {fmt_general(threshold)} (percentil {fmt_float(percentile, 1)} dos "
        f"scores dos {fmt_int(run.calibration_scores.size)} benignos de calibração)"
    )
    return threshold


def _metric_tiles(metrics: dict[str, float], unseen: bool) -> None:
    keys = ["precision", "recall", "f1", "fpr", "mcc"] + (["recall_unseen"] if unseen else [])
    for row in (keys[:2], keys[2:4], keys[4:]):
        for column, key in zip(st.columns(2), row, strict=False):
            label = METRIC_LABELS[key] + (" (*)" if key == "recall_unseen" else "")
            column.metric(label, fmt_float(metrics[key], 3), help=METRIC_HELP[key])


def _chart(
    ctx: state.AppContext, exp: state.Experiment, run: ModelRun, spec: ModelSpec,
    result: Evaluation, plot: str,
) -> None:
    if plot == "curves":
        m = result.metrics
        st.image(figures.curves_png(
            exp.y_test, run.test_scores, (m["recall"], m["precision"], m["fpr"]),
            (m["auc_pr"], m["auc_roc"]), result.threshold, run.label,
        ))
        return
    secondary = ctx.settings.secondary
    title = run.label  # o eixo x já diz qual é o score
    st.image(figures.raincloud_png(
        run.test_scores, exp.strata_test, tuple(exp.order), figures.styles_tuple(ctx.styles),
        result.threshold, spec.score_label, title,
        (0.0, 1.0) if run.family == "supervised" else None, tuple(exp.split.unseen_labels),
        secondary.raincloud_points_per_class, secondary.raincloud_density_per_class,
        ctx.settings.seed,
    ))


def _class_matrix(result: Evaluation, model_key: str) -> None:
    """Botão "Por classe" sob a matriz 2 × 2: abre a matriz de confusão por classe."""
    table = result.detection
    with st.popover("Por classe", icon=":material/table_rows:", key=f"by_class_{model_key}"):
        st.image(figures.class_confusion_png(
            tuple(table["Classe"]), tuple(int(v) for v in table["Fluxos no teste"]),
            tuple(int(v) for v in table["Marcados como ataque"]),
            tuple(bool(v) for v in table["Não visto"]),
        ), width=CLASS_MATRIX_WIDTH)


def _importance(ctx: state.AppContext, run: ModelRun) -> None:
    """Importância nativa: só RF e XGBoost (o KNN não tem e não ganha o expander)."""
    table = evaluation.native_importance(run.pipeline, ctx.feature_names)
    xlabel = ("Redução média de impureza (normalizada)" if run.key == "rf"
              else "Ganho médio nas divisões (normalizado)")
    st.image(figures.importance_png(table, f"Importância das features - {run.label}", xlabel))


def _choose_k(ctx: state.AppContext, exp: state.Experiment) -> None:
    settings, cfg = ctx.settings, exp.config
    st.caption(
        f"Silhouette média do K-means para k = {settings.kmeans.silhouette_k_min} a "
        f"{settings.kmeans.silhouette_k_max} em {fmt_int(settings.secondary.silhouette_benign)} "
        f"fluxos de treino do {settings.unsupervised_day.label}, com o pré-processamento do "
        "experimento. Quanto maior, mais compactos e separados os grupos."
    )
    with st.spinner("Calculando a curva silhouette…"):
        curve = state.silhouette_cached(cfg.use_log1p)
    default_k = ctx.registry["kmeans"].defaults()["n_clusters"]
    current_k = int(st.session_state.get(state.param_key("kmeans", "n_clusters"), default_k))
    best = evaluation.best_k(curve)
    st.image(figures.silhouette_png(curve, current_k, best))
    st.caption(
        f"k atual (barra lateral) = {current_k}; maior silhouette = {best}. Para usar outro k, "
        "ajuste o slider do K-means e clique em Treinar."
    )

