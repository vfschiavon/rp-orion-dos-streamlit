"""Aba Simulador: edita um fluxo de referência e mostra a decisão dos dois modelos.

Só inferência: os modelos são os do último treino e nada é retreinado. A key
de cada slider inclui a referência, e as keys de outras referências são
apagadas; assim trocar a referência reinicia os sliders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from orion_app import simulator
from orion_app.formatting import fmt_float, fmt_general, fmt_int, fmt_number
from orion_app.models import THRESHOLD_PARAM
from orion_app.training import SUPERVISED_THRESHOLD, ModelRun
from orion_app.ui import figures, state
from orion_app.ui.sidebar import CHANGED_MESSAGE

EDITED_ROW_STYLE = "background-color: #fdf1d6"
SLIDER_RATIONALE = (
    "Estas {n_sim} features são as que descrevem um flood de forma "
    "direta e legível (duração, bytes em cada sentido, taxa de pacotes) e as flags FIN e RST, "
    "as únicas contagens de flags entre as {n_all}, ligadas aos vetores FIN e RST. As demais "
    "(intervalos entre chegadas, janelas TCP, retransmissões e transferências em bloco) são "
    "menos intuitivas e em parte variam junto com essas."
)


def render(ctx: state.AppContext, current: state.ExperimentConfig) -> None:
    """Desenha a aba Simulador.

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
            "O simulador usa os dois modelos do último treino. Escolha a configuração na barra "
            "lateral e clique em **Treinar**.",
            icon=":material/info:",
        )
        return
    if experiment.config != current:
        st.warning(CHANGED_MESSAGE, icon=":material/warning:")
    references = state.reference_table()
    st.caption(
        "Escolha um fluxo de referência e mexa nos sliders. Os dois modelos do último treino "
        "classificam o fluxo editado na hora, sem retreino. As features sem slider ficam no "
        "valor da referência."
    )
    st.caption(SLIDER_RATIONALE.format(
        n_sim=sum(f.simulator for f in ctx.features), n_all=len(ctx.features)
    ))
    left, right = st.columns([2, 3], gap="large")
    with left:
        reference, label = _reference_select(ctx, experiment, references)
        base = references.loc[reference].to_numpy(dtype=float)
        prefix = f"{state.SIM_VALUE_PREFIX}{reference}|"
        edited = _sliders(ctx, prefix, base)
        st.button("Voltar à referência", on_click=_reset_sliders, args=(prefix,),
                  disabled=bool(np.allclose(base, edited)), icon=":material/undo:",
                  help="Devolve todos os sliders ao valor da referência.")
        with st.expander(f"Vetor completo ({len(ctx.features)} features)"):
            _vector_table(ctx, base, edited)
    with right:
        _outputs(ctx, experiment, base, edited)
        _pca(ctx, base, edited, label)


def _reference_select(
    ctx: state.AppContext, exp: state.Experiment, references: pd.DataFrame
) -> tuple[str, str]:
    benign = ctx.settings.benign_value
    unseen = set(exp.split.unseen_labels)
    options = list(references.index)

    def label(cls: str) -> str:
        """Nome da referência no selectbox, com a marca de ataque não visto."""
        if cls == benign:
            return simulator.BENIGN_REFERENCE_LABEL
        return f"{cls} (não visto)" if cls in unseen else cls

    state.ensure_default(state.SIM_REFERENCE_KEY, benign if benign in options else options[0])
    if st.session_state[state.SIM_REFERENCE_KEY] not in options:
        st.session_state[state.SIM_REFERENCE_KEY] = options[0]
    reference = st.selectbox(
        "Fluxo de referência", options, format_func=label, key=state.SIM_REFERENCE_KEY,
        help="Fluxo típico da classe, com a mediana de cada feature no teste (Dia 4), em unidades "
             "originais. Trocar a referência reinicia os sliders.",
    )
    n_flows = int(np.sum(exp.strata_test == reference))
    st.caption(
        f"Referência = mediana de cada feature nos {fmt_int(n_flows)} fluxos desta classe no "
        f"teste ({ctx.settings.test_day.label}). A mediana resiste a valores extremos; como é "
        "tirada feature a feature, o vetor é um fluxo típico, não necessariamente um fluxo real. "
        "Serve só para a inferência e não entra em nenhum ajuste."
    )
    return reference, label(reference)


def _sliders(ctx: state.AppContext, prefix: str, base: np.ndarray) -> np.ndarray:
    for key in list(st.session_state):
        if isinstance(key, str) and key.startswith(state.SIM_VALUE_PREFIX) \
                and not key.startswith(prefix):
            del st.session_state[key]
    grids = state.simulator_grids()
    names = ctx.feature_names
    edited = base.copy()
    for feature in ctx.features:
        if not feature.simulator:
            continue
        i = names.index(feature.name)
        key = prefix + feature.name
        state.ensure_default(key, float(base[i]))
        scale = "logarítmica" if feature.heavy_tail else "linear"
        edited[i] = st.select_slider(
            feature.description.split(";")[0],
            simulator.slider_options(grids[feature.name], base[i]),
            key=key, format_func=fmt_number,
            help=f"`{feature.name}`: {feature.description}. Aumentar ou diminuir muda só "
                 "esta feature do fluxo; as outras ficam na referência. O padrão é o valor da "
                 "referência. A faixa vai dos percentis 0,5 a 99,5 da subamostra, em escala "
                 f"{scale}, estendida até a referência se ela cair fora do intervalo.",
        )
    return edited


def _reset_sliders(prefix: str) -> None:
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith(prefix)]:
        del st.session_state[key]


def _vector_table(ctx: state.AppContext, base: np.ndarray, edited: np.ndarray) -> None:
    changed = ~np.isclose(base, edited)
    table = pd.DataFrame({
        "Feature": ctx.feature_names,
        "Referência": base,
        "Fluxo editado": edited,
    })
    styler = table.style.format({"Referência": fmt_number, "Fluxo editado": fmt_number})
    styler = styler.apply(
        lambda row: [EDITED_ROW_STYLE if changed[row.name] else ""] * len(row), axis=1
    )
    st.dataframe(styler, hide_index=True, width="stretch", height="content")
    st.caption("As linhas destacadas são as features alteradas nos sliders.")


def _outputs(
    ctx: state.AppContext, exp: state.Experiment, base: np.ndarray, edited: np.ndarray
) -> None:
    percentile = float(st.session_state.get(state.THRESHOLD_KEY, THRESHOLD_PARAM.default))
    for column, run in zip(st.columns(2, gap="medium"), (exp.supervised, exp.unsupervised),
                           strict=True):
        with column:
            _model_output(ctx, run, base, edited, percentile)


def _model_output(
    ctx: state.AppContext, run: ModelRun, base: np.ndarray, edited: np.ndarray,
    percentile: float,
) -> None:
    spec = ctx.registry[run.key]
    supervised = run.family == "supervised"
    fmt = (lambda v: fmt_float(v, 3)) if supervised else _fmt_score
    threshold = SUPERVISED_THRESHOLD if supervised else run.threshold(percentile)
    reference_score = simulator.score_flow(spec, run.pipeline, base)
    score = simulator.score_flow(spec, run.pipeline, edited)
    delta = score - reference_score

    st.markdown(f"**{'Supervisionado' if supervised else 'Não supervisionado'}: {run.label}**")
    st.metric(
        "P(ataque)" if supervised else spec.score_label, fmt(score),
        delta=f"{'+' if delta > 0 else '-'}{fmt(abs(delta))}" if delta else "0",
        delta_color="inverse" if delta else "off", delta_arrow="auto" if delta else "off",
        delta_description="vs. referência",
        help="Probabilidade de ataque estimada pelo modelo." if supervised else
             "Quanto maior, mais o fluxo foge do tráfego benigno visto no treino (Dia 2).",
    )
    attack = simulator.is_attack(score, threshold)
    st.badge("Ataque" if attack else "Benigno", color="red" if attack else "green",
             icon=":material/warning:" if attack else ":material/check_circle:")
    reference_attack = simulator.is_attack(reference_score, threshold)
    if supervised:
        rule = "limiar = 0,5 (fixo)"
    else:
        rule = (f"limiar = {fmt_general(threshold)} (percentil {fmt_float(percentile, 1)} dos "
                f"{fmt_int(run.calibration_scores.size)} benignos de calibração; ajuste na aba "
                "Resultados)")
    st.caption(
        f"{rule}. Na referência, {fmt(reference_score)} → "
        f"{'ataque' if reference_attack else 'benigno'}."
    )


def _fmt_score(value: float) -> str:
    """Score de anomalia com 4 algarismos significativos, sem cortar zeros (19,00)."""
    return f"{value:#.4g}".replace(".", ",")


def _pca(ctx: state.AppContext, base: np.ndarray, edited: np.ndarray, label: str) -> None:
    coords, labels = state.pca_points()
    explained = state.pca_explained()
    order = tuple(c for c in state.class_order() if c in set(labels))
    reference_xy, edited_xy = (
        (float(x), float(y)) for x, y in state.pca_project(np.vstack([base, edited]))
    )
    styles = figures.styles_tuple(ctx.styles)
    st.image(
        figures.simulator_pca_png(coords, labels, order, styles, explained, reference_xy,
                                  edited_xy, label),
        width="content",
    )
    st.caption(
        f"O fundo mostra os {fmt_int(len(labels))} fluxos da aba Dados. O PCA de visualização "
        "é fixo (log1p + StandardScaler), independente do pré-processamento dos modelos."
    )
