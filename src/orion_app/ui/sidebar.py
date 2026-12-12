"""Barra lateral: ataque não visto, log1p, modelos, hiperparâmetros e treino.

Sem ``st.form``: dentro de um formulário, widgets condicionais (como os
hiperparâmetros do modelo escolhido) não atualizam. O treino só acontece no
botão "Treinar".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from orion_app import splits
from orion_app.formatting import fmt_int
from orion_app.models import LOG1P_PARAM, models_of
from orion_app.ui import state
from orion_app.ui.widgets import model_param_widgets, param_widget

CHANGED_MESSAGE = "Configuração alterada - clique em Treinar para atualizar os resultados"

VECTOR_HELP = (
    "Vetor de ataque retirado do treino do supervisionado. Sai a versão DoS do Dia 3, e o "
    "teste (Dia 4) mantém a versão DDoS. O não supervisionado não muda, porque nunca vê "
    "ataques. As métricas ganham o recall só nesse vetor. Padrão nenhum (o supervisionado "
    "vê os 8 vetores)."
)
FAMILY_HELP = {
    "supervised": (
        "Treina com os fluxos rotulados do Dia 3 (benigno e DoS, tarefa binária) e decide com "
        "limiar fixo de 0,5 sobre P(ataque). Random Forest (bagging), XGBoost (boosting) ou KNN "
        "(distância)."
    ),
    "unsupervised": (
        "Treina com 80% do Dia 2, um dia só de tráfego benigno, sem rótulos (detecção de "
        "novidade). Aprende o tráfego normal e marca como ataque o que foge dele. O limiar é "
        "um percentil dos scores dos outros 20%, ajustável na aba Resultados."
    ),
}


@dataclass(frozen=True)
class SidebarResult:
    """Configuração atual da barra lateral e se o botão "Treinar" foi clicado."""

    config: state.ExperimentConfig
    train_clicked: bool


def render(ctx: state.AppContext) -> SidebarResult:
    """Desenha a barra lateral e devolve a configuração atual.

    Parameters
    ----------
    ctx : AppContext
        Contexto do app: cenários disponíveis, registro de modelos e tamanhos.

    Returns
    -------
    SidebarResult
        Configuração montada a partir dos widgets e se "Treinar" foi clicado.
    """
    sb = st.sidebar
    sb.header("Configuração")
    vector = _unseen_select(ctx)
    with sb:
        use_log1p = param_widget(LOG1P_PARAM, state.LOG1P_KEY)

    sb.divider()
    sup_key, sup_params = _model_section(ctx, "supervised")
    unsup_key, unsup_params = _model_section(ctx, "unsupervised")
    cfg = state.ExperimentConfig(vector, use_log1p, sup_key, sup_params, unsup_key, unsup_params)

    sb.divider()
    experiment = state.current_experiment()
    if experiment is not None and experiment.config != cfg:
        sb.warning(CHANGED_MESSAGE, icon=":material/warning:")
    clicked = sb.button("Treinar", type="primary", width="stretch", icon=":material/play_arrow:",
                        help="Treina os dois modelos com a configuração atual.")
    sb.button("Restaurar padrões", width="stretch", on_click=state.restore_defaults,
              icon=":material/restart_alt:",
              help="Volta ataque não visto, log1p, modelos, hiperparâmetros e limiar "
                   "aos valores padrão. Os resultados já treinados não mudam.")
    _footer(ctx, vector)
    return SidebarResult(cfg, clicked)


def _unseen_select(ctx: state.AppContext) -> str | None:
    """Selectbox do ataque não visto; devolve ``None`` quando é "Nenhum"."""
    settings = ctx.settings
    present = set(ctx.sample[settings.label_col].unique())
    state.ensure_default(state.UNSEEN_KEY, state.NO_UNSEEN)

    def label(v: str) -> str:
        """Nome no selectbox: o vetor e as versões dele no treino e no teste."""
        if v == state.NO_UNSEEN:
            return "Nenhum"
        return f"{v} ({' + '.join(splits.vector_labels(settings, v, present))})"

    choice = st.sidebar.selectbox(
        "Ataque não visto pelo supervisionado", [state.NO_UNSEEN, *state.vectors_available()],
        format_func=label, key=state.UNSEEN_KEY, help=VECTOR_HELP,
    )
    return None if choice == state.NO_UNSEEN else choice


def _model_section(
    ctx: state.AppContext, family: str
) -> tuple[str, tuple[tuple[str, Any], ...]]:
    supervised = family == "supervised"
    key = state.SUP_MODEL_KEY if supervised else state.UNSUP_MODEL_KEY
    state.ensure_default(key, state.DEFAULT_SUP_MODEL if supervised else state.DEFAULT_UNSUP_MODEL)
    model_key = st.sidebar.selectbox(
        "Modelo supervisionado" if supervised else "Modelo não supervisionado",
        [spec.key for spec in models_of(ctx.registry, family)],
        format_func=lambda k: ctx.registry[k].label, key=key, help=FAMILY_HELP[family],
    )
    spec = ctx.registry[model_key]
    st.sidebar.caption(spec.score_help)
    with st.sidebar.expander("Hiperparâmetros"):
        st.caption(spec.description)
        params = model_param_widgets(spec)
    return model_key, tuple(params.items())


def _footer(ctx: state.AppContext, vector: str | None) -> None:
    settings = ctx.settings
    split, arrays = state.get_split(vector)
    n_benign = int((arrays.y_sup == 0).sum())
    st.sidebar.caption(
        f"Semente: {settings.seed}  \n"
        f"Supervisionado: {settings.supervised_day.label}, "
        f"{fmt_int(split.sup_train_idx.size)} fluxos ({fmt_int(n_benign)} benignos)  \n"
        f"Não supervisionado: {settings.unsupervised_day.label}, "
        f"{fmt_int(split.unsup_train_idx.size)} treino + {fmt_int(split.calib_idx.size)} "
        "calibração  \n"
        f"Teste: {settings.test_day.label}, {fmt_int(split.test_idx.size)} fluxos"
    )
