"""Aba Dados: o dataset, a divisão dos dados, a subamostra, as 17 features e o PCA.

Nada aqui depende do experimento da barra lateral: o PCA usa um
pré-processamento fixo (``log1p`` + ``StandardScaler``), para o mapa não mudar
entre experimentos. Os cálculos ficam em ``evaluation``, ``preprocessing`` e
``models``; esta aba só monta a tela.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from orion_app import data
from orion_app.formatting import fmt_int, fmt_pct
from orion_app.ui import figures, state

DOI = "10.1109/ACCESS.2026.3738009"
PCA_FIGURE_WIDTH = 760  # px; o texto ao lado ocupa o restante da linha


def render(ctx: state.AppContext, current: state.ExperimentConfig) -> None:
    """Desenha a aba Dados.

    Parameters
    ----------
    ctx : AppContext
        Contexto do app: configuração, features, registro de modelos e dados.
    current : ExperimentConfig
        Configuração atual da sidebar (não usada: a aba Dados não depende do
        treino).
    """
    report = state.load_report()
    _citation()
    _overview(ctx, report)
    _protocol(ctx)
    _sampling(ctx, report)
    _features(ctx)
    _pca(ctx)


def _citation() -> None:
    """Título e DOI do dataset."""
    st.markdown(
        "**Orion 2026: An IP Flow Dataset for Network Traffic Analysis and DDoS Intrusion "
        f"Detection.** DOI: [{DOI}](https://doi.org/{DOI})."
    )


def _overview(ctx: state.AppContext, report: dict) -> None:
    settings = ctx.settings
    days = report["days"]
    vectors = list(settings.attack_vectors)
    n_classes = int(ctx.sample[settings.label_col].nunique())
    cols = st.columns(4)
    cols[0].metric(
        f"Fluxos originais ({' + '.join(d['label'] for d in days)})",
        fmt_int(sum(d["rows_original"] for d in days)),
        help="Fluxos nos arquivos dos três dias usados do Orion 2026, antes da "
             "subamostragem.",
    )
    cols[1].metric(
        "Fluxos na subamostra", fmt_int(len(ctx.sample)),
        help="Subamostra estratificada gerada por scripts/prepare_data.py e versionada em "
             "data/processed/.",
    )
    cols[2].metric(
        "Classes", n_classes,
        help=f"1 benigna e {n_classes - 1} de ataque: {len(vectors)} vetores "
             f"({', '.join(vectors)}), cada um em versão DoS e DDoS.",
    )
    cols[3].metric(
        "Features", len(ctx.features),
        help="As 17 da seleção não supervisionada do artigo (de 93 para 17), fixas. Não há "
             "seleção de features na interface.",
    )


def _protocol(ctx: state.AppContext) -> None:
    """Papel de cada dia, por abordagem, e por que a divisão não vaza."""
    s = ctx.settings
    split, arrays = state.get_split(None)
    unsup, sup, test = s.unsupervised_day, s.supervised_day, s.test_day
    calib_pct = round(100 * s.protocol.calibration_size)
    train_pct = 100 - calib_pct
    attack_pct = 100 * float(arrays.y_test.mean())
    n_heavy = sum(ctx.heavy_tail_mask)
    st.subheader("Divisão dos dados")
    table = pd.DataFrame(
        [
            (unsup.label, unsup.description,
             f"Treino ({train_pct}%) e calibração do limiar ({calib_pct}%) do não supervisionado",
             f"{fmt_int(split.unsup_train_idx.size)} + {fmt_int(split.calib_idx.size)}"),
            (sup.label, f"Benigno + {sup.description}", "Treino do supervisionado",
             fmt_int(split.sup_train_idx.size)),
            (test.label, f"Benigno + {test.description}", "Teste dos dois modelos",
             fmt_int(split.test_idx.size)),
        ],
        columns=["Dia", "Conteúdo", "Uso", "Fluxos"],
    )
    st.table(table, hide_index=True)
    st.markdown(
        f"- **Sem vazamento.** Cada dia é uma captura separada, e o teste ({test.label}) vem "
        "depois dos dias de treino. log1p, StandardScaler, modelo e limiar são ajustados só no "
        f"treino de cada abordagem; nada do {test.label} entra no ajuste.\n"
        f"- **Pré-processamento.** StandardScaler fixo e log1p opcional nas {n_heavy} features "
        "de cauda longa. O log1p não altera as árvores, mas muda o KNN e o K-means.\n"
        f"- **Não supervisionado ({unsup.label}).** Aprende o tráfego normal de um dia sem "
        "ataques, sem usar rótulos, como um detector de anomalias instalado depois de um "
        f"período limpo. Os fluxos são sorteados em {train_pct}% de treino e {calib_pct}% de "
        f"calibração, não em ordem cronológica. A intensidade do tráfego "
        "varia ao longo do dia, e o sorteio põe todos os períodos nas duas partes.\n"
        "- **Limiar.** O percentil escolhido na aba Resultados é tirado dos scores da "
        "calibração, que o modelo não viu no ajuste. Com os scores do próprio treino, o limiar "
        "subestimaria os alarmes falsos.\n"
        f"- **Supervisionado ({sup.label}).** Vê os mesmos vetores do teste, mas na versão DoS "
        f"(um atacante); o {test.label} mede a generalização para DDoS (quatro atacantes). A "
        f"opção **Ataque não visto** retira um vetor do {sup.label} e mantém a versão DDoS no "
        "teste; o não supervisionado não muda, porque nunca vê ataques.\n"
        f"- **Ao interpretar.** O {test.label} tem {fmt_pct(attack_pct, 0)} de "
        "ataques, o que favorece a precisão; FPR e recall não dependem dessa proporção."
    )


def _sampling(ctx: state.AppContext, report: dict) -> None:
    sample = ctx.settings.sample
    st.subheader("Subamostragem")
    st.caption(
        f"Estratificada por dia e classe, com teto de {fmt_int(sample.max_per_day)} fluxos por "
        f"dia, piso de {fmt_int(sample.min_per_class)} por classe (ou todos, se a classe tiver "
        f"menos) e o restante proporcional às classes. Semente {ctx.settings.seed}."
    )
    table = data.report_table(report)
    original = table["Original"].to_numpy(dtype=float)
    table["Na subamostra (%)"] = np.divide(
        100.0 * table["Subamostra"].to_numpy(dtype=float), original,
        out=np.zeros_like(original), where=original > 0,
    )
    left, right = st.columns([3, 2], gap="large")
    left.dataframe(
        table.style.format({
            "Original": fmt_int, "Subamostra": fmt_int,
            "Na subamostra (%)": lambda v: fmt_pct(v, 2),
        }),
        hide_index=True, width="stretch", height="content",
    )
    with right:
        for day in report["days"]:
            st.markdown(_day_notes(day))
        for sentinel in ctx.settings.sentinels:
            st.caption(
                f"Por que trocar {fmt_int(sentinel.value)} por {fmt_int(sentinel.replacement)} "
                f"em `{sentinel.column}`? {sentinel.reason}"
            )


def _day_notes(day: dict) -> str:
    replaced = "".join(
        f"\n- {fmt_int(n)} valores sentinela em `{column}` substituídos"
        for column, n in day.get("sentinels_replaced", {}).items()
    )
    return (
        f"**{day['label']}** · {day['description']}\n"
        f"- {fmt_int(day['rows_original'])} fluxos originais"
        f"{replaced}\n"
        f"- {fmt_int(day['inf_values'])} valores infinitos; "
        f"{fmt_int(day['rows_dropped_nan'])} linhas descartadas por NaN\n"
        f"- {fmt_int(day['rows_sampled'])} fluxos na subamostra"
    )


def _features(ctx: state.AppContext) -> None:
    st.subheader("As 17 features")
    st.caption(
        "São os representantes, fixos, da seleção não supervisionada do artigo, feita só nos dias "
        "benignos (filtro de variância e agrupamento pela correlação de Spearman, de 93 para "
        "17 features). Cada uma é o medoide do seu grupo. As de cauda longa recebem log1p "
        "quando a opção está ligada."
    )
    table = pd.DataFrame({
        "Feature": [f.name for f in ctx.features],
        "Descrição": [f.description for f in ctx.features],
        "Cauda longa (log1p)": ["sim" if f.heavy_tail else "não" for f in ctx.features],
    })
    # st.dataframe, e não st.table: o st.table limita cada célula a ~400 px e
    # quebra as descrições longas mesmo com espaço sobrando.
    st.dataframe(
        table, hide_index=True, width="content", height="content",
        column_config={
            "Feature": st.column_config.TextColumn(width=150),
            "Descrição": st.column_config.TextColumn(width=495),
            "Cauda longa (log1p)": st.column_config.TextColumn(width=140),
        },
    )


def _pca(ctx: state.AppContext) -> None:
    secondary = ctx.settings.secondary
    coords, labels = state.pca_points()
    explained = state.pca_explained()
    order = tuple(c for c in state.class_order() if c in set(labels))
    styles = figures.styles_tuple(ctx.styles)
    title = "PCA 2D da subamostra"

    st.subheader("PCA 2D")
    # Container horizontal, e não colunas de proporção fixa: o texto começa logo após a
    # figura (largura própria), com o mesmo espaçamento da subamostragem em qualquer tela.
    row = st.container(horizontal=True, gap="large")
    with row:
        st.image(figures.pca_png(coords, labels, order, styles, explained, title),
                 width=PCA_FIGURE_WIDTH)
    with row.container(width="stretch"):
        st.markdown(
            f"O pipeline é fixo e independente da barra lateral (**log1p** nas features de "
            f"cauda longa → **StandardScaler** → **PCA** de 2 componentes). É ajustado uma vez "
            f"nos {fmt_int(len(ctx.sample))} fluxos da subamostra (três dias)."
        )
        st.markdown(
            f"O gráfico mostra {fmt_int(len(labels))} fluxos estratificados, com mínimo de "
            f"{fmt_int(secondary.pca_min_per_class)} por classe (ou todos, se a classe tiver "
            f"menos). PC1 e PC2 explicam juntos **{fmt_pct(sum(explained))}** da variância."
        )
