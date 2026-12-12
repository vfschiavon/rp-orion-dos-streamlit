"""Detecção de ataques DoS em fluxos de rede - Orion 2026.

Ponto de entrada do app: ``streamlit run app.py``. Configura a página,
desenha a barra lateral, treina sob demanda e mostra as três abas.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from orion_app.ui import sidebar, state, tab_data, tab_results, tab_simulator

TITLE = "Detecção de ataques DoS em fluxos de rede - Orion 2026"
TABS = (
    ("Dados", tab_data.render),
    ("Resultados", tab_results.render),
    ("Simulador", tab_simulator.render),
)


def main() -> None:
    """Monta a página."""
    st.set_page_config(page_title="Detecção de DoS - Orion 2026",
                       layout="wide")
    st.title(TITLE)
    try:
        ctx = state.load_context()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Não foi possível carregar os dados: {exc}", icon=":material/error:")
        st.stop()

    state.persist_widget_state()
    side = sidebar.render(ctx)
    if side.train_clicked:
        with st.spinner("Treinando os dois modelos…", show_time=True):
            state.train_experiment(ctx, side.config)
        st.session_state[state.TAB_KEY] = "Resultados"
        st.rerun()

    tabs = st.tabs([name for name, _ in TABS], key=state.TAB_KEY, on_change="rerun")
    for tab, (_, render) in zip(tabs, TABS, strict=True):
        if tab.open:
            with tab:
                render(ctx, side.config)


main()
