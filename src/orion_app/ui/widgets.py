"""Gera widgets do Streamlit a partir dos :class:`~orion_app.models.ParamSpec`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from orion_app.models import ModelSpec, ParamSpec
from orion_app.ui.state import ensure_default, param_key


def param_widget(
    spec: ParamSpec,
    key: str,
    *,
    container: Any = st,
    disabled: bool = False,
    default: Any = None,
    format_func: Callable[[Any], str] = str,
) -> Any:
    """Desenha o widget de um parâmetro e devolve o valor atual.

    O valor padrão (``spec.default`` ou ``default``) é gravado no
    ``session_state`` antes de o widget existir; o tooltip vem de ``spec.help``.
    """
    ensure_default(key, spec.default if default is None else default)
    common = {"label": spec.label, "key": key, "help": spec.help, "disabled": disabled}
    if spec.widget == "slider":
        is_float = isinstance(spec.step, float)
        return container.slider(
            min_value=spec.min_value, max_value=spec.max_value, step=spec.step,
            format="%.2f" if is_float and spec.step < 0.1 else ("%.1f" if is_float else None),
            **common,
        )
    if spec.widget == "select_slider":
        return container.select_slider(options=spec.options, format_func=format_func, **common)
    if spec.widget == "selectbox":
        return container.selectbox(options=spec.options, format_func=format_func, **common)
    if spec.widget == "checkbox":
        return container.checkbox(**common)
    raise ValueError(f"Widget desconhecido: {spec.widget}")


def model_param_widgets(spec: ModelSpec, container: Any = st) -> dict[str, Any]:
    """Widgets de todos os hiperparâmetros de um modelo (keys com prefixo do modelo).

    Um parâmetro com ``disabled_by`` fica desativado enquanto o checkbox
    correspondente estiver ligado (ex.: profundidade "Sem limite" no RF).
    """
    values: dict[str, Any] = {}
    for p in spec.params:
        disabled = bool(p.disabled_by and values.get(p.disabled_by))
        values[p.name] = param_widget(
            p, param_key(spec.key, p.name), container=container, disabled=disabled
        )
    return values
