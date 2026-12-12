"""Formatação de números no padrão brasileiro (vírgula decimal, ponto de milhar)."""

from __future__ import annotations

import math


def fmt_int(n: float) -> str:
    """Inteiro com ponto de milhar: ``84000`` → ``"84.000"``."""
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_float(x: float, digits: int = 3) -> str:
    """Número com ``digits`` casas e vírgula decimal (``"-"`` para NaN)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_pct(x: float, digits: int = 1) -> str:
    """Percentual já em escala 0–100: ``98.73`` → ``"98,7%"``."""
    return f"{fmt_float(x, digits)}%"


def fmt_general(x: float, digits: int = 4) -> str:
    """Formato compacto (``%g``) com vírgula decimal, para limiares brutos."""
    return f"{x:.{digits}g}".replace(".", ",")


def fmt_seconds(seconds: float) -> str:
    """Duração curta: ``2.345`` → ``"2,3 s"``."""
    return f"{fmt_float(seconds, 1)} s"


def fmt_number(x: float) -> str:
    """Valor de feature legível: milhar com ponto, decimais curtos com vírgula."""
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return fmt_int(x)
    return fmt_general(x, 3 if abs(x) < 1 else 4)
