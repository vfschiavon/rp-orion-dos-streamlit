"""Subamostra do Orion 2026: geração, carga, validação e subamostras secundárias.

A subamostra principal é gerada uma vez por ``scripts/prepare_data.py`` e
versionada em ``data/processed/``; o app só a carrega.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from orion_app.config import N_FEATURES, FeatureSpec, SentinelSpec, Settings, is_identifier


class DataValidationError(ValueError):
    """Dados incompatíveis com a configuração, com mensagem legível."""


# --------------------------------------------------------------------------
# Leitura e limpeza dos dados brutos
# --------------------------------------------------------------------------

def find_day_file(raw_dir: Path, candidates: Sequence[str]) -> Path:
    """Devolve o primeiro arquivo de ``candidates`` que existe em ``raw_dir``.

    Raises
    ------
    FileNotFoundError
        Se nenhum dos arquivos existir.
    """
    for name in candidates:
        path = raw_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Nenhum arquivo encontrado em {raw_dir} entre: {', '.join(candidates)}."
    )


def read_raw_day(path: Path, feature_names: Sequence[str], label_col: str) -> pd.DataFrame:
    """Lê um dia bruto (Parquet ou CSV, opcionalmente compactado) só com as colunas úteis.

    Parameters
    ----------
    path : Path
        Arquivo ``.parquet``, ``.csv`` ou ``.csv.zst``/``.csv.gz``.
    feature_names : sequence of str
        As 17 features.
    label_col : str
        Coluna do rótulo multiclasse.

    Returns
    -------
    pandas.DataFrame
        Features em ``float32`` e rótulo como texto.
    """
    columns = [*feature_names, label_col]
    name = path.name.lower()
    if name.endswith(".parquet"):
        df = pd.read_parquet(path, columns=columns)
    elif ".csv" in name:
        df = pd.read_csv(path, usecols=columns, dtype=dict.fromkeys(feature_names, "float32"))
    else:
        raise ValueError(f"Formato não suportado: {path.name} (use Parquet ou CSV).")
    df[label_col] = df[label_col].astype(str)
    return df[columns]


def clean_day(
    df: pd.DataFrame, feature_names: Sequence[str], sentinels: Sequence[SentinelSpec]
) -> tuple[pd.DataFrame, dict]:
    """Troca sentinelas, converte infinitos em NaN e descarta linhas com NaN.

    Parameters
    ----------
    df : pandas.DataFrame
        Dados brutos de um dia.
    feature_names : sequence of str
        As 17 features; só elas entram na checagem de NaN.
    sentinels : sequence of SentinelSpec
        Valores sentinela a substituir (ex.: ``flw_pkts_s = -1``).

    Returns
    -------
    tuple of (pandas.DataFrame, dict)
        Dados limpos e um resumo com as contagens de cada etapa.
    """
    df = df.copy()
    replaced: dict[str, int] = {}
    for s in sentinels:
        if s.column in df.columns:
            mask = df[s.column] == s.value
            replaced[s.column] = int(mask.sum())
            df.loc[mask, s.column] = s.replacement
    values = df[list(feature_names)].to_numpy(dtype=np.float32, copy=True)
    inf_mask = np.isinf(values)
    n_inf = int(inf_mask.sum())
    values[inf_mask] = np.nan
    nan_rows = np.isnan(values).any(axis=1)
    df[list(feature_names)] = values
    info = {
        "sentinels_replaced": replaced,
        "inf_values": n_inf,
        "rows_dropped_nan": int(nan_rows.sum()),
    }
    return df.loc[~nan_rows].reset_index(drop=True), info


# --------------------------------------------------------------------------
# Alocação estratificada
# --------------------------------------------------------------------------

def allocate_per_class(
    counts: Mapping[str, int], max_total: int, min_per_class: int
) -> dict[str, int]:
    """Calcula quantos fluxos sortear de cada classe.

    Se o total cabe no teto, usa todos. Senão, a alocação é proporcional ao
    tamanho original de cada classe, com piso de ``min_per_class`` (ou a
    classe inteira, se ela for menor que o piso). O orçamento que sobra
    depois dos pisos é reescalado entre as demais classes, de modo que a soma
    dê exatamente ``max_total``.

    Parameters
    ----------
    counts : mapping of str to int
        Tamanho de cada classe.
    max_total : int
        Teto da soma.
    min_per_class : int
        Piso por classe.

    Returns
    -------
    dict of str to int
        Quantidade por classe, na ordem de ``counts``.

    Raises
    ------
    ValueError
        Se os pisos, somados, passarem do teto.
    """
    counts = {c: int(n) for c, n in counts.items() if n > 0}
    if sum(counts.values()) <= max_total:
        return dict(counts)
    floors = {c: min(n, min_per_class) for c, n in counts.items()}
    if sum(floors.values()) > max_total:
        raise ValueError("Os pisos por classe somam mais que o teto: reduza min_per_class.")

    fixed: dict[str, int] = {}
    free = set(counts)
    while True:
        budget = max_total - sum(fixed.values())
        free_total = sum(counts[c] for c in free)
        shares = {c: budget * counts[c] / free_total for c in free}
        below = {c for c in free if shares[c] < floors[c]}
        if not below:
            break
        fixed.update({c: floors[c] for c in below})
        free -= below
    allocation = fixed | _round_preserving_sum(shares, budget)
    return {c: allocation[c] for c in counts}


def _round_preserving_sum(shares: Mapping[str, float], total: int) -> dict[str, int]:
    """Arredonda para inteiros sem mudar a soma (maiores restos, desempate por nome)."""
    rounded = {c: int(np.floor(v)) for c, v in shares.items()}
    remainder = total - sum(rounded.values())
    for c in sorted(shares, key=lambda c: (rounded[c] - shares[c], c))[:remainder]:
        rounded[c] += 1
    return rounded


def sample_by_allocation(
    df: pd.DataFrame, label_col: str, allocation: Mapping[str, int], rng: np.random.Generator
) -> pd.DataFrame:
    """Sorteia, sem reposição, ``allocation[c]`` linhas de cada classe ``c``.

    As classes são percorridas em ordem alfabética e as linhas mantêm a ordem
    original dentro da classe, para que a mesma semente dê o mesmo resultado.
    O índice original é preservado.

    Parameters
    ----------
    df : pandas.DataFrame
        Fluxos de um dia.
    label_col : str
        Coluna do rótulo multiclasse.
    allocation : mapping of str to int
        Quantas linhas sortear de cada classe (ver :func:`allocate_per_class`).
    rng : numpy.random.Generator
        Gerador com a semente do projeto.
    """
    positions = df.groupby(label_col, sort=True, observed=True).indices
    chosen = []
    for cls in sorted(allocation):
        pos = positions.get(cls, np.array([], dtype=int))
        n = min(int(allocation[cls]), len(pos))
        if n < len(pos):
            pos = np.sort(rng.choice(pos, size=n, replace=False))
        chosen.append(pos)
    return df.iloc[np.concatenate(chosen)] if chosen else df.iloc[[]]


# --------------------------------------------------------------------------
# Subamostra principal
# --------------------------------------------------------------------------

def build_sample(
    settings: Settings, features: Sequence[FeatureSpec], raw_dir: Path | None = None
) -> tuple[pd.DataFrame, dict]:
    """Gera a subamostra estratificada por dia e classe.

    Parameters
    ----------
    settings : Settings
        Configuração (dias, colunas, teto, piso e semente).
    features : sequence of FeatureSpec
        As 17 features.
    raw_dir : Path, optional
        Pasta dos arquivos brutos; por padrão, ``settings.raw_dir``.

    Returns
    -------
    tuple of (pandas.DataFrame, dict)
        Subamostra (17 features + rótulo + dia) e relatório de amostragem.
    """
    raw_dir = raw_dir or settings.raw_dir
    names = [f.name for f in features]
    label, day_col = settings.label_col, settings.day_col
    rng = np.random.default_rng(settings.seed)
    parts, days_report = [], []
    for day in settings.days:
        path = find_day_file(raw_dir, day.files)
        raw = read_raw_day(path, names, label)
        validate_features(raw, features, settings.identifiers)
        original = raw[label].value_counts()
        clean, info = clean_day(raw, names, settings.sentinels)
        del raw
        valid = clean[label].value_counts()
        allocation = allocate_per_class(
            valid.to_dict(), settings.sample.max_per_day, settings.sample.min_per_class
        )
        sampled = sample_by_allocation(clean, label, allocation, rng).copy()
        sampled[day_col] = day.name
        parts.append(sampled)
        days_report.append({
            "name": day.name,
            "label": day.label,
            "description": day.description,
            "source_file": path.name,
            "rows_original": int(original.sum()),
            **info,
            "rows_sampled": len(sampled),
            "classes": [
                {
                    "class": cls,
                    "original": int(original.get(cls, 0)),
                    "sampled": int(allocation.get(cls, 0)),
                }
                for cls in sorted(original.index, key=lambda c: (c != settings.benign_value, c))
            ],
        })
    sample = pd.concat(parts, ignore_index=True)[[*names, label, day_col]]
    validate_heavy_tail(sample, features)
    report = {
        "seed": settings.seed,
        "max_per_day": settings.sample.max_per_day,
        "min_per_class": settings.sample.min_per_class,
        "label_column": label,
        "features": names,
        "sentinels": [
            {"column": s.column, "value": s.value, "replacement": s.replacement, "reason": s.reason}
            for s in settings.sentinels
        ],
        "days": days_report,
    }
    return sample, report


def save_sample(sample: pd.DataFrame, report: dict, settings: Settings) -> None:
    """Grava a subamostra (Parquet zstd) e o relatório (JSON)."""
    settings.sample_file.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(settings.sample_file, compression="zstd", index=False)
    settings.report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_sample(settings: Settings, features: Sequence[FeatureSpec]) -> pd.DataFrame:
    """Carrega e valida a subamostra versionada em ``data/processed/``.

    Raises
    ------
    FileNotFoundError
        Se o arquivo não existir.
    DataValidationError
        Se as colunas não baterem com a configuração.
    """
    if not settings.sample_file.exists():
        raise FileNotFoundError(
            f"Subamostra não encontrada em {settings.sample_file}. "
            "Rode: python scripts/prepare_data.py"
        )
    df = pd.read_parquet(settings.sample_file)
    for col in (settings.label_col, settings.day_col):
        if col not in df.columns:
            raise DataValidationError(f"Coluna '{col}' ausente na subamostra.")
        df[col] = df[col].astype(str)
    validate_features(df, features, settings.identifiers)
    validate_heavy_tail(df, features)
    validate_attack_vectors(df[settings.label_col], settings.attack_vectors, settings.benign_value)
    return df


def load_report(settings: Settings) -> dict:
    """Lê o relatório de amostragem (``sample_report.json``)."""
    return json.loads(settings.report_file.read_text(encoding="utf-8"))


def report_table(report: dict) -> pd.DataFrame:
    """Tabela de contagens por dia e classe (original e subamostra)."""
    rows = [
        {
            "Dia": day["label"],
            "Classe": c["class"],
            "Original": c["original"],
            "Subamostra": c["sampled"],
        }
        for day in report["days"]
        for c in day["classes"]
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Validação
# --------------------------------------------------------------------------

def validate_features(
    df: pd.DataFrame, features: Sequence[FeatureSpec], identifiers: Sequence[str] = ()
) -> None:
    """Confere se as 17 features existem, são numéricas e não são identificadores.

    Raises
    ------
    DataValidationError
        Com a lista das colunas problemáticas.
    """
    names = [f.name for f in features]
    if len(names) != N_FEATURES:
        raise DataValidationError(f"Esperadas {N_FEATURES} features, recebidas {len(names)}.")
    ids = [n for n in names if is_identifier(n, tuple(identifiers))]
    if ids:
        raise DataValidationError(f"Identificadores não podem ser features: {', '.join(ids)}.")
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise DataValidationError(f"Colunas ausentes nos dados: {', '.join(missing)}.")
    non_numeric = [
        n for n in names
        if not pd.api.types.is_numeric_dtype(df[n]) or pd.api.types.is_bool_dtype(df[n])
    ]
    if non_numeric:
        raise DataValidationError(f"Colunas não numéricas: {', '.join(non_numeric)}.")


def validate_heavy_tail(df: pd.DataFrame, features: Sequence[FeatureSpec]) -> None:
    """Confere se as features com ``heavy_tail: true`` são não negativas (exigência do log1p)."""
    negative = [f.name for f in features if f.heavy_tail and (df[f.name] < 0).any()]
    if negative:
        raise DataValidationError(
            "log1p exige valores não negativos; há negativos em: " + ", ".join(negative)
            + ". Marque heavy_tail: false ou trate o valor em settings.yaml (sentinels)."
        )


def ordered_classes(
    labels: Sequence[str] | np.ndarray,
    benign_value: str,
    attack_vectors: Mapping[str, Sequence[str]],
) -> list[str]:
    """Classes presentes, em ordem fixa: benigno, depois por vetor (ex.: DoS SYN, DDoS SYN).

    Usada em tabelas e gráficos, para que cada classe tenha sempre a mesma
    posição (e a mesma cor).

    Parameters
    ----------
    labels : sequence of str or numpy.ndarray
        Rótulos multiclasse; só as classes presentes entram na lista.
    benign_value : str
        Rótulo do tráfego benigno (fica em primeiro).
    attack_vectors : mapping of str to sequence of str
        Vetores de ataque e seus rótulos, na ordem de ``settings.yaml``.
    """
    present = set(np.asarray(labels).tolist())
    order = [benign_value] if benign_value in present else []
    order += [lbl for group in attack_vectors.values() for lbl in group if lbl in present]
    return order + sorted(present - set(order))


def validate_attack_vectors(
    labels: pd.Series, attack_vectors: Mapping[str, Sequence[str]], benign_value: str
) -> None:
    """Confere se todo rótulo de ataque presente nos dados pertence a um vetor."""
    known = {lbl for group in attack_vectors.values() for lbl in group}
    present = set(labels.unique()) - {benign_value}
    unknown = sorted(present - known)
    if unknown:
        raise DataValidationError(
            "Rótulos de ataque sem vetor em settings.yaml (attack_vectors): " + ", ".join(unknown)
        )


# --------------------------------------------------------------------------
# Subamostras secundárias
# --------------------------------------------------------------------------

def stratified_subsample(
    df: pd.DataFrame, label_col: str, n_total: int, min_per_class: int = 0, seed: int = 28
) -> pd.DataFrame:
    """Subamostra estratificada com teto total e piso por classe.

    Usa a mesma regra de alocação da subamostra principal. O índice original
    é preservado.

    Parameters
    ----------
    df : pandas.DataFrame
        Fluxos a subamostrar.
    label_col : str
        Coluna usada na estratificação.
    n_total : int
        Teto de linhas; se ``df`` for menor, devolve tudo.
    min_per_class : int
        Piso por classe (todas as linhas, se a classe tiver menos).
    seed : int
        Semente do sorteio.
    """
    allocation = allocate_per_class(df[label_col].value_counts().to_dict(), n_total, min_per_class)
    return sample_by_allocation(df, label_col, allocation, np.random.default_rng(seed))


def stratified_positions(
    labels: Sequence[str] | np.ndarray, n_total: int, min_per_class: int = 0, seed: int = 28
) -> np.ndarray:
    """Posições de uma subamostra estratificada de um vetor de rótulos.

    Versão de :func:`stratified_subsample` para arrays, usada por exemplo para
    limitar o treino do KNN a ``knn_max_train`` fluxos.

    Parameters
    ----------
    labels : sequence of str or numpy.ndarray
        Rótulos usados na estratificação.
    n_total : int
        Teto de posições; se houver menos rótulos, devolve todas.
    min_per_class : int
        Piso por classe (todas, se a classe tiver menos).
    seed : int
        Semente do sorteio.

    Returns
    -------
    numpy.ndarray
        Posições sorteadas, em ordem crescente.
    """
    frame = pd.DataFrame({"label": np.asarray(labels)})
    return np.sort(stratified_subsample(frame, "label", n_total, min_per_class, seed).index)
