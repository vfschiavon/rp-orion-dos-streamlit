"""Divisão dos dados: um dia para cada papel, sem vazamento.

As divisões são posições (``iloc``) na subamostra. O papel de cada dia vem de
``protocol`` em ``settings.yaml``:

* **Não supervisionado** (Dia 2, só benigno): os fluxos do dia são sorteados
  (não em ordem cronológica) em treino (80%) e calibração do limiar (20%).
  O modelo não usa rótulos: aprende o tráfego de um dia sem ataques.
* **Supervisionado** (Dia 3, benigno + DoS 1-1): o dia inteiro é o treino. A
  opção "ataque não visto" retira um vetor (ex.: DoS SYN) desse treino.
* **Teste** (Dia 4, benigno + DDoS N-1): o dia inteiro, o mesmo para os dois
  modelos. Mantém o vetor excluído (DDoS SYN), para medir a detecção dele.

Cada dia é uma captura separada, e os dias de treino são anteriores ao de
teste. Todos os modelos resolvem a tarefa binária benigno (0) × ataque (1); o
rótulo multiclasse serve para visualizar e medir por classe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from orion_app.config import Settings


@dataclass(frozen=True)
class Split:
    """Posições de cada papel na subamostra.

    Attributes
    ----------
    sup_train_idx : numpy.ndarray
        Treino do supervisionado (Dia 3, sem o vetor excluído).
    unsup_train_idx, calib_idx : numpy.ndarray
        Treino e calibração do limiar do não supervisionado (Dia 2).
    test_idx : numpy.ndarray
        Teste dos dois modelos (Dia 4 inteiro).
    unseen_vector : str or None
        Vetor retirado do treino do supervisionado.
    unseen_labels : tuple of str
        Rótulos multiclasse desse vetor na subamostra (ex.: ``DoS SYN`` e
        ``DDoS SYN``); no teste, só a versão do Dia 4 aparece.
    """

    sup_train_idx: np.ndarray
    unsup_train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    unseen_vector: str | None = None
    unseen_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitData:
    """Matrizes de uma divisão, prontas para os modelos.

    ``y_*`` é o rótulo binário (1 = ataque) e ``strata_*`` o multiclasse. O
    não supervisionado não recebe rótulos: só as matrizes do Dia 2.
    """

    X_sup: np.ndarray
    y_sup: np.ndarray
    strata_sup: np.ndarray
    X_unsup: np.ndarray
    X_calib: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    strata_test: np.ndarray


def binary_target(labels: pd.Series | np.ndarray, benign_value: str) -> np.ndarray:
    """Rótulo binário: 0 para benigno e 1 para qualquer ataque."""
    return (np.asarray(labels) != benign_value).astype(np.int8)


def calibration_split(
    positions: np.ndarray, calibration_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sorteia os fluxos do dia não supervisionado em treino e calibração.

    O sorteio (e não a ordem cronológica) põe todos os períodos do dia, com
    suas diferentes intensidades de tráfego, nas duas partes.

    Parameters
    ----------
    positions : numpy.ndarray
        Posições dos fluxos do dia.
    calibration_size : float
        Fração reservada para a calibração (0,20 por padrão).
    seed : int
        Semente do sorteio.

    Returns
    -------
    tuple of numpy.ndarray
        Posições de treino e de calibração, ordenadas.
    """
    train, calib = train_test_split(positions, test_size=calibration_size, random_state=seed,
                                    shuffle=True)
    return np.sort(train), np.sort(calib)


def protocol_problems(df: pd.DataFrame, settings: Settings) -> list[str]:
    """Verifica se a subamostra tem o que cada papel exige.

    Returns
    -------
    list of str
        Problemas encontrados (vazia se a divisão é possível): o dia do não
        supervisionado precisa ser só benigno; os dias do supervisionado e
        do teste precisam ter benignos e ataques.
    """
    problems = []
    days, labels = df[settings.day_col], df[settings.label_col]
    benign = labels == settings.benign_value
    unsup = settings.unsupervised_day
    if not (days == unsup.name).any():
        problems.append(f"{unsup.label} não tem fluxos na subamostra")
    elif not benign[days == unsup.name].all():
        problems.append(f"{unsup.label} deveria ter só tráfego benigno")
    for day in (settings.supervised_day, settings.test_day):
        in_day = days == day.name
        if not in_day.any():
            problems.append(f"{day.label} não tem fluxos na subamostra")
            continue
        if not benign[in_day].any():
            problems.append(f"{day.label} não tem tráfego benigno")
        if benign[in_day].all():
            problems.append(f"{day.label} não tem ataques")
    return problems


def vector_labels(settings: Settings, vector: str, present: set[str] | None = None) -> tuple:
    """Rótulos multiclasse de um vetor de ataque (só os presentes, se informado)."""
    labels = settings.attack_vectors[vector]
    return tuple(lbl for lbl in labels if present is None or lbl in present)


def available_vectors(df: pd.DataFrame, settings: Settings) -> list[str]:
    """Vetores de ataque presentes no treino do supervisionado (opções do "ataque não visto")."""
    in_day = df[settings.day_col] == settings.supervised_day.name
    present = set(df.loc[in_day, settings.label_col].unique())
    return [v for v in settings.attack_vectors if vector_labels(settings, v, present)]


def make_split(df: pd.DataFrame, settings: Settings, unseen_vector: str | None = None) -> Split:
    """Monta a divisão dos dados.

    Parameters
    ----------
    df : pandas.DataFrame
        Subamostra carregada.
    settings : Settings
        Configuração (papel de cada dia, fração de calibração e semente).
    unseen_vector : str, optional
        Vetor retirado do treino do supervisionado; ``None`` mantém todos.

    Raises
    ------
    ValueError
        Subamostra sem o que algum papel exige, ou vetor desconhecido ou
        ausente do treino do supervisionado.
    """
    problems = protocol_problems(df, settings)
    if problems:
        raise ValueError("Divisão dos dados impossível: " + "; ".join(problems) + ".")
    days, labels = np.asarray(df[settings.day_col]), df[settings.label_col]
    sup = np.flatnonzero(days == settings.supervised_day.name)
    unseen: tuple[str, ...] = ()
    if unseen_vector is not None:
        if unseen_vector not in settings.attack_vectors:
            raise ValueError(f"Vetor de ataque desconhecido: {unseen_vector}")
        if unseen_vector not in available_vectors(df, settings):
            raise ValueError(f"O vetor {unseen_vector} não tem fluxos no treino do "
                             "supervisionado.")
        unseen = vector_labels(settings, unseen_vector, set(labels.unique()))
        sup = sup[~np.isin(np.asarray(labels)[sup], unseen)]
    unsup, calib = calibration_split(
        np.flatnonzero(days == settings.unsupervised_day.name),
        settings.protocol.calibration_size, settings.seed,
    )
    test = np.flatnonzero(days == settings.test_day.name)
    return Split(sup, unsup, calib, test, unseen_vector, unseen)


def split_arrays(
    df: pd.DataFrame, split: Split, feature_names: list[str], settings: Settings
) -> SplitData:
    """Extrai as matrizes de cada papel.

    Parameters
    ----------
    df : pandas.DataFrame
        Subamostra carregada.
    split : Split
        Posições de cada papel.
    feature_names : list of str
        As 17 features, na ordem das colunas das matrizes.
    settings : Settings
        Nomes das colunas de rótulo e o valor benigno.
    """
    X = df[feature_names].to_numpy(dtype=np.float64)
    strata = df[settings.label_col].to_numpy(dtype=object)
    y = binary_target(strata, settings.benign_value)
    sup, te = split.sup_train_idx, split.test_idx
    return SplitData(
        X[sup], y[sup], strata[sup], X[split.unsup_train_idx], X[split.calib_idx],
        X[te], y[te], strata[te],
    )
