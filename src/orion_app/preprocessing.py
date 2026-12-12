"""Pré-processamento sem vazamento: ``log1p`` seletivo, ``StandardScaler`` e ``Pipeline``.

Cada modelo recebe o próprio ``sklearn.pipeline.Pipeline``, ajustado só no
seu treino (Dia 3 no supervisionado, parte de treino do Dia 2 no não
supervisionado). Nenhuma estatística do teste entra no ajuste.

O ``StandardScaler`` é fixo; o ``log1p`` nas features de cauda longa é
opcional, para comparar seu efeito nos modelos de distância (KNN e K-means).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted


def describe(use_log1p: bool) -> str:
    """Descrição curta do pré-processamento, usada nas legendas."""
    return "log1p + StandardScaler" if use_log1p else "StandardScaler (sem log1p)"


class SelectiveLog1p(TransformerMixin, BaseEstimator):
    """Aplica ``log1p`` só nas colunas marcadas, sem mudar a ordem das colunas.

    Parameters
    ----------
    mask : tuple of bool
        ``True`` nas colunas que recebem ``log1p`` (as de cauda longa).

    Notes
    -----
    ``log1p`` só está definido para valores > -1; o ``fit`` exige valores não
    negativos nas colunas marcadas, regra também verificada na carga dos dados.
    """

    def __init__(self, mask: tuple[bool, ...] = ()) -> None:
        self.mask = mask

    def _mask_array(self, n_features: int) -> np.ndarray:
        mask = np.asarray(self.mask, dtype=bool)
        if mask.shape != (n_features,):
            raise ValueError(f"mask tem {mask.size} posições, mas X tem {n_features} colunas.")
        return mask

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> SelectiveLog1p:
        """Valida a entrada; não há parâmetros a aprender."""
        X = check_array(X, dtype=np.float64)
        mask = self._mask_array(X.shape[1])
        if (X[:, mask] < 0).any():
            raise ValueError("log1p exige valores não negativos nas colunas de cauda longa.")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Devolve uma cópia de ``X`` com ``log1p`` nas colunas marcadas."""
        check_is_fitted(self, "n_features_in_")
        X = check_array(X, dtype=np.float64, copy=True)
        mask = self._mask_array(X.shape[1])
        X[:, mask] = np.log1p(X[:, mask])
        return X

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Os nomes não mudam: a transformação é coluna a coluna."""
        if input_features is None:
            return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def _steps(heavy_tail_mask: Sequence[bool], use_log1p: bool) -> list:
    mask = tuple(bool(m) for m in heavy_tail_mask)
    log_step = SelectiveLog1p(mask) if use_log1p and any(mask) else "passthrough"
    return [("log1p", log_step), ("scaler", StandardScaler())]


def build_preprocessor(heavy_tail_mask: Sequence[bool], use_log1p: bool = True) -> Pipeline:
    """Pipeline só de pré-processamento (``log1p`` → ``StandardScaler``).

    Usado onde não há modelo: curva silhouette e PCA.

    Parameters
    ----------
    heavy_tail_mask : sequence of bool
        Uma entrada por feature: ``True`` recebe ``log1p`` (se ligado).
    use_log1p : bool
        Aplica ``log1p`` nas features de cauda longa.
    """
    return Pipeline(_steps(heavy_tail_mask, use_log1p))


def build_pipeline(
    estimator: BaseEstimator, heavy_tail_mask: Sequence[bool], use_log1p: bool = True
) -> Pipeline:
    """Pipeline completo: ``log1p`` → ``StandardScaler`` → modelo.

    Parameters
    ----------
    estimator : BaseEstimator
        Modelo do scikit-learn (ou compatível, como o XGBoost).
    heavy_tail_mask : sequence of bool
        ``True`` nas features com ``heavy_tail: true``, na ordem das colunas.
    use_log1p : bool
        Opção da barra lateral.
    """
    return Pipeline([*_steps(heavy_tail_mask, use_log1p), ("model", estimator)])


def build_pca_view(heavy_tail_mask: Sequence[bool], seed: int) -> Pipeline:
    """Pipeline de visualização: ``log1p`` → ``StandardScaler`` → PCA de 2 componentes.

    É fixo para que o mapa da aba Dados não mude com as opções do experimento.
    Ajustado uma vez na subamostra inteira; não há vazamento a evitar porque
    nada aqui é avaliado contra um teste.

    Parameters
    ----------
    heavy_tail_mask : sequence of bool
        ``True`` nas features com ``heavy_tail: true``.
    seed : int
        Semente do PCA (só importa se o solver for aleatorizado).
    """
    return Pipeline([
        *_steps(heavy_tail_mask, use_log1p=True),
        ("pca", PCA(n_components=2, random_state=seed)),
    ])
