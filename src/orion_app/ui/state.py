"""Estado da interface: chaves do ``session_state``, cache e restauração dos padrões.

Regras do Streamlit seguidas aqui:

* ``st.cache_data`` para dados (subamostra, relatório, curvas) e
  ``st.cache_resource`` para objetos pesados (divisões e modelos treinados,
  com chave = ataque não visto + log1p + modelo + hiperparâmetros).
* Os widgets de configuração são controlados pelo ``session_state`` (valor
  padrão gravado antes de criar o widget, sem ``value=``). Assim os valores
  sobrevivem quando o widget some da tela (ex.: ao trocar de modelo ou de
  aba) e "Restaurar padrões" só precisa apagar as keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from orion_app import (
    config,
    data,
    evaluation,
    models,
    preprocessing,
    simulator,
    splits,
    training,
)
from orion_app.config import FeatureSpec, Settings
from orion_app.models import ModelSpec
from orion_app.plots import ClassStyle, class_styles

# Chaves fixas do session_state.
UNSEEN_KEY = "unseen_vector"
#: Valor do selectbox do ataque não visto que significa "nenhum" (o widget não aceita None).
NO_UNSEEN = "none"
LOG1P_KEY = "prep_use_log1p"
SUP_MODEL_KEY = "sup_model"
UNSUP_MODEL_KEY = "unsup_model"
THRESHOLD_KEY = "threshold_percentile"
PLOT_KEY = "results_plot"
TAB_KEY = "active_tab"
EXPERIMENT_KEY = "experiment"

DEFAULT_SUP_MODEL = "rf"
DEFAULT_UNSUP_MODEL = "iforest"


def param_key(model_key: str, param_name: str) -> str:
    """Key estável do widget de um hiperparâmetro, com prefixo do modelo (``rf_n_estimators``)."""
    return f"{model_key}_{param_name}"


# --------------------------------------------------------------------------
# Contexto (dados e configuração), com cache
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _static() -> tuple[Settings, tuple[FeatureSpec, ...], dict[str, ModelSpec]]:
    settings = config.load_settings()
    features = config.load_features(settings.features_file, settings.identifiers)
    return settings, features, models.build_registry(settings)


@st.cache_data(show_spinner="Carregando a subamostra…")
def load_sample() -> pd.DataFrame:
    """Subamostra versionada em ``data/processed/`` (validada na carga)."""
    settings, features, _ = _static()
    return data.load_sample(settings, features)


@st.cache_data(show_spinner=False)
def load_report() -> dict:
    """Relatório de amostragem (``sample_report.json``)."""
    return data.load_report(_static()[0])


@dataclass(frozen=True)
class AppContext:
    """Tudo o que as abas precisam ler: configuração, registro e dados."""

    settings: Settings
    features: tuple[FeatureSpec, ...]
    registry: dict[str, ModelSpec]
    sample: pd.DataFrame
    styles: dict[str, ClassStyle] = field(repr=False)

    @property
    def feature_names(self) -> list[str]:
        """Nomes das 17 features, na ordem de ``features.yaml``."""
        return [f.name for f in self.features]

    @property
    def heavy_tail_mask(self) -> list[bool]:
        """Uma entrada por feature: ``True`` nas de cauda longa."""
        return [f.heavy_tail for f in self.features]


def load_context() -> AppContext:
    """Carrega (do cache) a configuração, o registro de modelos e a subamostra.

    Raises
    ------
    ValueError
        Se a subamostra não tiver o que a divisão dos dados exige (ex.: o
        Dia 2 ausente ou com ataques).
    """
    settings, features, registry = _static()
    get_split(None)  # valida a divisão uma vez; o resultado fica em cache
    styles = class_styles(settings.attack_vectors, settings.benign_value)
    return AppContext(settings, features, registry, load_sample(), styles)


@st.cache_resource(max_entries=12, show_spinner=False)
def get_split(unseen_vector: str | None) -> tuple[splits.Split, splits.SplitData]:
    """Divisão e matrizes para um ataque não visto (compartilhadas, não modificar)."""
    settings, features, _ = _static()
    sample = load_sample()
    split = splits.make_split(sample, settings, unseen_vector)
    return split, splits.split_arrays(sample, split, [f.name for f in features], settings)


@st.cache_resource(max_entries=20, show_spinner=False)
def train_cached(
    unseen_vector: str | None,
    use_log1p: bool,
    model_key: str,
    params: tuple[tuple[str, Any], ...],
) -> training.ModelRun:
    """Treina um modelo (ou devolve o já treinado com a mesma configuração).

    O não supervisionado não depende do ataque não visto (treina só no Dia 2):
    chame-o com ``unseen_vector=None`` para reaproveitar o cache.
    """
    settings, features, registry = _static()
    _, arrays = get_split(unseen_vector)
    return training.train_model(
        registry[model_key],
        dict(params),
        use_log1p,
        arrays,
        [f.heavy_tail for f in features],
        settings.seed,
    )


@st.cache_data(show_spinner=False)
def vectors_available() -> list[str]:
    """Vetores de ataque do treino do supervisionado (opções do "ataque não visto")."""
    return splits.available_vectors(load_sample(), _static()[0])


@st.cache_data(max_entries=4, show_spinner=False)
def silhouette_cached(use_log1p: bool) -> pd.DataFrame:
    """Curva silhouette × k em 5 000 benignos do treino do não supervisionado (Dia 2)."""
    settings, features, _ = _static()
    benign = get_split(None)[1].X_unsup
    rng = np.random.default_rng(settings.seed)
    n = min(settings.secondary.silhouette_benign, len(benign))
    rows = np.sort(rng.choice(len(benign), size=n, replace=False))
    prep = preprocessing.build_preprocessor([f.heavy_tail for f in features], use_log1p)
    X = prep.fit_transform(benign[rows])
    k_values = range(settings.kmeans.silhouette_k_min, settings.kmeans.silhouette_k_max + 1)
    return evaluation.silhouette_curve(X, k_values, seed=settings.seed)


# --------------------------------------------------------------------------
# Aba Dados: PCA (pré-processamento fixo, independente do experimento)
# --------------------------------------------------------------------------

def _feature_matrix(rows: np.ndarray | None = None) -> np.ndarray:
    names = [f.name for f in _static()[1]]
    sample = load_sample()
    frame = sample if rows is None else sample.iloc[rows]
    return frame[names].to_numpy(dtype=float)


@st.cache_data(show_spinner=False)
def class_order() -> list[str]:
    """Classes da subamostra na ordem dos gráficos (benigno e depois por vetor)."""
    settings = _static()[0]
    return data.ordered_classes(
        load_sample()[settings.label_col].to_numpy(), settings.benign_value,
        settings.attack_vectors,
    )


@st.cache_resource(show_spinner="Ajustando o PCA de visualização…")
def pca_view() -> Pipeline:
    """Pipeline de visualização (log1p + StandardScaler + PCA), ajustado uma vez na subamostra."""
    settings, features, _ = _static()
    pipeline = preprocessing.build_pca_view([f.heavy_tail for f in features], settings.seed)
    return pipeline.fit(_feature_matrix())


@st.cache_data(show_spinner=False)
def pca_explained() -> tuple[float, float]:
    """Variância explicada (%) por PC1 e PC2, para os rótulos dos eixos."""
    variance = evaluation.pca_variance(pca_view())
    return tuple(float(v) for v in variance["Variância explicada (%)"])


@st.cache_data(show_spinner=False)
def pca_points() -> tuple[np.ndarray, np.ndarray]:
    """Coordenadas no plano do PCA e classe de ``pca_points`` fluxos estratificados."""
    settings = _static()[0]
    labels = load_sample()[settings.label_col].to_numpy()
    rows = data.stratified_positions(
        labels, settings.secondary.pca_points, settings.secondary.pca_min_per_class,
        seed=settings.seed,
    )
    return pca_view().transform(_feature_matrix(rows)), labels[rows]


def pca_project(X: np.ndarray) -> np.ndarray:
    """Projeta fluxos (unidades originais) no plano do PCA de visualização."""
    return pca_view().transform(np.atleast_2d(np.asarray(X, dtype=float)))


# --------------------------------------------------------------------------
# Aba Simulador
# --------------------------------------------------------------------------

SIM_REFERENCE_KEY = "sim_reference"
SIM_VALUE_PREFIX = "sim_val_"


@st.cache_data(show_spinner=False)
def reference_table() -> pd.DataFrame:
    """Fluxos de referência (mediana por classe) do teste (Dia 4)."""
    settings, features, _ = _static()
    _, arrays = get_split(None)
    order = data.ordered_classes(arrays.strata_test, settings.benign_value,
                                 settings.attack_vectors)
    return simulator.reference_flows(arrays.X_test, arrays.strata_test,
                                     [f.name for f in features], order)


@st.cache_data(show_spinner=False)
def simulator_grids() -> dict[str, np.ndarray]:
    """Grade de valores de cada slider do simulador (percentis 0,5 a 99,5 da subamostra)."""
    sample = load_sample()
    return {
        f.name: simulator.slider_grid(sample[f.name].to_numpy(dtype=float), f.heavy_tail)
        for f in _static()[1] if f.simulator
    }


# --------------------------------------------------------------------------
# Experimento (configuração e resultado de um clique em "Treinar")
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ExperimentConfig:
    """Configuração que exige retreino (o percentil do limiar não entra aqui)."""

    unseen_vector: str | None
    use_log1p: bool
    sup_key: str
    sup_params: tuple[tuple[str, Any], ...]
    unsup_key: str
    unsup_params: tuple[tuple[str, Any], ...]

    @property
    def preprocessing_label(self) -> str:
        """Descrição curta do pré-processamento deste experimento."""
        return preprocessing.describe(self.use_log1p)


@dataclass(frozen=True)
class Experiment:
    """Resultado guardado no ``session_state`` depois do treino.

    Guarda os scores do teste (dentro de cada ``ModelRun``), o rótulo binário
    e o multiclasse: o slider do limiar recalcula tudo a partir deles.
    """

    config: ExperimentConfig
    split: splits.Split
    y_test: np.ndarray
    strata_test: np.ndarray
    order: list[str]
    supervised: training.ModelRun
    unsupervised: training.ModelRun


def train_experiment(ctx: AppContext, cfg: ExperimentConfig) -> Experiment:
    """Treina os dois modelos da configuração e guarda o experimento.

    Com o K-means, a curva silhouette × k (~10 s na primeira vez) também é
    calculada aqui, para o expander "Escolher k" abrir sem espera.
    """
    split, arrays = get_split(cfg.unseen_vector)
    experiment = Experiment(
        config=cfg,
        split=split,
        y_test=arrays.y_test,
        strata_test=arrays.strata_test,
        order=data.ordered_classes(
            arrays.strata_test, ctx.settings.benign_value, ctx.settings.attack_vectors
        ),
        supervised=train_cached(cfg.unseen_vector, cfg.use_log1p, cfg.sup_key, cfg.sup_params),
        unsupervised=train_cached(None, cfg.use_log1p, cfg.unsup_key, cfg.unsup_params),
    )
    if cfg.unsup_key == "kmeans":
        silhouette_cached(cfg.use_log1p)
    st.session_state[EXPERIMENT_KEY] = experiment
    return experiment


def current_experiment() -> Experiment | None:
    """Último experimento treinado nesta sessão (``None`` antes do primeiro treino)."""
    return st.session_state.get(EXPERIMENT_KEY)


# --------------------------------------------------------------------------
# Widgets persistentes e "Restaurar padrões"
# --------------------------------------------------------------------------

def config_keys(registry: dict[str, ModelSpec]) -> list[str]:
    """Keys dos widgets de configuração (as que "Restaurar padrões" apaga)."""
    keys = [UNSEEN_KEY, LOG1P_KEY, SUP_MODEL_KEY, UNSUP_MODEL_KEY, THRESHOLD_KEY]
    keys += [param_key(spec.key, p.name) for spec in registry.values() for p in spec.params]
    return keys


def persist_widget_state(extra_keys: list[str] | tuple[str, ...] = ()) -> None:
    """Impede que o Streamlit descarte o valor de widgets fora da tela.

    Reatribuir ``st.session_state[k] = st.session_state[k]`` no início de cada
    execução transforma o valor do widget em estado da sessão, que persiste
    mesmo quando o widget não é desenhado (outra aba ou outro modelo).
    """
    registry = _static()[2]
    for key in [*config_keys(registry), PLOT_KEY, *extra_keys]:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    for key in list(st.session_state):
        if isinstance(key, str) and key.startswith("sim_"):
            st.session_state[key] = st.session_state[key]


def restore_defaults() -> None:
    """Callback de "Restaurar padrões": apaga as keys de configuração.

    Roda antes da próxima execução do script (o clique já provoca o rerun), e
    os widgets são recriados com os valores padrão.
    """
    for key in config_keys(_static()[2]):
        st.session_state.pop(key, None)


def ensure_default(key: str, default: Any) -> None:
    """Grava o valor padrão de um widget controlado pelo ``session_state``."""
    if key not in st.session_state:
        st.session_state[key] = default
