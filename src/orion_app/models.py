"""Registro de modelos: cada modelo é descrito uma vez, por um :class:`ModelSpec`.

A sidebar gera os widgets a partir dos :class:`ParamSpec`, o treino usa
``build`` e ``score`` e a aba Resultados usa ``summarize``. Adicionar um modelo é
adicionar um ``ModelSpec`` em :func:`build_registry`; nada mais muda.

Faixas, padrões e justificativas ficam só aqui. As exceções vêm de
``settings.yaml``: o k padrão do K-means (curva silhouette) e o teto de
treino do KNN.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from orion_app.config import Settings

Family = Literal["supervised", "unsupervised"]
Widget = Literal["slider", "select_slider", "selectbox", "checkbox"]


@dataclass(frozen=True)
class ParamSpec:
    """Um hiperparâmetro exposto na interface.

    Attributes
    ----------
    name : str
        Nome do argumento (também sufixo da key do widget).
    label : str
        Rótulo em português.
    widget : {"slider", "select_slider", "selectbox", "checkbox"}
        Tipo de widget do Streamlit.
    default : Any
        Valor padrão justificado em ``help``.
    help : str
        O que o parâmetro faz, o efeito de aumentar ou diminuir e por que o
        padrão foi escolhido (vira o tooltip).
    min_value, max_value, step : int or float, optional
        Faixa dos sliders.
    options : tuple, optional
        Opções de selectbox e select_slider.
    disabled_by : str, optional
        Nome do checkbox que, ligado, desativa este parâmetro.
    disabled_label : str
        Como o valor aparece nos resumos quando desativado.
    """

    name: str
    label: str
    widget: Widget
    default: Any
    help: str
    min_value: int | float | None = None
    max_value: int | float | None = None
    step: int | float | None = None
    options: tuple | None = None
    disabled_by: str | None = None
    disabled_label: str = ""

@dataclass(frozen=True)
class BuildContext:
    """Informações do treino que alguns modelos usam ao serem construídos."""

    seed: int
    n_neg: int = 0  # fluxos benignos no conjunto de ajuste
    n_pos: int = 0  # fluxos de ataque no conjunto de ajuste


@dataclass(frozen=True)
class ModelSpec:
    """Descrição completa de um modelo.

    Attributes
    ----------
    key : str
        Identificador curto (``rf``, ``xgb``, ``knn``, ``iforest``, ``kmeans``).
    label : str
        Nome na interface.
    family : {"supervised", "unsupervised"}
        Supervisionado (treina com benigno e ataque) ou não supervisionado
        (treina só com benignos, detecção de novidade).
    params : tuple of ParamSpec
        Hiperparâmetros expostos.
    build : callable
        ``build(params, context) -> estimador``. Casos especiais ficam aqui
        (``max_depth`` sem limite vira ``None``; ``scale_pos_weight`` vem do
        treino).
    score : callable
        ``score(pipeline, X) -> array``: P(ataque) no supervisionado e score
        de anomalia (maior = mais anômalo) no não supervisionado.
    description : str
        Como o modelo funciona e por que foi escolhido (barra lateral, em
        "Hiperparâmetros").
    score_label : str
        Nome do score nos gráficos.
    score_help : str
        Como o score é calculado (barra lateral, abaixo da escolha do modelo).
    max_train_rows : int, optional
        Teto de fluxos de treino (subamostra estratificada); ``None`` = todos.
    native_importance : bool
        Se há importância nativa das features (expander na aba Resultados).
    """

    key: str
    label: str
    family: Family
    params: tuple[ParamSpec, ...]
    build: Callable[[dict, BuildContext], BaseEstimator]
    score: Callable[[Pipeline, np.ndarray], np.ndarray]
    description: str
    score_label: str
    score_help: str
    max_train_rows: int | None = None
    native_importance: bool = False

    def defaults(self) -> dict[str, Any]:
        """Valores padrão de todos os hiperparâmetros."""
        return {p.name: p.default for p in self.params}

    def summarize(self, params: dict[str, Any]) -> str:
        """Resumo curto dos hiperparâmetros (legendas e histórico)."""
        controllers = {p.disabled_by for p in self.params if p.disabled_by}
        parts = []
        for p in self.params:
            if p.name in controllers:
                continue
            value = params.get(p.name, p.default)
            if p.disabled_by and params.get(p.disabled_by):
                value = p.disabled_label
            parts.append(f"{p.name}={_fmt(value)}")
        return " · ".join(parts)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _thousands(n: int) -> str:
    """Inteiro com ponto como separador de milhar (padrão brasileiro)."""
    return f"{n:,}".replace(",", ".")


# --------------------------------------------------------------------------
# Funções de score
# --------------------------------------------------------------------------

def proba_attack(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """P(ataque): coluna da classe 1 em ``predict_proba``."""
    classes = list(pipeline.classes_)
    proba = pipeline.predict_proba(X)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def isolation_score(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Score de anomalia do Isolation Forest: ``-score_samples`` (maior = mais anômalo)."""
    return -pipeline.score_samples(X)


def centroid_distance(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Distância euclidiana ao centróide mais próximo, no espaço escalonado."""
    return pipeline.transform(X).min(axis=1)


# --------------------------------------------------------------------------
# Construtores
# --------------------------------------------------------------------------

def _build_rf(p: dict, ctx: BuildContext) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(p["n_estimators"]),
        max_depth=None if p["max_depth_unlimited"] else int(p["max_depth"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        max_features=None if p["max_features"] == "todas" else p["max_features"],
        class_weight=None if p["class_weight"] == "nenhum" else p["class_weight"],
        n_jobs=-1,
        random_state=ctx.seed,
    )


def _build_xgb(p: dict, ctx: BuildContext) -> XGBClassifier:
    balance = p["balance_classes"] and ctx.n_pos > 0 and ctx.n_neg > 0
    return XGBClassifier(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]),
        learning_rate=float(p["learning_rate"]),
        subsample=float(p["subsample"]),
        colsample_bytree=float(p["colsample_bytree"]),
        scale_pos_weight=ctx.n_neg / ctx.n_pos if balance else 1.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=ctx.seed,
    )


def _build_knn(p: dict, ctx: BuildContext) -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=int(p["n_neighbors"]), weights=p["weights"], metric=p["metric"], n_jobs=-1
    )


def _build_iforest(p: dict, ctx: BuildContext) -> IsolationForest:
    return IsolationForest(
        n_estimators=int(p["n_estimators"]),
        max_samples=int(p["max_samples"]),
        max_features=float(p["max_features"]),
        n_jobs=-1,
        random_state=ctx.seed,
    )


def _build_kmeans(p: dict, ctx: BuildContext) -> KMeans:
    return KMeans(
        n_clusters=int(p["n_clusters"]),
        n_init=int(p["n_init"]),
        init=p["init"],
        random_state=ctx.seed,
    )


# --------------------------------------------------------------------------
# Hiperparâmetros
# --------------------------------------------------------------------------

RF_PARAMS = (
    ParamSpec(
        "n_estimators", "Número de árvores", "slider", 200,
        "Quantas árvores a floresta combina. Mais árvores reduzem a variância das previsões, "
        "mas aumentam o tempo de treino; menos árvores deixam o resultado mais instável. "
        "Padrão 200. O ganho estabiliza com algumas centenas de árvores, e 200 equilibra "
        "estabilidade e tempo.",
        min_value=50, max_value=500, step=50,
    ),
    ParamSpec(
        "max_depth_unlimited", "Sem limite de profundidade", "checkbox", False,
        "Deixa cada árvore crescer até as folhas ficarem puras. Aumenta o risco de "
        "sobreajuste e o tempo de treino. Padrão desligado (profundidade limitada).",
    ),
    ParamSpec(
        "max_depth", "Profundidade máxima", "slider", 20,
        "Número máximo de divisões da raiz até uma folha. Mais profundidade captura "
        "interações mais complexas, mas sobreajusta e demora mais; menos profundidade "
        "simplifica o modelo. Padrão 20, como salvaguarda de tempo e de sobreajuste. "
        "Nestes dados as árvores param antes de 20 níveis, então na prática ele não limita.",
        min_value=2, max_value=40, step=1,
        disabled_by="max_depth_unlimited", disabled_label="sem limite",
    ),
    ParamSpec(
        "min_samples_leaf", "Mínimo de fluxos por folha", "slider", 1,
        "Menor número de fluxos aceito numa folha. Valores maiores suavizam a fronteira de "
        "decisão e reduzem o sobreajuste; 1 permite folhas com um único fluxo. "
        "Padrão 1, o valor padrão do scikit-learn.",
        min_value=1, max_value=50, step=1,
    ),
    ParamSpec(
        "max_features", "Features por divisão", "selectbox", "sqrt",
        "Quantas features cada divisão sorteia, entre sqrt, log2 (com 17 features, ambas dão "
        "4) e todas. Menos features descorrelacionam as árvores e reduzem a variância; todas "
        "deixam as árvores parecidas. Padrão sqrt, a recomendação usual para classificação.",
        options=("sqrt", "log2", "todas"),
    ),
    ParamSpec(
        "class_weight", "Peso das classes", "selectbox", "balanced",
        "balanced pondera cada classe pelo inverso da sua frequência no treino; nenhum trata "
        "todos os fluxos igualmente. Padrão balanced, que compensa o desbalanceamento entre "
        "benigno e ataque.",
        options=("nenhum", "balanced"),
    ),
)

XGB_PARAMS = (
    ParamSpec(
        "n_estimators", "Número de árvores", "slider", 200,
        "Rodadas de boosting. Cada árvore corrige os erros das anteriores. Mais árvores "
        "ajustam melhor o treino e podem sobreajustar; menos podem subajustar. Padrão 200, "
        "que combina com a taxa de aprendizado padrão sem estourar o tempo.",
        min_value=50, max_value=500, step=50,
    ),
    ParamSpec(
        "max_depth", "Profundidade máxima", "slider", 6,
        "Profundidade de cada árvore. Mais profundidade captura interações mais complexas e "
        "sobreajusta mais; menos gera árvores mais simples. Padrão 6, o valor padrão da "
        "biblioteca.",
        min_value=2, max_value=12, step=1,
    ),
    ParamSpec(
        "learning_rate", "Taxa de aprendizado", "select_slider", 0.1,
        "Peso de cada nova árvore na soma. Valores menores aprendem devagar e precisam de "
        "mais árvores, mas generalizam melhor; maiores convergem rápido e sobreajustam mais. "
        "Padrão 0,1, valor usual para algumas centenas de árvores.",
        options=(0.01, 0.03, 0.05, 0.1, 0.2, 0.3),
    ),
    ParamSpec(
        "subsample", "Fração de fluxos por árvore", "slider", 0.8,
        "Fração dos fluxos de treino sorteada para cada árvore. Menos de 1 adiciona "
        "aleatoriedade e reduz a variância; valores baixos demais perdem informação. "
        "Padrão 0,8. Amostrar linhas reduz a variância.",
        min_value=0.5, max_value=1.0, step=0.05,
    ),
    ParamSpec(
        "colsample_bytree", "Fração de features por árvore", "slider", 0.8,
        "Fração das features sorteada para cada árvore. Menos de 1 reduz a variância e a "
        "dependência de poucas features. Padrão 0,8. Amostrar colunas reduz a variância.",
        min_value=0.5, max_value=1.0, step=0.05,
    ),
    ParamSpec(
        "balance_classes", "Balancear classes", "checkbox", True,
        "Define scale_pos_weight = benignos / ataques do treino, para as duas classes "
        "pesarem igual na perda. Desligado, a classe majoritária domina. Padrão ligado.",
    ),
)

KNN_PARAMS = (
    ParamSpec(
        "n_neighbors", "Número de vizinhos (k)", "slider", 5,
        "Quantos vizinhos votam na classe de um fluxo. Poucos vizinhos seguem o ruído "
        "(fronteira irregular); muitos suavizam a fronteira e podem apagar padrões pequenos. "
        "Padrão 5, o do scikit-learn. Por ser ímpar, evita empate.",
        min_value=1, max_value=50, step=1,
    ),
    ParamSpec(
        "weights", "Peso dos vizinhos", "selectbox", "distance",
        "Com uniform, todos os vizinhos votam igual. Com distance, o voto é proporcional ao "
        "inverso da distância. Padrão distance, para os vizinhos mais próximos pesarem mais "
        "perto da fronteira.",
        options=("uniform", "distance"),
    ),
    ParamSpec(
        "metric", "Distância", "selectbox", "euclidean",
        "Como medir a distância entre fluxos. euclidean é a usual; manhattan soma as "
        "diferenças absolutas e é mais robusta a outliers. Padrão euclidean.",
        options=("euclidean", "manhattan"),
    ),
)

IFOREST_PARAMS = (
    ParamSpec(
        "n_estimators", "Número de árvores", "slider", 100,
        "Árvores de isolamento cuja média dá o score. Mais árvores estabilizam o score, com "
        "mais tempo; menos deixam o score ruidoso. Padrão 100, o valor do artigo original "
        "(Liu, Ting e Zhou, 2008), em que os comprimentos de caminho convergem por volta de "
        "100 árvores.",
        min_value=50, max_value=500, step=50,
    ),
    ParamSpec(
        "max_samples", "Fluxos por árvore", "selectbox", 256,
        "Tamanho da subamostra usada em cada árvore. Subamostras pequenas isolam anomalias "
        "com mais facilidade; grandes descrevem melhor o tráfego normal, com mais custo. "
        "Padrão 256, o valor do artigo original. Subamostras pequenas reduzem os efeitos de "
        "swamping e masking.",
        options=(128, 256, 512, 1024, 2048),
    ),
    ParamSpec(
        "max_features", "Fração de features por árvore", "slider", 1.0,
        "Fração das features sorteada para cada árvore. Menos de 1 aumenta a diversidade "
        "entre as árvores; 1 usa todas. Padrão 1,0, com todas as features em cada árvore.",
        min_value=0.5, max_value=1.0, step=0.1,
    ),
)


def kmeans_params(default_k: int) -> tuple[ParamSpec, ...]:
    """Hiperparâmetros do K-means (o k padrão vem de ``settings.yaml``)."""
    return (
        ParamSpec(
            "n_clusters", "Número de grupos (k)", "slider", default_k,
            "Quantos grupos descrevem o tráfego benigno. Mais grupos acompanham melhor os "
            "padrões benignos (distâncias menores), mas podem cobrir também ataques "
            "parecidos; menos grupos dão um modelo mais grosseiro. "
            f"Padrão {default_k}, o k de maior silhouette nos benignos de treino do Dia 2 "
            "(com log1p). Veja o expander \"Escolher k\".",
            min_value=2, max_value=20, step=1,
        ),
        ParamSpec(
            "n_init", "Inicializações", "slider", 10,
            "Quantas vezes o K-means recomeça com centróides diferentes; fica a solução de "
            "menor inércia. Mais inicializações evitam mínimos locais ruins, com mais tempo. "
            "Padrão 10.",
            min_value=1, max_value=20, step=1,
        ),
        ParamSpec(
            "init", "Inicialização", "selectbox", "k-means++",
            "Como escolher os centróides iniciais. k-means++ espalha os centróides e converge "
            "melhor; random sorteia fluxos ao acaso. Padrão k-means++.",
            options=("k-means++", "random"),
        ),
    )


#: Percentil dos scores benignos da calibração que vira limiar dos não supervisionados.
THRESHOLD_PARAM = ParamSpec(
    "threshold_percentile", "Percentil do limiar", "slider", 99.0,
    "Limiar = percentil p dos scores dos benignos de calibração (20% do Dia 2, fora do "
    "treino); fluxos com score acima viram ataque. Aumentar p reduz alarmes falsos e também "
    "o recall; diminuir faz o contrário. A FPR esperada fica perto de (100 − p)%. Padrão 99, "
    "com cerca de 1% de alarmes falsos, nível aceitável num IDS. Mudar o limiar não retreina o "
    "modelo.",
    min_value=90.0, max_value=99.9, step=0.1,
)

#: Única opção de pré-processamento da sidebar (o StandardScaler é fixo).
LOG1P_PARAM = ParamSpec(
    "use_log1p", "log1p nas features de cauda longa", "checkbox", True,
    "Aplica log(1 + x) nas 11 features de cauda longa (tempos, bytes e taxas) antes do "
    "StandardScaler. Comprime valores extremos, que sem ele dominam as distâncias. Por isso "
    "muda bastante o KNN e o K-means, enquanto as árvores (Random Forest, XGBoost) não "
    "mudam. Padrão ligado.",
)

# --------------------------------------------------------------------------
# Registro
# --------------------------------------------------------------------------

def build_registry(settings: Settings) -> dict[str, ModelSpec]:
    """Cria o registro de modelos.

    Parameters
    ----------
    settings : Settings
        Fornece o k padrão do K-means e o teto de treino do KNN.

    Returns
    -------
    dict of str to ModelSpec
        Modelos por ``key``: supervisionados primeiro, na ordem da interface.
    """
    default_k = settings.kmeans.default_k or 2
    specs = (
        ModelSpec(
            key="rf", label="Random Forest", family="supervised", params=RF_PARAMS,
            build=_build_rf, score=proba_attack, score_label="P(ataque)",
            score_help=(
                "**Score = P(ataque).** É a média, entre as árvores, da proporção de ataques na "
                "folha onde o fluxo cai. Acima de 0,5, é marcado como ataque."
            ),
            native_importance=True,
            description=(
                "Ensemble por bagging, em que muitas árvores treinadas em amostras diferentes "
                "votam. "
                "É insensível à escala e fornece a importância das features."
            ),
        ),
        ModelSpec(
            key="xgb", label="XGBoost", family="supervised", params=XGB_PARAMS,
            build=_build_xgb, score=proba_attack, score_label="P(ataque)",
            score_help=(
                "**Score = P(ataque).** As árvores somam correções ao log-odds de ataque, e a "
                "sigmoide converte a soma em probabilidade. Acima de 0,5, é marcado como ataque."
            ),
            native_importance=True,
            description=(
                "Ensemble por boosting, em que cada árvore corrige os erros das anteriores."
            ),
        ),
        ModelSpec(
            key="knn", label="KNN", family="supervised", params=KNN_PARAMS,
            build=_build_knn, score=proba_attack, score_label="P(ataque)",
            score_help=(
                "**Score = P(ataque).** É a fração de ataques entre os k vizinhos de treino mais "
                "próximos, com peso maior para os mais próximos (weights = distance). Acima de "
                "0,5, é marcado como ataque."
            ),
            max_train_rows=settings.secondary.knn_max_train,
            description=(
                "Classifica pelo voto dos vizinhos mais próximos. Por depender de distâncias, "
                "mostra o efeito do log1p e contrasta com os modelos de árvore. "
                f"Treina com até {_thousands(settings.secondary.knn_max_train)} fluxos."
            ),
        ),
        ModelSpec(
            key="iforest", label="Isolation Forest", family="unsupervised",
            params=IFOREST_PARAMS, build=_build_iforest, score=isolation_score,
            score_label="Score de anomalia (−score_samples)",
            score_help=(
                "**Score de anomalia = 2^(−E[h(x)] / c(ψ)).** E[h(x)] é a média de cortes "
                "aleatórios até isolar o fluxo, e c(ψ) normaliza esse valor. Fluxos raros se "
                "isolam rápido e ficam perto de 1; os normais, perto de 0,5 ou abaixo. Acima do "
                "limiar, é marcado como ataque."
            ),
            description=(
                "Isola anomalias com partições aleatórias. Fluxos raros são isolados em "
                "poucos cortes."
            ),
        ),
        ModelSpec(
            key="kmeans", label="K-means", family="unsupervised",
            params=kmeans_params(default_k), build=_build_kmeans, score=centroid_distance,
            score_label="Distância ao centróide mais próximo",
            score_help=(
                "**Score de anomalia = distância ao centróide mais próximo.** Os k centróides "
                "resumem o tráfego benigno de treino; quanto mais longe de todos, maior o score. "
                "Acima do limiar, é marcado como ataque."
            ),
            description=(
                "Modela o tráfego benigno como grupos. A distância ao centróide mais próximo "
                "vira o score de anomalia. Fluxos longe de todos os grupos benignos são "
                "suspeitos."
            ),
        ),
    )
    return {spec.key: spec for spec in specs}


def models_of(registry: dict[str, ModelSpec], family: Family) -> list[ModelSpec]:
    """Modelos de uma família, na ordem do registro."""
    return [spec for spec in registry.values() if spec.family == family]
