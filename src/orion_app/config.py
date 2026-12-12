"""Carga e validação dos arquivos de configuração (YAML) em dataclasses.

``config/settings.yaml`` guarda caminhos, colunas, semente e amostragem;
``config/features.yaml`` guarda as 17 features fixas e seus metadados.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"

#: Número fixo de features do app (seleção não supervisionada do artigo).
N_FEATURES = 17
#: Faixa de features marcadas para o Simulador.
SIMULATOR_RANGE = (4, 6)
#: Faixa do slider de k do K-means.
K_RANGE = (2, 20)


class ConfigError(ValueError):
    """Configuração inválida, com mensagem legível para o usuário."""


@dataclass(frozen=True)
class FeatureSpec:
    """Uma feature de ``features.yaml``.

    Attributes
    ----------
    name : str
        Nome exato da coluna no dataset.
    description : str
        Descrição curta em português.
    simulator : bool
        Se vira slider na aba Simulador.
    heavy_tail : bool
        Se recebe ``log1p`` quando a opção estiver ligada.
    """

    name: str
    description: str
    simulator: bool
    heavy_tail: bool


@dataclass(frozen=True)
class DaySpec:
    """Um dia de captura e os nomes de arquivo bruto aceitos para ele."""

    name: str
    label: str
    description: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class SentinelSpec:
    """Valor sentinela de uma coluna, trocado antes da amostragem."""

    column: str
    value: float
    replacement: float
    reason: str


@dataclass(frozen=True)
class SampleSpec:
    """Parâmetros da subamostra principal."""

    max_per_day: int
    min_per_class: int


@dataclass(frozen=True)
class SecondarySpec:
    """Tamanhos das subamostras secundárias (gráficos e modelos caros)."""

    raincloud_points_per_class: int
    raincloud_density_per_class: int
    pca_points: int
    pca_min_per_class: int
    silhouette_benign: int
    knn_max_train: int


@dataclass(frozen=True)
class KMeansSpec:
    """k padrão do K-means e faixa de k da curva silhouette."""

    default_k: int | None
    silhouette_k_min: int
    silhouette_k_max: int


@dataclass(frozen=True)
class ProtocolSpec:
    """Papel de cada dia na divisão dos dados e fração de calibração."""

    unsupervised_day: str
    supervised_day: str
    test_day: str
    calibration_size: float


@dataclass(frozen=True)
class Settings:
    """Conteúdo validado de ``settings.yaml``, com caminhos absolutos."""

    seed: int
    raw_dir: Path
    sample_file: Path
    report_file: Path
    features_file: Path
    days: tuple[DaySpec, ...]
    label_col: str
    benign_value: str
    day_col: str
    identifiers: tuple[str, ...]
    sentinels: tuple[SentinelSpec, ...]
    attack_vectors: dict[str, tuple[str, ...]]
    sample: SampleSpec
    secondary: SecondarySpec
    protocol: ProtocolSpec
    kmeans: KMeansSpec

    def day(self, name: str) -> DaySpec:
        """Dia pelo nome (``day2``, ``day3``...)."""
        return next(d for d in self.days if d.name == name)

    @property
    def unsupervised_day(self) -> DaySpec:
        """Dia só benigno: treino e calibração do limiar do não supervisionado."""
        return self.day(self.protocol.unsupervised_day)

    @property
    def supervised_day(self) -> DaySpec:
        """Dia de treino do supervisionado (benigno e ataques)."""
        return self.day(self.protocol.supervised_day)

    @property
    def test_day(self) -> DaySpec:
        """Dia de teste dos dois modelos."""
        return self.day(self.protocol.test_day)


def _read_yaml(path: Path) -> Any:
    if not path.exists():
        raise ConfigError(f"Arquivo de configuração não encontrado: {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    """Lê e valida ``settings.yaml``.

    Parameters
    ----------
    path : Path
        Caminho do arquivo. Caminhos relativos dentro dele são resolvidos
        a partir da raiz do repositório (a pasta acima de ``config/``).

    Returns
    -------
    Settings
        Configuração validada.

    Raises
    ------
    ConfigError
        Se faltar alguma chave ou algum valor estiver fora do esperado.
    """
    raw = _read_yaml(path)
    root = path.resolve().parent.parent
    try:
        paths, cols, km = raw["paths"], raw["columns"], raw["kmeans"]
        settings = Settings(
            seed=int(raw["seed"]),
            raw_dir=_resolve(root, paths["raw_dir"]),
            sample_file=_resolve(root, paths["sample_file"]),
            report_file=_resolve(root, paths["report_file"]),
            features_file=_resolve(root, paths["features_file"]),
            days=tuple(
                DaySpec(d["name"], d["label"], d.get("description", ""), tuple(d["files"]))
                for d in raw["days"]
            ),
            label_col=cols["label"],
            benign_value=cols["benign_value"],
            day_col=cols["day"],
            identifiers=tuple(cols.get("identifiers", [])),
            sentinels=tuple(
                SentinelSpec(s["column"], float(s["value"]), float(s["replacement"]), s["reason"])
                for s in raw.get("sentinels") or []
            ),
            attack_vectors={
                str(k): tuple(v) for k, v in (raw.get("attack_vectors") or {}).items()
            },
            sample=SampleSpec(**raw["sample"]),
            secondary=SecondarySpec(**raw["secondary"]),
            protocol=ProtocolSpec(
                unsupervised_day=str(raw["protocol"]["unsupervised_day"]),
                supervised_day=str(raw["protocol"]["supervised_day"]),
                test_day=str(raw["protocol"]["test_day"]),
                calibration_size=float(raw["protocol"]["calibration_size"]),
            ),
            kmeans=KMeansSpec(
                default_k=None if km["default_k"] is None else int(km["default_k"]),
                silhouette_k_min=int(km["silhouette_k_min"]),
                silhouette_k_max=int(km["silhouette_k_max"]),
            ),
        )
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"{path.name}: chave ausente ou inválida ({exc}).") from exc
    _validate_settings(settings)
    return settings


def _validate_settings(s: Settings) -> None:
    names = [d.name for d in s.days]
    if len(names) != len(set(names)):
        raise ConfigError("days: nomes de dia repetidos.")
    roles = (s.protocol.unsupervised_day, s.protocol.supervised_day, s.protocol.test_day)
    if any(r not in names for r in roles):
        raise ConfigError("protocol: cada papel deve apontar para um dia listado em days.")
    if len(set(roles)) != 3:
        raise ConfigError("protocol: os três papéis devem usar dias diferentes.")
    if not 0 < s.protocol.calibration_size < 1:
        raise ConfigError("protocol.calibration_size deve ficar entre 0 e 1.")
    if s.sample.max_per_day <= 0 or s.sample.min_per_class < 0:
        raise ConfigError("sample.max_per_day deve ser positivo e sample.min_per_class >= 0.")
    labels = [lbl for group in s.attack_vectors.values() for lbl in group]
    if len(labels) != len(set(labels)):
        raise ConfigError("attack_vectors: um rótulo aparece em mais de um vetor.")
    if s.benign_value in labels:
        raise ConfigError("attack_vectors não pode conter o rótulo benigno.")
    k = s.kmeans.default_k
    if k is not None and not K_RANGE[0] <= k <= K_RANGE[1]:
        raise ConfigError(f"kmeans.default_k deve ficar entre {K_RANGE[0]} e {K_RANGE[1]}.")


def load_features(path: Path, identifiers: tuple[str, ...] = ()) -> tuple[FeatureSpec, ...]:
    """Lê ``features.yaml`` e valida a lista.

    Parameters
    ----------
    path : Path
        Caminho de ``features.yaml``.
    identifiers : tuple of str
        Colunas que nunca podem ser features (IP, porta, timestamp, ID).

    Returns
    -------
    tuple of FeatureSpec
        As 17 features, na ordem do arquivo (a ordem das colunas no modelo).
    """
    raw = _read_yaml(path)
    if not isinstance(raw, list):
        raise ConfigError(f"{path.name} deve ser uma lista de features.")
    try:
        specs = tuple(
            FeatureSpec(
                name=str(item["name"]),
                description=str(item["description"]),
                simulator=bool(item.get("simulator", False)),
                heavy_tail=bool(item.get("heavy_tail", False)),
            )
            for item in raw
        )
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"{path.name}: entrada sem campo obrigatório ({exc}).") from exc
    validate_feature_specs(specs, identifiers)
    return specs


def validate_feature_specs(specs: tuple[FeatureSpec, ...], identifiers: tuple[str, ...]) -> None:
    """Confere quantidade, nomes únicos, ausência de identificadores e o Simulador.

    Raises
    ------
    ConfigError
        Se alguma regra for violada.
    """
    names = [f.name for f in specs]
    if len(names) != N_FEATURES:
        raise ConfigError(f"features.yaml deve ter {N_FEATURES} features, tem {len(names)}.")
    if len(set(names)) != len(names):
        raise ConfigError("features.yaml tem nomes repetidos.")
    ids = [n for n in names if is_identifier(n, identifiers)]
    if ids:
        raise ConfigError(f"Identificadores não podem ser features: {', '.join(ids)}.")
    n_sim = sum(f.simulator for f in specs)
    if not SIMULATOR_RANGE[0] <= n_sim <= SIMULATOR_RANGE[1]:
        raise ConfigError(
            f"Marque de {SIMULATOR_RANGE[0]} a {SIMULATOR_RANGE[1]} features com "
            f"simulator: true (há {n_sim})."
        )


_IDENTIFIER_PATTERN = re.compile(r"(^|_)(ip|port|id|timestamp)($|_)", re.IGNORECASE)


def is_identifier(name: str, identifiers: tuple[str, ...] = ()) -> bool:
    """Diz se uma coluna é identificador (IP, porta, timestamp ou ID de fluxo).

    Usa a lista explícita de ``settings.yaml`` e, como reforço, o padrão do
    nome (``src_ip``, ``dst_port``, ``flw_id``, ``timestamp``...).
    """
    lowered = {i.lower() for i in identifiers}
    return name.lower() in lowered or bool(_IDENTIFIER_PATTERN.search(name))


def write_default_k(k: int, path: Path = SETTINGS_PATH) -> None:
    """Grava ``kmeans.default_k`` em ``settings.yaml`` preservando os comentários.

    Parameters
    ----------
    k : int
        Novo k padrão.
    path : Path
        Arquivo a alterar.
    """
    if not K_RANGE[0] <= k <= K_RANGE[1]:
        raise ConfigError(f"k = {k} fora da faixa {K_RANGE}.")
    text = path.read_text(encoding="utf-8")
    new_text, n = re.subn(r"(?m)^(\s+default_k:[ \t]*)[^\s#]+", rf"\g<1>{k}", text, count=1)
    if n != 1:
        raise ConfigError(f"Linha 'default_k:' não encontrada em {path.name}.")
    path.write_text(new_text, encoding="utf-8")
