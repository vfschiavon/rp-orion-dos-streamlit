"""Gera a subamostra do Orion 2026 usada pelo app e o k padrão do K-means.

A subamostra já vem versionada em ``data/processed/``: este script só é
necessário para regenerá-la (por exemplo, depois de mudar o teto ou o piso
em ``config/settings.yaml``). Ele precisa dos arquivos brutos em
``data/raw/`` (veja o README).

Etapas
------
1. Lê os três dias (2, 3 e 4), troca sentinelas, descarta linhas com
   NaN/infinito e sorteia a subamostra estratificada por dia e classe
   (semente fixa).
2. Grava ``orion_sample.parquet`` e ``sample_report.json``.
3. Calcula a curva silhouette × k do K-means em 5 000 fluxos da parte de
   treino do Dia 2 (``log1p`` + StandardScaler) e grava o k de maior
   silhouette em ``settings.yaml`` (``kmeans.default_k``).

Uso
---
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw-dir /caminho/dos/arquivos
    python scripts/prepare_data.py --only-k
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from orion_app import config, data, evaluation, preprocessing, splits


def choose_default_k(
    sample: pd.DataFrame, settings: config.Settings, features: tuple[config.FeatureSpec, ...]
) -> tuple[int, pd.DataFrame]:
    """Curva silhouette × k nos fluxos de treino do não supervisionado (Dia 2).

    Returns
    -------
    tuple of (int, pandas.DataFrame)
        k de maior silhouette e a curva completa.
    """
    names = [f.name for f in features]
    split = splits.make_split(sample, settings)
    benign = sample.iloc[split.unsup_train_idx]
    benign = benign.sample(
        n=min(settings.secondary.silhouette_benign, len(benign)), random_state=settings.seed
    )
    prep = preprocessing.build_preprocessor([f.heavy_tail for f in features], use_log1p=True)
    X = prep.fit_transform(benign[names].to_numpy())
    k_values = range(settings.kmeans.silhouette_k_min, settings.kmeans.silhouette_k_max + 1)
    curve = evaluation.silhouette_curve(X, k_values, seed=settings.seed)
    return evaluation.best_k(curve), curve


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada da linha de comando."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=None, help="pasta dos arquivos brutos")
    parser.add_argument(
        "--only-k", action="store_true", help="não regera a subamostra; só recalcula o k padrão"
    )
    args = parser.parse_args(argv)

    settings = config.load_settings()
    features = config.load_features(settings.features_file, settings.identifiers)

    if not args.only_k:
        start = time.perf_counter()
        sample, report = data.build_sample(settings, features, raw_dir=args.raw_dir)
        data.save_sample(sample, report, settings)
        print(f"Subamostra: {len(sample):,} fluxos em {time.perf_counter() - start:.1f} s")
        print(f"  {settings.sample_file.relative_to(ROOT)}")
        print(f"  {settings.report_file.relative_to(ROOT)}\n")
        for day in report["days"]:
            print(
                f"{day['label']} ({day['source_file']}): {day['rows_original']:,} fluxos, "
                f"{day['rows_dropped_nan']:,} descartados por NaN/infinito, "
                f"sentinelas trocadas: {day['sentinels_replaced']}"
            )
        print("\n" + data.report_table(report).to_string(index=False) + "\n")

    sample = data.load_sample(settings, features)
    k, curve = choose_default_k(sample, settings, features)
    config.write_default_k(k)
    day = settings.unsupervised_day.label
    print(f"Curva silhouette × k (treino do não supervisionado, {day}):")
    print(curve.round(4).to_string(index=False))
    print(f"\nk padrão do K-means = {k} (gravado em config/settings.yaml)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
