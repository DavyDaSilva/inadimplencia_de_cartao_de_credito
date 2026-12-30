"""Carrega, limpa e prepara as variáveis da base UCI de inadimplência."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_default.xls"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)

TARGET = "DEFAULT"
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]


def download_data(path: Path = RAW_DATA_PATH) -> Path:
    """Baixa a base bruta quando ela ainda não existe no computador.

    Se o endereço direto não estiver disponível, usa o pacote ``ucimlrepo`` (base 350).
    O resultado é salvo como CSV na mesma pasta prevista para o arquivo XLS.
    """
    path = Path(path)
    if path.exists() or path.with_suffix(".csv").exists():
        return path if path.exists() else path.with_suffix(".csv")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request

        urllib.request.urlretrieve(DATA_URL, path)
        return path
    except Exception as exc:  # falha na rede ou no endereço -> alternativa
        print(f"Falha no download direto ({exc}); tentando ucimlrepo.")
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=350)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def load_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega e prepara a base de dados bruta.

    - O arquivo XLS da UCI tem uma primeira linha espúria (X1..X23); o cabeçalho real vem na linha seguinte.
    - ``PAY_0`` passa a ``PAY_1`` para manter uma sequência consistente nas colunas de atraso.
    - O nome extenso da variável alvo passa a ``DEFAULT``.
    - Códigos de categoria sem documentação são agrupados em “outros”.
    """
    path = download_data(Path(path))
    if path.suffix == ".xls":
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)

    df = df.rename(
        columns={
            "PAY_0": "PAY_1",
            "default payment next month": TARGET,
            "Y": TARGET,
        }
    )
    df = df.drop(columns=[c for c in ["ID"] if c in df.columns])

    # EDUCATION: 1=pós-graduação, 2=universidade, 3=ensino médio, 4=outros.
    # Os códigos 0, 5 e 6 não estão documentados; são agrupados em “outros”.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 1=casado, 2=solteiro, 3=outros. O código 0 não está documentado.
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria variáveis derivadas a partir do histórico de cada cliente.

    Cada variável usa somente o histórico do próprio cliente, sem
    estatísticas aprendidas na base inteira e sem vazamento entre treino e teste.
    """
    out = df.copy()
    limit = out["LIMIT_BAL"].replace(0, np.nan)

    out["UTIL_RATE"] = (out[BILL_COLS].mean(axis=1) / limit).clip(lower=0, upper=1).fillna(0)
    out["PAY_TREND"] = out[PAY_COLS].sum(axis=1)
    out["AVG_BILL_AMT"] = out[BILL_COLS].mean(axis=1)
    out["AVG_PAY_AMT"] = out[PAY_AMT_COLS].mean(axis=1)
    out["HIGH_EDUCATION"] = out["EDUCATION"].isin([1, 2]).astype(int)
    return out


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em treino e teste de forma estratificada."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def get_processed_splits():
    """Atalho para carregar, preparar variáveis e separar treino/teste."""
    return split_data(engineer_features(load_data()))


if __name__ == "__main__":
    data = engineer_features(load_data())
    print(f"Dimensões da base preparada: {data.shape}")
    print("Proporção da variável alvo:")
    print(data[TARGET].value_counts(normalize=True).round(4))

