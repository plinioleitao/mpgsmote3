"""Metadados semânticos declarados pelo pesquisador: nominal ou ordinal."""
from pathlib import Path
import pandas as pd


def load_feature_types(path: Path, features: list[str], mapping: dict) -> list[str]:
    meta = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not {"atributo", "tipo"}.issubset(meta.columns):
        raise ValueError("Metadados exigem colunas atributo,tipo.")
    if meta["atributo"].duplicated().any():
        raise ValueError("Atributos duplicados nos metadados.")
    declared = dict(zip(meta["atributo"], meta["tipo"].str.strip().str.lower()))
    if set(declared) != set(mapping):
        raise ValueError(
            f"Metadados divergentes: faltantes={set(mapping)-set(declared)}; "
            f"extras={set(declared)-set(mapping)}"
        )
    invalid = set(declared.values()) - {"nominal", "ordinal"}
    if invalid:
        raise ValueError(f"Tipos aceitos: nominal, ordinal. Inválidos: {sorted(invalid)}")
    safe_types = {mapping[name]: kind for name, kind in declared.items()}
    return [safe_types[f] for f in features]
