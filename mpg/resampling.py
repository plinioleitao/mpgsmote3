from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def _profiles(majority: pd.DataFrame, labels: np.ndarray, features: list[str]) -> dict:
    profiles = {}
    for cluster in np.unique(labels):
        part = majority.loc[labels == cluster, features]
        profiles[int(cluster)] = {
            col: (part[col].value_counts(normalize=True)).to_dict()
            for col in features
        }
    return profiles


def _profile_score(row: np.ndarray, profile: dict, features: list[str]) -> float:
    return float(np.mean([
        profile[col].get(value, 0.0) for col, value in zip(features, row)
    ]))


def _precompute_neighbor_indices(nn: NearestNeighbors, pool_geometry: np.ndarray) -> list[np.ndarray]:
    """Pré-calcula os vizinhos de cada semente do pool em uma única operação.

    Mantém a mesma consulta explícita usada anteriormente para cada semente e
    remove o próprio índice da respectiva lista, como fazia o laço original.
    """
    all_indices = nn.kneighbors(pool_geometry, return_distance=False)
    return [
        indices[indices != seed_idx]
        for seed_idx, indices in enumerate(all_indices)
    ]


def mpg_resample(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    scenario: str,
    random_state: int,
    distance_scaler=None,
    feature_types=None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Gera sintéticos na classe minoritária, ajustando tudo só no fold de treino."""
    features = list(X.columns)
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError("MPG exige exatamente duas classes.")
    majority_label = int(counts.idxmax())
    minority_label = int(counts.idxmin())
    majority = X.loc[y == majority_label].reset_index(drop=True)
    minority = X.loc[y == minority_label].reset_index(drop=True)
    if len(minority) < 2 or len(majority) < 2:
        raise ValueError("Cada classe precisa ter pelo menos duas observações.")

    k = min(int(params["K"]), len(majority))
    if scenario == "ordinal":
        clusterer = KMeans(
            n_clusters=k,
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
        )
        majority_geometry = (distance_scaler.transform(majority[features])
                             if distance_scaler is not None
                             else majority[features].astype(float).to_numpy())
        labels = clusterer.fit_predict(majority_geometry)
        centers = clusterer.cluster_centers_
        def to_geometry(values):
            values_2d = np.asarray(values, dtype=float).reshape(1, -1)
            if distance_scaler is not None:
                frame = pd.DataFrame(values_2d, columns=features)
                return distance_scaler.transform(frame)[0]
            return values_2d[0]
        def nearest_cluster(row):
            geometry_row = to_geometry(row)
            distances = np.linalg.norm(centers - geometry_row, axis=1)
            return int(np.argmin(distances))
        neighbor_metric = "euclidean"
    elif scenario == "misto":
        # Geometria mista: numéricos padronizados + indicadores categóricos.
        # Os perfis numéricos são discretizados por quantis da majoritária.
        if feature_types is None:
            raise ValueError("MPG misto exige metadados.")
        numeric = [f for f, t in zip(features, feature_types) if t == "ordinal"]
        categorical = [f for f, t in zip(features, feature_types) if t == "nominal"]
        transforms = []
        if numeric:
            transforms.append(("num", StandardScaler(), numeric))
        if categorical:
            transforms.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
        geometry = ColumnTransformer(transforms, sparse_threshold=0.0).fit(majority)
        majority_geometry = geometry.transform(majority)
        clusterer = KMeans(n_clusters=k, n_init=int(params["kmeans_n_init"]),
                           max_iter=int(params["kmeans_max_iter"]), random_state=random_state)
        labels = clusterer.fit_predict(majority_geometry)
        centers = clusterer.cluster_centers_
        def nearest_cluster(row):
            frame = pd.DataFrame([row], columns=features)
            point = geometry.transform(frame)[0]
            return int(np.argmin(np.linalg.norm(centers - point, axis=1)))
        # Discretização apenas para os perfis de aceitação, não para os modelos.
        edges = {f: np.unique(np.quantile(majority[f], [0.2, 0.4, 0.6, 0.8])) for f in numeric}
        def profile_values(row):
            return [int(np.searchsorted(edges[f], v, side="right")) if f in edges else v
                    for f, v in zip(features, row)]
        neighbor_metric = "euclidean"
    else:
        # K-Modes trabalha com categorias e dissimilaridade de matching.
        try:
            from kmodes.kmodes import KModes
        except ImportError as exc:
            raise ImportError("Instale kmodes para executar MPG-SMOTEN/K-Modes.") from exc
        clusterer = KModes(
            n_clusters=k,
            init="Huang",
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
            verbose=0,
        )
        def category_token(value):
            # Evita que o array misto converta um código inteiro 1 em 1.0,
            # que seria uma categoria textual diferente para o K-Modes.
            try:
                numeric = float(value)
                if np.isfinite(numeric) and numeric.is_integer():
                    return str(int(numeric))
            except (TypeError, ValueError):
                pass
            return str(value)
        majority_nominal = majority[features].apply(
            lambda column: column.map(category_token)
        )
        labels = clusterer.fit_predict(majority_nominal)
        modes = np.asarray(clusterer.cluster_centroids_, dtype=object)
        def nearest_cluster(row):
            tokens = np.asarray([category_token(v) for v in row], dtype=object)
            distances = np.mean(modes != tokens, axis=1)
            return int(np.argmin(distances))
        neighbor_metric = "hamming"

    if scenario == "misto":
        profile_majority = pd.DataFrame([profile_values(r) for r in majority[features].to_numpy()], columns=features)
    else:
        profile_majority = majority
    profiles = _profiles(profile_majority, labels, features)
    def score_row(values, cluster):
        values = profile_values(values) if scenario == "misto" else values
        return _profile_score(values, profiles[cluster], features)
    taus = {}
    for cluster_id in range(k):
        idx = np.where(labels == cluster_id)[0]
        scores = [
            _profile_score(profile_majority.iloc[i][features].to_numpy(), profiles[cluster_id], features)
            for i in idx
        ]
        taus[cluster_id] = max(
            float(np.percentile(scores, params["percentil_p"])) if scores else 0.0,
            float(params["tau_min"]),
        )

    rows = []
    colors = []
    for _, row in minority.iterrows():
        values = row[features].to_numpy()
        cluster = nearest_cluster(values)
        score = score_row(values, cluster)
        if score < params["gamma_V"]:
            color = "Verde"
        elif score < params["gamma_A"]:
            color = "Amarelo"
        else:
            color = "Vermelho"
        rows.append((cluster, score))
        colors.append(color)

    minor = minority.copy()
    minor["_cluster"] = [r[0] for r in rows]
    minor["_score"] = [r[1] for r in rows]
    minor["_color"] = colors
    green = minor[minor["_color"] == "Verde"]
    yellow = minor[minor["_color"] == "Amarelo"]
    red = minor[minor["_color"] == "Vermelho"]
    yellow_sample = yellow.sample(
        frac=float(params["alpha"]), random_state=random_state
    ) if len(yellow) else yellow
    pool = pd.concat([green, yellow_sample], ignore_index=True)
    if len(pool) < 2:
        raise ValueError(
            "Pool MPG com menos de duas sementes. Ajuste gamma_V/gamma_A/alpha."
        )

    weights = np.where(
        pool["_color"].eq("Verde"),
        float(params["peso_verde"]),
        float(params["peso_amarelo"]),
    )
    if weights.sum() <= 0:
        raise ValueError("Os pesos do pool não permitem selecionar sementes.")
    probabilities = weights / weights.sum()

    target_n = max(0, int(np.floor(
        float(params["rho"]) * (len(majority) - len(minority))
    )))
    rng = np.random.default_rng(random_state)
    pool_values = pool[features].to_numpy()
    pool_geometry = (distance_scaler.transform(pool[features])
                     if scenario == "ordinal" and distance_scaler is not None
                     else geometry.transform(pool[features]) if scenario == "misto"
                     else pool_values.astype(float))
    nn = NearestNeighbors(
        n_neighbors=min(int(params["k_neighbors"]) + 1, len(pool)),
        metric=neighbor_metric,
    )
    # No ordinal, a geometria foi transformada pelo scaler ajustado no treino.
    # No nominal, Hamming compara igualdade/desigualdade dos códigos categóricos.
    pool_geometry = pool_geometry.astype(float)
    nn.fit(pool_geometry)
    # Uma consulta em lote substitui até milhões de consultas individuais no
    # laço de geração. O resultado é indexado pela semente escolhida.
    neighbors_by_seed = _precompute_neighbor_indices(nn, pool_geometry)

    original = set(map(tuple, X.to_numpy())) if params["Sobreposicao"] == 0 else set()
    accepted = []
    attempts = 0
    limit = int(params["beta"] * max(target_n, 1))
    if params["Sobreposicao"] == 0:
        limit *= 2

    while len(accepted) < target_n and attempts < limit:
        attempts += 1
        seed_idx = int(rng.choice(len(pool), p=probabilities))
        seed = pool_values[seed_idx]
        neighbors = neighbors_by_seed[seed_idx]
        if len(neighbors) == 0:
            continue
        other = pool_values[int(rng.choice(neighbors))]
        if scenario == "ordinal":
            lam = rng.uniform()
            candidate = np.rint(seed.astype(float) + lam * (other.astype(float) - seed.astype(float)))
        elif scenario == "misto":
            lam = rng.uniform()
            candidate = np.asarray([
                int(np.rint(float(a) + lam * (float(b) - float(a)))) if t == "ordinal"
                else (a if rng.random() < 0.5 else b)
                for a, b, t in zip(seed, other, feature_types)
            ])
        else:
            choose_seed = rng.integers(0, 2, size=len(features)).astype(bool)
            candidate = np.where(choose_seed, seed, other)

        candidate_key = tuple(candidate.tolist())
        if params["Sobreposicao"] == 0 and candidate_key in original:
            continue

        if scenario == "ordinal":
            cluster = nearest_cluster(candidate.astype(float))
        elif scenario == "misto":
            cluster = nearest_cluster(candidate)
        else:
            cluster = nearest_cluster(candidate.astype(str))
        score = score_row(candidate, cluster)
        if score < taus[cluster]:
            accepted.append(candidate)

    if len(accepted) < target_n:
        logging.warning(
            "MPG gerou %d de %d sintéticos após %d tentativas.",
            len(accepted), target_n, attempts
        )

    synthetic = pd.DataFrame(accepted, columns=features)
    X_out = pd.concat([X.reset_index(drop=True), synthetic], ignore_index=True)
    y_out = pd.concat([
        y.reset_index(drop=True),
        pd.Series([minority_label] * len(synthetic), name=y.name),
    ], ignore_index=True)
    info = {
        "synthetic_count": len(synthetic),
        "synthetic_target": target_n,
        "green": len(green),
        "yellow": len(yellow),
        "red": len(red),
        "pool": len(pool),
        "attempts": attempts,
    }
    return X_out, y_out, info


def apply_strategy(X, y, strategy, scenario, random_state, params, distance_scaler=None, feature_types=None):
    if strategy == "original":
        return X.copy(), y.copy(), {"synthetic_count": 0}
    if strategy == "ros_100":
        counts = y.value_counts()
        minority = counts.idxmin()
        # Duplicação exata: cada registro minoritário aparece duas vezes.
        indices = np.flatnonzero(np.asarray(y) == minority)
        Xr = pd.concat([X, X.iloc[indices]], ignore_index=True)
        yr = pd.concat([y, y.iloc[indices]], ignore_index=True)
        return Xr, yr, {"synthetic_count": 0, "duplicated_count": len(indices)}
    k = min(5, int(y.value_counts().min()) - 1)
    if k < 1:
        raise ValueError("São necessárias ao menos duas amostras por classe.")
    if strategy == "smotenc":
        if feature_types is None:
            raise ValueError("SMOTENC exige metadados.")
        cat = [i for i, t in enumerate(feature_types) if t == "nominal"]
        ordinal = [i for i, t in enumerate(feature_types) if t == "ordinal"]
        if not cat or not ordinal:
            raise ValueError("SMOTENC exige atributos ordinais e nominais.")
        sampler = SMOTENC(categorical_features=cat, random_state=random_state, k_neighbors=k)
    elif strategy == "smote":
        sampler = SMOTE(
            random_state=random_state,
            k_neighbors=min(5, int(y.value_counts().min()) - 1),
        )
    elif strategy == "smoten":
        sampler = SMOTEN(
            random_state=random_state,
            k_neighbors=min(5, int(y.value_counts().min()) - 1),
        )
    elif strategy in {"mpg_smote", "mpg_smoten", "mpg_smotenc"}:
        return mpg_resample(X, y, params, scenario, random_state, distance_scaler, feature_types)
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    Xr, yr = sampler.fit_resample(X, y)
    Xr = pd.DataFrame(Xr, columns=X.columns)
    if strategy == "smotenc":
        # Ordinais entram na geometria numérica do SMOTENC, mas devem permanecer
        # em níveis discretos válidos após a interpolação.
        ordinal_cols = [X.columns[i] for i, t in enumerate(feature_types) if t == "ordinal"]
        for col in ordinal_cols:
            Xr[col] = np.rint(pd.to_numeric(Xr[col])).astype(int)
            Xr[col] = Xr[col].clip(lower=X[col].min(), upper=X[col].max())
    return Xr, pd.Series(yr, name=y.name), {
        "synthetic_count": len(yr) - len(y)
    }
