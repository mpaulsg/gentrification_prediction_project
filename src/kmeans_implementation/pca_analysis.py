"""
pca_analysis.py

Anàlisi PCA sobre el dataset de gentrificació de Barcelona.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# CONFIGURACIÓ
# ============================================================

DATASET_PATH = "master_dataset.csv"

ANALYSIS_YEAR = 2023

EXCLUDED_COLUMNS = [
    "Barri",
    "Any",
    "Any_datetime",
    "geometria_wgs84",
]

PCA_VARIANCE_THRESHOLD = 0.90


# ============================================================
# FUNCIONS
# ============================================================

def load_dataset(filepath):
    """Carrega el dataset."""

    df = pd.read_csv(filepath)

    print(f"Dataset carregat: {df.shape}")

    return df


def filter_year(df, year):
    """Filtra el dataset per l'any seleccionat."""

    df_year = df[df["Any"] == year].copy()

    print(f"\nAny seleccionat: {year}")
    print(f"Files: {len(df_year)}")

    return df_year


def prepare_features(df):
    """Selecciona i prepara les variables numèriques."""

    feature_columns = [
        col
        for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()

    print(f"\nVariables utilitzades ({len(feature_columns)}):")
    for col in feature_columns:
        print(f" - {col}")

    return X, feature_columns


def fill_missing_values(X):
    """Omple valors buits amb la mitjana."""

    imputer = SimpleImputer(strategy="mean")

    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )

    return X_imputed


def standardize_data(X):
    """Estandarditza les variables."""

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


def plot_correlation_matrix(X):
    """Mostra la matriu de correlacions."""

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        X.corr(),
        cmap="coolwarm",
        center=0
    )

    plt.title("Matriu de correlacions")
    plt.tight_layout()
    plt.show()


def perform_pca(X_scaled):
    """Executa PCA conservant el percentatge de variància especificat."""

    pca = PCA(
        n_components=PCA_VARIANCE_THRESHOLD,
        random_state=42
    )

    X_pca = pca.fit_transform(X_scaled)

    return pca, X_pca


def show_explained_variance(pca):
    """Mostra informació de la variància explicada."""

    explained_variance = pca.explained_variance_ratio_

    print("\n=== PCA ===")

    for i, variance in enumerate(explained_variance, start=1):
        print(
            f"PC{i}: {variance:.2%}"
        )

    print(
        f"\nVariància acumulada: "
        f"{explained_variance.sum():.2%}"
    )

    print(
        f"Components generats: "
        f"{len(explained_variance)}"
    )


def plot_cumulative_variance(X_scaled):
    """Gràfic de variància acumulada."""

    pca_full = PCA()

    pca_full.fit(X_scaled)

    cumulative_variance = np.cumsum(
        pca_full.explained_variance_ratio_
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(
            1,
            len(cumulative_variance) + 1
        ),
        cumulative_variance,
        marker="o"
    )

    plt.xlabel("Nombre de components")
    plt.ylabel("Variància acumulada")

    plt.title(
        "Variància explicada acumulada"
    )

    plt.grid()

    plt.tight_layout()

    plt.show()


def plot_pca_projection(X_pca, df):
    """Representació PC1-PC2."""

    if X_pca.shape[1] < 2:
        return

    plt.figure(figsize=(10, 6))

    plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        alpha=0.7
    )

    for idx, barri in enumerate(df["Barri"]):
        plt.annotate(
            barri,
            (
                X_pca[idx, 0],
                X_pca[idx, 1]
            ),
            fontsize=8
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")

    plt.title(
        "Representació dels barris en l'espai PCA"
    )

    plt.tight_layout()

    plt.show()


def save_pca_dataset(X_pca, df):
    """Desa el dataset PCA per utilitzar-lo amb K-Means."""

    columns = [
        f"PC{i+1}"
        for i in range(X_pca.shape[1])
    ]

   