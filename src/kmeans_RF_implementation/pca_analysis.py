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
import joblib

# Variables

EXCLUDED_COLUMNS = [
    "Barri",
    "Any",
    "Any_datetime",
    "Sense_estudis_%", "Estudis_basics_%",
    "Nombre_habitants",
    "Renda_mitjana",
    "Hotels_1000hab",
    "Obres_1000hab", "Obres_TP_1000hab",
    "Parcs_1000hab",
    "Esport_1000hab",
    "Vehicles_1000hab"
]

PCA_VARIANCE_THRESHOLD = 0.85

def compute_changes_2020_2023(df):
    """
    Calcula la variació de totes les variables entre 2020 i 2023
    per a cada barri.
    Args:
        df (pd.DataFrame): Dataset complet.
    Returns:
        pd.DataFrame: Un registre per barri amb els increments entre 2020 i 2023
    """

    # Dades inicials i finals
    df_2020 = ( df[df["Any"] == 2020].set_index("Barri"))
    df_2023 = (df[df["Any"] == 2023].set_index("Barri"))

    # Variables a comparar
    feature_columns = [col 
                       for col in df.columns if col not in EXCLUDED_COLUMNS]

    # Diferència 2023 - 2020
    delta_df = (df_2023[feature_columns] - df_2020[feature_columns])

    # Girem el signe de Edat_mitjana on un increment és negatiu per a la 
    # gentrificació
    delta_df["Edat_mitjana"] = -delta_df["Edat_mitjana"]

    return delta_df


def standardize_data(X):
    """
    Estandarditza les variables.
    Args:   
        X (pd.DataFrame): Dataframe amb les variables numèriques.
    """
    scaler = StandardScaler()
    X_standard = scaler.fit_transform(X)
    return scaler,X_standard


def perform_pca(standard_data):
    """
    Executa PCA conservant el percentatge de variància especificat.
    Args:
        standard_data (Array): Dataframe amb les variables estandarditzades.
    """

    pca = PCA(n_components=PCA_VARIANCE_THRESHOLD, random_state=42)

    X_pca = pca.fit_transform(standard_data)

    return pca, X_pca


def show_variance_data(pca):
    """
    Mostra informació de la variància explicada. 
    Args:
        pca (PCA): Objecte PCA.
    """

    explained_variance = pca.explained_variance_ratio_

    print("\n=== Variança per cada PCA ===")

    for i, variance in enumerate(explained_variance, start=1):
        print(f"PC{i}: {variance:.2%}")

    print(f"\nVariància acumulada: {explained_variance.sum():.2%}")

    print(f"Components generats: {len(explained_variance)}"
    )


def plot_cumulative_variance(standard_data):
    """
    Gràfic de variància acumulada.
    Args:
        standard_data (Array): Dataframe amb les variables estandarditzades.
    """

    pca_full = PCA()
    pca_full.fit(standard_data)

    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    # Generem la figura i guardem la imatge
    plt.figure(figsize=(8, 5))

    plt.plot(range(1, len(cumulative_variance) + 1), 
             cumulative_variance, marker="o")

    plt.xlabel("Nombre de components")
    plt.ylabel("Variància acumulada")

    plt.title("Variància acumulada per PCA")
    plt.grid()
    plt.tight_layout()
    plt.savefig("data/kmeans/cumulative_variance.png")


def save_pca_dataset(standard_df_pca, delta_df):
    """
    Desa el dataset PCA per utilitzar-lo amb K-Means.
    Args:
        standard_df_pca (np.ndarray): Matriu amb les components PCA.
        delta_df (pd.DataFrame): Dataframe original amb els barris.
    """

    # Convertim l'arrai de PCA a DataFrame i afegim la columna "Barri"
    delta_df.reset_index(inplace=True)
    columns = [f"PC{i+1}" for i in range(standard_df_pca.shape[1])]
    pca_df = pd.DataFrame( standard_df_pca, columns=columns)

    pca_df.insert(0, "Barri", delta_df["Barri"].values)

    pca_df.to_csv( "data/kmeans/dataset_pca.csv", index=False)

    print("\nDataset PCA guardat: data/kmeans/dataset_pca.csv")


def execute_pca(dataset_path):
    """
    Funicó que actua com a main de l'execució de PCA.
        Args:
            dataset_path(str): Path al dataset que les variables preprocessades 
                                entre 2020 i 2023.
    """

    df = pd.read_csv(dataset_path)

    delta_df = compute_changes_2020_2023(df)

    scaler, standard_data = standardize_data(delta_df)

    plot_cumulative_variance(standard_data)

    pca, standard_data_pca = perform_pca(standard_data)

    show_variance_data(pca)

    save_pca_dataset(standard_data_pca, delta_df)

    # Guardem també els models
    joblib.dump(scaler, "data/kmeans/models/scaler.pkl")
    joblib.dump(pca, "data/kmeans/models/pca.pkl")
    print("Models guardats")

   