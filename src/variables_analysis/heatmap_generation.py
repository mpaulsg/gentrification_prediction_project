import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def normalize_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalitza les variables de recompte per cada 1000 habitants.
    Args:
        df: DataFrame mestre.
    Returns:
        DataFrame amb les variables normalitzades afegides.
    """
    normalized_df = df.copy()
    normalized_variables = {
        "Nombre_espectadors_teatre": "Espectadors_1000hab",
        "Nombre_hotels": "Hotels_1000hab",
        "Nombre_instalacions_esportives": "Esport_1000hab",
        "Nombre_restaurants": "Restaurants_1000hab",
        "Nombre_immigrants": "Immigrants_1000hab",
        "Nombre_Obres": "Obres_1000hab",
        "Nombre_obres_TP": "Obres_TP_1000hab",
        "Nombre_parcs": "Parcs_1000hab",
        "Nombre_vehicles": "Vehicles_1000hab",
    }

    # Normalització de les variables per cada 1000 habitants
    for original_col, new_col in normalized_variables.items():
        normalized_df[new_col] = (normalized_df[original_col]
            / normalized_df["Nombre_habitants"] * 1000)

    return normalized_df


def generate_correlation_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera el heatmap de correlacions.
    Args:
        df: DataFrame normalitzat.
    Returns:
        Matriu de correlacions.
    """
    variables_analisi = [
        "Espectadors_1000hab",
        "Hotels_1000hab",
        "Esport_1000hab",
        "Restaurants_1000hab",
        "Edat_mitjana",
        "Estudis_superiors_%",
        "Immigrants_1000hab",
        "Renda_mitjana",
        "Obres_1000hab",
        "Obres_TP_1000hab",
        "Parcs_1000hab",
        "PreuLloguer_m2",
        "PreuVenta_m2",
        "Vehicles_1000hab",
    ]

    corr = df[variables_analisi].corr(method="pearson")

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, 
                fmt=".2f", square=True)

    plt.title("Correlació entre variables normalitzades")
    plt.tight_layout()
    plt.show()

    return corr


def find_high_correlations(corr: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    """
    Retorna les parelles de variables amb una correlació superior al llindar.
    Args:
        corr: Matriu de correlacions.
        threshold: Valor mínim de correlació.
    Returns:
        DataFrame amb les correlacions elevades.
    """
    # Creem una màscara per evitar duplicats i la diagonal
    mask = np.triu(np.ones_like(corr, dtype=bool))

    high_corr = (corr.abs().where(~mask).stack().reset_index())

    high_corr.columns = ["Variable_1", "Variable_2", "Correlacio",]

    high_corr = (high_corr[high_corr["Correlacio"] > threshold]
                 .sort_values("Correlacio", ascending=False)
                 .reset_index(drop=True))

    return high_corr


def run_analysis(dataset_path: str) -> pd.DataFrame:
    """
    Executa l'anàlisi de correlacions sobre el dataset especificat
    a la configuració.
    """

    df = pd.read_csv(dataset_path)
    normalized_df = normalize_variables(df)
    # Guardar dataset normalitzat
    store_path = Path(dataset_path)
    normalized_path = (
        store_path.parent
        / f"{store_path.stem}_normalized{store_path.suffix}"
    )
    normalized_df.to_csv(normalized_path, index=False)

    corr = generate_correlation_heatmap(normalized_df)
    high_corr = find_high_correlations(corr)

    print("\n Variables amb alta correlació:")
    print(high_corr)

    return high_corr