"""
heatmap_generation.py

Generació de mapes de calor per visualitzar i analitzar la distribució de les 
variables de gentrificació als barris de Barcelona.
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def generate_correlation_heatmap(df):
    """
    Genera el heatmap de correlacions.
    Args:
        df (DF): DataFrame normalitzat.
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


def find_high_correlations(corr, threshold=0.75):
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


def run_analysis(dataset_path):
    """
    Executa l'anàlisi de correlacions sobre el dataset especificat
    a la configuració.
    Args:
        dataset_path (str): Ruta del fitxer que conté el dataset sobre el qual 
                            es realitza l'anàlisi.
    """

    df = pd.read_csv(dataset_path)
    corr = generate_correlation_heatmap(df)
    high_corr = find_high_correlations(corr)

    print("\n Variables amb alta correlació:")
    print(high_corr)

    return high_corr