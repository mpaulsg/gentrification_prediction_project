import pandas as pd


def analyze_factor(dataset_path):
    """
    Anàlisi del canvi percentual d'un factor seleccionat per cada barri entre 
    l'any més antic i l'any més recent del dataset.
    Args:
        dataset_path (str): Ruta al dataset CSV amb les dades a analitzar.
    """

    df = pd.read_csv(dataset_path)
    # Columnes que no són factors
    factors = ["Estudis_superiors_%",
        "Espectadors_1000hab",
        "Esport_1000hab",
        "Restaurants_1000hab",
        "Edat_mitjana",
        "Immigrants_1000hab",
        "Nombre_habitants",
        "Renda_mitjana",
        "Obres_1000hab",
        "Obres_TP_1000hab",
        "Parcs_1000hab",
        "PreuLloguer_m2",
        "PreuVenta_m2",
        "Vehicles_1000hab"]

    print("\nFactors disponibles:")
    for factor in factors:
        print(f" - {factor}")

    factor = input("\nIntrodueix el factor a analitzar: ")

    if factor not in df.columns:
        raise ValueError(f"La columna '{factor}' no existeix al dataset.")

    results = []

    for barri, group in df.groupby("Barri"):

        group = group.sort_values("Any")

        first_value = group[factor].iloc[0]
        last_value = group[factor].iloc[-1]

        # Evitem divisions per zero
        if first_value == 0:
            continue

        pct_change = ((last_value - first_value) / first_value) * 100

        results.append({
            "Barri": barri,
            "Valor_inicial": first_value,
            "Valor_final": last_value,
            "Canvi_%": pct_change,
            "Canvi_abs_%": abs(pct_change)
        })

    results_df = pd.DataFrame(results)

    top7 = (
        results_df
        .sort_values("Canvi_abs_%", ascending=False)
        .head(20)
        .drop(columns="Canvi_abs_%")
    )

    print("\n===== TOP 7 BARRIS AMB MÉS CANVI =====\n")
    print(top7.to_string(index=False))

    return None