import pandas as pd
import glob
import os


INPUT_FILE = "data/processed/master_full_dataset.csv"

OUTPUT_FILE = "data/processed/master_dataset_rf.csv"

VARIABLES_INTERES = [
    "Edat_mitjana",
    "Estudis_superiors_%",
    "PreuLloguer_m2",
    "PreuVenta_m2",
    "Nombre_espectadors_teatre",
    "Nombre_instalacions_esportives",
    "Nombre_restaurants",
    "Nombre_immigrants",
    "Nombre_habitants"
]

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

    normalized_df.drop(columns=normalized_variables.keys(), inplace=True)

    return normalized_df

def cap_outliers(df):
    """
    Limita els valors extrems de les variables numèriques als percentils 1 i 99.
    Args:
        df (pd.DataFrame): Dataframe sobre el qual es vol aplicar la 
                           limitació d'outliers.
    Returns:
        pd.DataFrame:Dataframe amb els valors extrems truncats.
    """

    numeric_columns = df.select_dtypes(include=["number"]).columns

    for col in numeric_columns:
        if col == "Any":
            continue

        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df

def convert_columns_to_int(df):
    """
    Converteix a enter les columnes definides a 'integer_columns'.
    Args:
        df (pd.DataFrame): Dataframe a modificar.

    Returns:
        pd.DataFrame: Dataframe amb les columnes especificades convertides a 
                        enter.
    """

    # Columnes que han de ser de tipus int
    integer_columns = [
        "Any",
        "Nombre_espectadors_teatre",
        "Nombre_hotels",
        "Nombre_instalacions_esportives",
        "Nombre_restaurants",
        "Nombre_immigrants",
        "Nombre_habitants",
        "Nombre_obres",
        "Nombre_obres_TP",
        "Nombre_parcs",
        "Nombre_vehicles"]
    
    # Columnes del DF
    existing_columns = [col for col in integer_columns if col in df.columns]

    for col in existing_columns:
        df[col] = (pd.to_numeric(df[col], errors="coerce")
                     .fillna(0).astype(int))

    return df


def main():

    df = pd.read_csv(INPUT_FILE, sep=",")
    # Omplim els valors nuls
    df = df.fillna(0)
    df = df[(df["Any"] >= 2015) & (df["Any"] <= 2023)].copy()

    # Apliquem winsorització al percentil 1%-99%
    df = cap_outliers(df)

    # Normalitzem les columnes de recompte per cada 1000 habitants
    df = normalize_variables(df)

    # Limitem a cinc valors decimals
    numeric_columns = df.select_dtypes(include=["float64", "float32"]).columns
    df[numeric_columns] = df[numeric_columns].round(5)

    # Forcem determinades columnes a enter
    df = convert_columns_to_int(df)

    df = (df.sort_values(["Barri", "Any"]).reset_index(drop=True))


    df.drop(
        columns=[
            "Sense_estudis_%",
            "Estudis_basics_%",
            "Hotels_1000hab",
            "Nombre_habitants",
            "Obres_1000hab",
            "Obres_TP_1000hab",
            "Parcs_1000hab",
            "Vehicles_1000hab"
        ],
        inplace=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print(
        f"\nDataset generat: {OUTPUT_FILE}"
    )

    print(
        f"Files: {len(df)}"
    )

    print(
        f"Columnes: {len(df.columns)}"
    )

    print(
        "\nValors nuls per variable:"
    )

    print(
        df.isnull().sum()
    )


if __name__ == "__main__":
    main()