"""
estudis_preprocessing.py

Preprocessament de les dades relatives al nivell d'estudis de la població dels 
barris de Barcelona per preparar-les per a la seva posterior anàlisi.
"""

from pathlib import Path
import pandas as pd


# Equivalències segons el diccionari de dimensions
NO_STUDIES_CODES = {"1"}
BASIC_STUDIES_CODES = {"2", "3", "4"}
HIGHER_STUDIES_CODES = {"5"}
UNKNOWN_CODES = {"6"}

# Columnes requerides per al dataset d'estudis
REQUIRED_COLUMNS = {
    "Data_Referencia",
    "Nom_Barri",
    "Valor",
    "NIV_EDUCA_esta",
}


def education_processing(config):
    """
    Calcula el percentatge de població amb estudis universitaris,
    estudis superiors i sense estudis per barri i any.
    Args:
        config (dict): Configuració carregada des del YAML.
    Returns:
        df: Dataframe amb els percentatges per barri i any.
    """

    # Definim la ruta d'entrada a partir de la configuració
    input_folder = Path(config["input_file"])
    if not input_folder.is_dir():
        raise NotADirectoryError(
            f"La carpeta no existeix: {input_folder}"
        )

    data_files = sorted(input_folder.glob("*.csv"))

    # Generem una llista per emmagatzemar els dataframes anuals
    yearly_data = []

    # Per cada fitxer CSV, llegim les dades i les processem
    for data_file in data_files:

        null_values = {str(value).strip()
                           for value in config.get("null_values", ["..", ""])}
        
        df = pd.read_csv(data_file, encoding="utf-8", dtype=str, 
                                    engine="python",
                                    usecols=["Data_Referencia", "Nom_Barri",
                                             "Valor", "NIV_EDUCA_esta"])

        # Comprovem que el dataframe conté les columnes requerides
        missing_columns = REQUIRED_COLUMNS.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"{data_file} no conté les columnes requerides: "
                f"{sorted(missing_columns)}")

        # Llegim la columna de dates i extraiem l'any
        dates = pd.to_datetime(df["Data_Referencia"], errors="coerce")

        df["Any"] = dates.dt.year

        # Llegim la columna de barris i netegem els valors
        df["Nom_Barri"] = (df["Nom_Barri"].astype("string").str.strip())

        # Convertim la població a valor numèric
        population = (df["Valor"].astype("string").str.strip())
        # convertim valors nuls a NA
        population = (df["Valor"].replace(list(null_values), pd.NA))
        df["Population"] = pd.to_numeric(population, errors="coerce")

        # Guardem el dataframe anual a la llista
        yearly_data.append(df)

    # Unim tots els dataframes anuals
    data = pd.concat(yearly_data, ignore_index=True)

    # Eliminem valors sense informació
    data = data.dropna(subset=["Population"])

    # Eliminem "No consta" i agrupem per barri i any
    data = data.loc[~data["NIV_EDUCA_esta"].isin(UNKNOWN_CODES)].copy()
    group_columns = ["Any", "Nom_Barri"]

    # Població total amb nivell educatiu conegut
    total_population = (
        data.groupby(group_columns)["Population"].sum()
            .reset_index(name="Total"))
    
    #Sense estudis
    no_studies = (
    data.loc[data["NIV_EDUCA_esta"].isin(NO_STUDIES_CODES)]
        .groupby(group_columns)["Population"]
        .sum().reset_index(name="Sense_estudis_%"))

    # Estudis bàsics
    basic_studies = (
        data.loc[data["NIV_EDUCA_esta"].isin(BASIC_STUDIES_CODES)]
            .groupby(group_columns)["Population"]
            .sum().reset_index(name="Estudis_basics_%"))

    # Estudis superiors
    higher_studies = (
        data.loc[data["NIV_EDUCA_esta"].isin(HIGHER_STUDIES_CODES)]
            .groupby(group_columns)["Population"]
            .sum().reset_index(name="Estudis_superiors_%"))


    # Fusionem els resultats
    result = (
        total_population.merge(no_studies, on=group_columns, how="left")
                        .merge(basic_studies, on=group_columns, how="left")
                        .merge(higher_studies, on=group_columns, how="left"))

    # Omplim els valors nuls amb 0 per evitar errors en el càlcul de percentatges
    result = result.fillna(0)

    # Calculem els percentatges
    result["Sense_estudis_%"] = (result["Sense_estudis_%"]/ result["Total"]* 100)

    result["Estudis_basics_%"] = (result["Estudis_basics_%"]/ result["Total"]* 100)

    result["Estudis_superiors_%"] = (result["Estudis_superiors_%"]/ result["Total"] * 100)

    # Arreglem els noms de les columnes i retornem el dataframe final
    result = result.rename(columns={"Nom_Barri": "Barri"})[
        ["Barri","Any","Sense_estudis_%","Estudis_basics_%","Estudis_superiors_%"]]
    
    result = result.sort_values(["Barri", "Any"]).reset_index(drop=True)


    return (result, {})