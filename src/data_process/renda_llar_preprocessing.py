"""
renda_llar_preprocessing.py
Preprocessament de les dades relatives a la renda disponible per persona dels 
barris de Barcelona.
"""

from pathlib import Path
import pandas as pd

# Columnes requerides per als datasets
REQUIRED_INCOME_COLUMNS = {
    "Any",
    "Codi_Districte",
    "Codi_Barri",
    "Nom_Barri",
    "Seccio_Censal",
    "Import_Euros"}

REQUIRED_POPULATION_COLUMNS = {
    "Data_Referencia",
    "Codi_Barri",
    "Seccio_Censal",
    "Valor"}


def read_csv_files(folder, required_columns):
    """
    Llegeix i concatena tots els CSV d'una carpeta.
    Args:
        folder (Path): Carpeta que conté els CSV.
        required_columns (set): Columnes necessàries.
    Returns:
        pd.DataFrame: Dataset amb tots els anys.
    """

    if not folder.is_dir():
        raise NotADirectoryError(f"La carpeta no existeix: {folder}")

    data_files = sorted(folder.glob("*.csv"))

    if not data_files:
        raise FileNotFoundError(f"No s'han trobat fitxers CSV a {folder}")

    yearly_data = []

    for data_file in data_files:

        df = pd.read_csv(data_file, encoding="utf-8-sig", dtype=str, 
                         engine="python")
        
        missing_columns = required_columns.difference(df.columns)

        if missing_columns:
            raise ValueError(f"{data_file} no conté les columnes requerides: "
                             f"{sorted(missing_columns)}")

        yearly_data.append(df[sorted(required_columns)])

    return pd.concat(yearly_data, ignore_index=True)


def normalize_code(series):
    """
    Normalitza codis numèrics eliminant espais i zeros inicials.
    Args:
        series (pd.Series): Codis numèrics.
    Returns:
        pd.Series: Codis normalitzats.
    """

    return (series.astype("string").str.strip()
                  .str.replace(r"\.0$", "", regex=True)
                  .str.lstrip("0").replace("", "0"))


def normalize_income_section(district, section):
    """
    Construeix el codi censal complet del dataset de renda.
    El codi es forma concatenant el districte amb el número de secció censal 
    expressat amb tres xifres.
    Args:
        district (pd.Series): Codis de districte.
        section (pd.Series): Números de secció censal.
    Returns:
        pd.Series: Codis censals complets.
    """

    district = normalize_code(district)
    section = normalize_code(section)

    return district + section.str.zfill(3)


def normalize_population_section(series):
    """
    Normalitza els codis censals del dataset de població.
    Conserva els codis complets de 4 o 5 xifres.
    Args:
        series (pd.Series): Codis de secció censal.
    Returns:
        pd.Series: Codis censals normalitzats.
    """

    return (series.astype("string").str.strip().str.replace(r"\.0$", "", 
                                                            regex=True))


def income_processing(config):
    """
    Calcula la renda mitjana ponderada per població per barri i any.
    Args:
        config (dict): Configuració carregada des del YAML.
            input_file: Carpeta dels CSV de renda.
            population_folder: Carpeta dels CSV de població.
    Returns:
        tuple:
            - pd.DataFrame: Barri, Any, Renda_mitjana.
            - dict: Diccionari buit.
    """

    # Definim les carpetes d'entrada
    income_folder = Path(config["input_file"])
    population_folder = Path(config["population_folder"])

    # Llegim les dades de renda
    income = read_csv_files(income_folder, REQUIRED_INCOME_COLUMNS)

    # Llegim les dades de població
    population = read_csv_files(population_folder, REQUIRED_POPULATION_COLUMNS)

    
    # PROCESSEM LA RENDA
    # Convertim l'any a valor numèric
    income["Any"] = pd.to_numeric(income["Any"], errors="coerce")

    # Convertim la renda a valor numèric
    income["Import_Euros"] = pd.to_numeric(income["Import_Euros"], 
                                           errors="coerce")

    # Netegem els noms dels barris
    income["Nom_Barri"] = (income["Nom_Barri"].astype("string").str.strip())

    # Normalitzem els codis de barri
    income["Codi_Barri"] = normalize_code(income["Codi_Barri"])

    # Construïm el codi censal complet
    income["Seccio_Censal"] = normalize_income_section(income["Codi_Districte"], 
                                                       income["Seccio_Censal"])

    # Eliminem files amb dades no disponibles
    income = income.dropna(subset=["Any", "Codi_Barri", "Nom_Barri",
                                    "Seccio_Censal", "Import_Euros"])

    
    # PREPROCESSEM LA POBLACIO
    # Extraiem l'any de la data de referència
    population["Any"] = pd.to_datetime(population["Data_Referencia"],
                                       errors="coerce").dt.year

    # Convertim la població a valor numèric
    population["Valor"] = pd.to_numeric(population["Valor"], errors="coerce")

    # Normalitzem els codis de barri
    population["Codi_Barri"] = normalize_code(population["Codi_Barri"])

    # Normalitzem els codis censals
    population["Seccio_Censal"] = normalize_population_section(
                                    population["Seccio_Censal"])

    # Eliminem files amb dades no disponibles
    population = population.dropna(subset=["Any", "Codi_Barri", "Seccio_Censal", 
                                           "Valor"])

    # Sumem la població dels dos sexes per secció censal
    population = (population.groupby(["Any", "Codi_Barri", 
                                      "Seccio_Censal"], as_index=False)
                            .agg(Poblacio=("Valor", "sum")))

   
    # Unim els datasets
    merge_columns = ["Any", "Codi_Barri", "Seccio_Censal"]

    data = income.merge(population, on=merge_columns,  how="left",
                        validate="one_to_one", indicator=True)

    # Comprovem que totes les seccions tinguin població associada
    missing = data[data["_merge"] != "both"]

    if not missing.empty:
        examples = missing[["Any", "Codi_Barri", "Seccio_Censal"]].head(10)

        raise ValueError(
            "Hi ha seccions censals de renda sense correspondència "
            "al dataset de població.\n"
            "Comprova la codificació de Seccio_Censal.\n"
            f"Exemples:\n{examples.to_string(index=False)}")

    # Eliminem poblacions nul·les o negatives
    data = data[data["Poblacio"] > 0].copy()

    
    # CÀLCUL DE LA RENDA PONDERADA
    # Multipliquem la renda per la població de cada secció
    data["Renda_ponderada"] = (data["Import_Euros"] * data["Poblacio"])

    # Agrupem per barri i any
    result = (data.groupby(["Any", "Nom_Barri"], as_index=False)
                  .agg(renda_total_ponderada=("Renda_ponderada", "sum"),
                       poblacio_total=("Poblacio", "sum")))

    # Calculem la renda mitjana ponderada
    result["Renda_mitjana"] = (
        result["renda_total_ponderada"]
        / result["poblacio_total"]
    )


    result = (result.rename(columns={"Nom_Barri": "Barri"})
                    [["Barri", "Any", "Renda_mitjana"]]
                    .sort_values(["Barri", "Any"])
                    .reset_index(drop=True))

    return result, {}