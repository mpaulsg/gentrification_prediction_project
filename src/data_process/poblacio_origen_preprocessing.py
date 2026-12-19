"""
poblacio_origen_preprocessing.py

Preprocessament de poblacio segons la regio de nacionalitat als barris de Barcelona.
Selecciona America del Nord, Europa septentrional, meridional i occidental,
i Australia i Nova Zelanda. Agrega tots els sexes per barri i any.

Sortida: Any, Barri, Nombre_immigrants.
Nota: la variable mesura poblacio de les nacionalitats seleccionades,
no necessàriament persones immigrades (nascudes a l'estranger).
"""

from pathlib import Path
import pandas as pd

# Codis de Dict_dimensions.csv per a NACIONALITAT_REGIO
SELECTED_REGIONS = {
    9: "America del Nord",
    16: "Europa septentrional",
    17: "Europa meridional",
    18: "Europa occidental",
    19: "Australia i Nova Zelanda",
}

REQUIRED_COLUMNS = {
    "Data_Referencia",
    "Nom_Barri",
    "Valor",
    "NACIONALITAT_REGIO",
    "SEXE",
}


def population_origin_processing(config: dict):
    """Calcula el nombre d'habitants de les nacionalitats seleccionades.

    Args:
        config (dict): Configuracio del YAML. `input_file` es la carpeta
            amb els CSV anuals de poblacio per nacionalitat/regio i sexe.
            `null_values` (opcional) conte marcadors de valors absents.

    Returns:
        tuple: (DataFrame amb Any, Barri i Nombre_immigrants, {}).
    """
    input_folder = Path(config["input_file"])
    if not input_folder.is_dir():
        raise NotADirectoryError(f"La carpeta no existeix: {input_folder}")

    data_files = sorted(input_folder.glob("*.csv"))
    if not data_files:
        raise FileNotFoundError(f"No s'han trobat CSV a {input_folder}")

    null_values = {str(v).strip() for v in config.get("null_values", ["..", ""])}
    yearly_data = []

    for data_file in data_files:
        # Llegim primer la capcalera per poder informar de columnes absents.
        df = pd.read_csv(data_file, encoding="utf-8-sig", dtype=str)
        df.columns = df.columns.str.strip()
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"{data_file} no conte les columnes requerides: {sorted(missing)}"
            )

        df = df[list(REQUIRED_COLUMNS)].copy()
        df["Any"] = pd.to_datetime(
            df["Data_Referencia"].str.strip(), errors="coerce"
        ).dt.year
        df["Barri"] = df["Nom_Barri"].astype("string").str.strip()
        df["Regio"] = pd.to_numeric(
            df["NACIONALITAT_REGIO"].str.strip(), errors="coerce"
        )

        # Filtrem abans de convertir la poblacio per evitar dades alienes.
        df = df[df["Regio"].isin(SELECTED_REGIONS)].copy()
        if df.empty:
            raise ValueError(
                f"No s'han trobat regions seleccionades a {data_file}. "
                "Comprova els codis de NACIONALITAT_REGIO."
            )

        raw_values = df["Valor"].astype("string").str.strip()
        raw_values = raw_values.replace(list(null_values), pd.NA)
        df["Poblacio"] = pd.to_numeric(raw_values, errors="coerce")

        # Eliminem els registres amb dades no disponibles
        df = df.dropna(
            subset=["Any", "Barri", "Poblacio"]
        )
        
        # Eliminem possibles valors negatius
        df = df[df["Poblacio"] >= 0]

        # No filtrem per sexe: sumem els registres dels dos sexes.
        yearly_data.append(df[["Any", "Barri", "Poblacio"]])

    data = pd.concat(yearly_data, ignore_index=True)
    result = (
        data.groupby(["Any", "Barri"], as_index=False)
        .agg(Nombre_immigrants=("Poblacio", "sum"))
        .sort_values(["Barri", "Any"])
        .reset_index(drop=True)
    )
    result["Any"] = result["Any"].astype(int)
    return result[["Any", "Barri", "Nombre_immigrants"]], {}



