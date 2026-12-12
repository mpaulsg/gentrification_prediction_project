"""
utils.py

Conjunt de funcions auxiliars..
"""

import pandas as pd
import geopandas as gpd
from shapely import wkt
from pathlib import Path

def load_csv(config):
    """
    Carrega un CSV segons la configuració definida al YAML i l'escriu en un 
    DataFrame.
    Args:
        config (dict): Configuració carregada des del YAML. 
    Returns:
        df: Dataframe amb les dades carregades del CSV.
    """

    # Carrega del fitxer d'input
    input_file = Path(config["input_file"])
    if not input_file.exists():
        raise FileNotFoundError(f"Fitxer no trobat: {input_file}")
    csv_config = config.get("csv", {})

    separator = csv_config.get("separator", ";")
    encoding = csv_config.get("encoding", "cp1252")
    null_values = csv_config.get( "null_values", ["-", "", "null"])

    # Generació del dataframe inicial
    df = pd.read_csv(input_file, sep=separator, encoding=encoding,
                     na_values=null_values, dtype=str)

    # Neteja general del DataFrame (eliminació de cometes i espais en blanc)
    df.columns = (df.columns.str.strip().str.replace('"', '', regex=False)
                    .str.replace("Territori", "Barri"))

    # Print de control per a l'usuari sobre el fitxer carregat i les dimensions del DataFrame
    print(f"[INFO] CSV carregat: {input_file}")
    print(f"[INFO] Files: {df.shape[0]} | Columnes: {df.shape[1]}")

    return df

def detect_year_columns(df):
    """
    Detecta automàticament les columnes que representen anys.
    Args:
        df (DF): Dataframe a analitzar.
    Returns:        
        list: Llista de columnes que representen anys.
    """
    year_columns = []

    for col in df.columns:
        try:
            year = int(col)
            if 1900 <= year <= 2100:
                year_columns.append(col)
        except (ValueError, TypeError):
            continue
    return sorted(year_columns)


def filter_years(df, start_year, end_year):
    """
    Conserva únicament les columnes compreses entre start_year i end_year.
    Args:
        df (DF): Dataframe a filtrar.
        start_year (int): Any inicial.
        end_year (int): Any final.
    Returns:
        df: Dataframe filtrat amb columnes d'anys dins del rang especific.
    """
    year_columns = detect_year_columns(df)
    selected_years = [col for col in year_columns 
                      if start_year <= int(col) <= end_year]

    non_year_columns = [col for col in df.columns if col not in year_columns]

    return df[non_year_columns + selected_years]


def remove_nulls(df, strategy = "any"):
    """
    Elimina files amb valors nuls.
    strategy='all'
        Elimina només files amb totes les dades numèriques nul·les.
    strategy='any'
        Elimina files amb almenys un nul.
    Args:
        df (DF): Dataframe a filtrar. 
        strategy (str): Estratègia per eliminar files amb valors nuls.
    Returns:
        df: Dataframe filtrat amb files amb valors nuls eliminats.  
    """
    year_columns = detect_year_columns(df)

    if strategy == "all":
        return df.dropna(subset=year_columns, how="all")

    elif strategy == "any":
        return df.dropna(subset=year_columns, how="any")

    else:
        raise ValueError("strategy ha de ser 'all' o 'any'")


def convert_numeric(df):
    """
    Converteix columnes d'any a float.
    Args:
        df (DF): Dataframe a convertir.
    Returns:
        df: Dataframe amb columnes d'any convertides a float.
    """

    year_columns = detect_year_columns(df)
    for col in year_columns:

        df[col] = (df[col].astype(str).str.replace(".", "", regex=False)
                   .str.replace(",", ".", regex=False))

        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def wide_to_long(df, barri_column = "Barri"):
    """
    Converteix el format del DataFrame, de tenir una columna per cada any a 
    tenir una columna any, una valor, i una fila per any.
    De:
        Barri | 2016 | 2017
    a:
        Barri | Any | Valor
    Args:
        df (DF): Dataframe a convertir.    
    Returns:
        df: Dataframe amb format de tres columnes.
    """

    year_columns = detect_year_columns(df)
    df = pd.melt(df, id_vars=[barri_column], value_vars=year_columns, 
                 var_name="Any", value_name="Valor")

    # Ordenem per tenir en files consecutives la informació del mateix barri 
    # per anys diferents
    df = df.sort_values(by=["Barri", "Any"]).reset_index(drop=True)

    # Fem que la columna "Valor" sigui numèrica
    df["Valor"] = (df["Valor"].astype(str)
                   .str.replace(".", "", regex=False)
                   .str.replace(",", ".", regex=False))
    df["Valor"] = pd.to_numeric(df["Valor"], errors="coerce")

    # Eliminem duplicats
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def normalize_neighborhood_name(name):
    """
    Normalitza variants dels noms dels barris.
    Args:
        name (str): Nom del barri
    """

    if pd.isna(name):
        return name

    name = str(name).strip()

    replacements = {
        # Normalització barri "el Poble-Sec"
        "el Poble Sec": "el Poble-sec",
        "el Poble Sec - AEI Parc Montjuïc": "el Poble-sec",
        "Parc de Montjuïc": "el Poble-sec",

        # Normalització barri "la Marina del Prat Vermell"
        "la Marina del Prat Vermell - AEI Zona Franca":
            "la Marina del Prat Vermell",
        "Zona Franca": "la Marina del Prat Vermell",

        #Normalització barri "el Camp de l'Arpa del Clot"
        "Camp de l'Arpa del Clot": "el Camp de l'Arpa del Clot",

        # Normalització barri "la Vila de Gràcia"
        "Vila de Gràcia": "la Vila de Gràcia",

        # Normalització barri "el Barri Gòtic"
        "el Gòtic": "el Barri Gòtic",

        # Normalització barri "el Putxet i el Farró"
        "el Putget i Farró": "el Putxet i el Farró",

        # Normalització barri "Sant Andreu"
        "Sant Andreu (Barri)": "Sant Andreu"
    }

    if name in replacements:
        name = replacements[name]

    return name


def keep_only_neighborhoods(df, barri_column = "Barri",
    neighborhoods_file = "src/config/Barris_Districtes_Barcelona.csv"):
    """
    Filtra el dataset per conservar únicament els registres corresponents als 
    barris de Barcelona.
    Args:
        df (DF): Dataset que es vol filtrar.
        barri_column (str): Nom de la columna que conté els noms dels barris.
        neighborhoods_file (str): Ruta del fitxer CSV que conté la llista de 
                                    barris de Barcelona.

    Returns:
        pd.DataFrame: Dataset filtrat amb els registres
                      corresponents als barris de Barcelona.
    """

    # Obtenim els noms de barri vàlids a partir del .csv oficial
    neighborhoods_df = pd.read_csv(neighborhoods_file, encoding="utf-8")
    valid_neighborhoods = set(neighborhoods_df["nom_barri"])

    # Normalitzem els noms del DF que ha arribat com a input
    df = df.copy()

    df[barri_column] = (df[barri_column].apply(normalize_neighborhood_name))

    filtered_df = df[df[barri_column].isin(valid_neighborhoods)].copy()

    return filtered_df


def export_geojson(df, output_file):
    """
    Exporta un dataframe amb geometries en format WKT a un fitxer GeoJSON.
    Args:
        df (DF): Dataframe amb una columna "geometria_wgs84" amb les geometries 
        dels barris en format WKT.
        output_file (str): Ruta del fitxer GeoJSON de sortida.
    """

    geo_df = df.copy()

    # Assegurem el dormat de la columna de la geometria dels barris
    geo_df["geometry"] = geo_df["geometria_wgs84"].apply(wkt.loads)

    geo_gdf = gpd.GeoDataFrame(geo_df, geometry="geometry", crs="EPSG:4326")

    # Ens quedem només amb una columna geometria
    geo_gdf = geo_gdf.drop(columns=["geometria_wgs84"])

    # Exportem el fitxer
    geo_gdf.to_file(output_file, driver="GeoJSON", RFC7946=True)


def normalize_variables(df):
    """
    Normalitza les variables de recompte per cada 1000 habitants.
    Args:
        df (DF): DataFrame mestre.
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