"""
add_neighborhood_geometry.py

Incorporació de la informació geogràfica dels barris de Barcelona
als datasets per facilitar-ne la representació i visualització
en mapes.
"""

import pandas as pd
from src.data_process.utils import normalize_neighborhood_name

def add_neighborhood_geometry(df, 
                              geometry_file="data/raw/BarcelonaCiutat_Barris.csv"):
    """
    Afegeix la geometria WGS84 de cada barri al dataframe.
    Args:
        df (DF): Dataset amb les dades dels barris als quals es vol incorporar 
                    la geometria.
        geometry_file (str): Ruta del fitxer CSV que conté la
                             informació geogràfica dels barris de Barcelona.
    """

    geometry_df = pd.read_csv( geometry_file, encoding="utf-8")

    geometry_df["nom_barri"] = (geometry_df["nom_barri"]
                                .apply(normalize_neighborhood_name))

    geometry_df = (geometry_df[["nom_barri", "geometria_wgs84"]]
                    .rename(columns={"nom_barri": "Barri"})
                    .drop_duplicates(subset=["Barri"]))

    return df.merge(geometry_df, on="Barri", how="left")



