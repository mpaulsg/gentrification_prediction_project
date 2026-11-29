import pandas as pd
from src.data_process.utils import normalize_neighborhood_name

def add_neighborhood_geometry(
    df,
    geometry_file="data/raw/BarcelonaCiutat_Barris.csv"
):
    """
    Afegeix la geometria WGS84 de cada barri al dataframe.
    """

    geometry_df = pd.read_csv(
        geometry_file,
        encoding="utf-8"
    )

    geometry_df["nom_barri"] = (
        geometry_df["nom_barri"]
        .apply(normalize_neighborhood_name)
    )

    geometry_df = (
        geometry_df[
            ["nom_barri", "geometria_wgs84"]
        ]
        .rename(
            columns={
                "nom_barri": "Barri"
            }
        )
        .drop_duplicates(subset=["Barri"])
    )

    return df.merge(
        geometry_df,
        on="Barri",
        how="left"
    )



