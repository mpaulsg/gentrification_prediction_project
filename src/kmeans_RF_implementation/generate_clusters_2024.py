# generate_clusters_2024.py

import pandas as pd
import geopandas as gpd
import joblib
from shapely import wkt


# =====================================================
# CONFIGURACIÓ
# =====================================================

INPUT_2024 = "data/rf/variables_2024_rf.csv"

CLUSTERS_2023 = "data/kmeans/dataset_clusters.csv"

SCALER_FILE = "data/kmeans/models/scaler.pkl"

PCA_FILE = "data/kmeans/models/pca.pkl"

KMEANS_FILE = "data/kmeans/models/kmeans_model.pkl"


# =====================================================
# MAIN
# =====================================================

def main():

    print("Llegint dades 2024...")

    df_2024 = pd.read_csv(
        INPUT_2024
    )

    print("Carregant models...")

    scaler = joblib.load(
        SCALER_FILE
    )

    pca = joblib.load(
        PCA_FILE
    )

    kmeans = joblib.load(
        KMEANS_FILE
    )

    # -----------------------------------------
    # Variables utilitzades al PCA
    # -----------------------------------------

    pca_features = list(
        scaler.feature_names_in_
    )

    print(
        "\nVariables PCA:"
    )

    print(
        pca_features
    )

    # -----------------------------------------
    # Escalat
    # -----------------------------------------

    X_scaled = scaler.transform(
        df_2024[pca_features]
    )

    # -----------------------------------------
    # PCA original
    # -----------------------------------------

    X_pca = pca.transform(
        X_scaled
    )

    pc_columns = [
        f"PC{i+1}"
        for i in range(
            X_pca.shape[1]
        )
    ]

    pc_df = pd.DataFrame(
        X_pca,
        columns=pc_columns
    )

    pc_df["Barri"] = (
        df_2024["Barri"]
    )

    # -----------------------------------------
    # KMEANS original
    # -----------------------------------------

    pc_df["Cluster_2024"] = (
        kmeans.predict(X_pca)
    )

    print(
        "\nDistribució de clusters 2024:"
    )

    print(
        pc_df["Cluster_2024"]
        .value_counts()
    )

    # -----------------------------------------
    # Dataset 2023
    # -----------------------------------------

    clusters_df = pd.read_csv(
        CLUSTERS_2023
    )

    # -----------------------------------------
    # Comparació
    # -----------------------------------------

    comparison_df = (
        clusters_df
        .merge(
            pc_df[
                [
                    "Barri",
                    "Cluster_2024"
                ]
            ],
            on="Barri",
            how="left"
        )
    )

    comparison_df.rename(
        columns={
            "Cluster": "Cluster_2023"
        },
        inplace=True
    )

    comparison_df["Canvi_cluster"] = (
        comparison_df["Cluster_2023"]
        !=
        comparison_df["Cluster_2024"]
    ).astype(int)

    # -----------------------------------------
    # Export CSV
    # -----------------------------------------

    comparison_df.to_csv(
        "data/rf/comparacio_clusters_20-23_2024.csv",
        index=False
    )

    # -----------------------------------------
    # Export GEOJSON
    # -----------------------------------------

    if "geometria_wgs84" in comparison_df.columns:

        comparison_df["geometry"] = (
            comparison_df["geometria_wgs84"]
            .apply(wkt.loads)
        )

        comparison_gdf = gpd.GeoDataFrame(
            comparison_df,
            geometry="geometry",
            crs="EPSG:4326"
        )

        comparison_gdf.to_file(
            "data/rf/comparacio_clusters_20-23_2024.geojson",
            driver="GeoJSON"
        )

        print(
            "\nGeoJSON generat."
        )

    print(
        "\nFitxers generats:"
    )

    print(
        "data/rf/comparacio_clusters_20-23_2024.csv"
    )

    print(
        "data/rf/comparacio_clusters_20-23_2024.geojson"
    )

    print(
        f"\nBarris que canvien de cluster: "
        f"{comparison_df['Canvi_cluster'].sum()}"
    )


if __name__ == "__main__":
    main()