# generate_clusters_2024.py

import pandas as pd
import geopandas as gpd
import joblib

from shapely import wkt


# =====================================================
# CONFIGURACIÓ
# =====================================================

MASTER_DATASET = "data/processed/master_dataset_rf.csv"

PREDICTIONS_2024 = "data/rf/variables_2024_rf.csv"

CLUSTERS_2023 = "data/kmeans/dataset_clusters.csv"

SCALER_FILE = "data/kmeans/models/scaler.pkl"

PCA_FILE = "data/kmeans/models/pca.pkl"

KMEANS_FILE = "data/kmeans/models/kmeans_model.pkl"


# =====================================================
# MAIN
# =====================================================

def main():

    print("Llegint dades originals...")

    master_df = pd.read_csv(
        MASTER_DATASET
    )

    print("Llegint prediccions 2024...")

    pred_2024 = pd.read_csv(
        PREDICTIONS_2024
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

    pca_features = list(
        scaler.feature_names_in_
    )

    print("\nVariables PCA:")

    print(pca_features)

    # =================================================
    # RECUPERAR DADES 2020
    # =================================================

    base_2020 = (
        master_df[
            master_df["Any"] == 2020
        ][["Barri"] + pca_features]
        .copy()
    )

    # =================================================
    # CALCULAR INCREMENTS 2020-2024
    # =================================================

    merged = pred_2024.merge(
        base_2020,
        on="Barri",
        how="inner",
        suffixes=("_2024", "_2020")
    )

    increment_df = pd.DataFrame()

    increment_df["Barri"] = (
        merged["Barri"]
    )

    for feature in pca_features:

        increment_df[feature] = (
            merged[f"{feature}_2024"]
            -
            merged[f"{feature}_2020"]
        )

    print("\nResum increments:")

    print(
        increment_df[
            pca_features
        ].describe()
    )

    # =================================================
    # SCALER ORIGINAL
    # =================================================

    X_scaled = scaler.transform(
        increment_df[pca_features]
    )

    # =================================================
    # PCA ORIGINAL
    # =================================================

    X_pca = pca.transform(
        X_scaled
    )

    pc_columns = [
        f"PC{i+1}"
        for i in range(
            X_pca.shape[1]
        )
    ]

    pca_df = pd.DataFrame(
        X_pca,
        columns=pc_columns
    )

    pca_df["Barri"] = (
        increment_df["Barri"]
    )

    # =================================================
    # DIAGNÒSTIC PCA
    # =================================================

    print("\nResum PCs 2024:")

    print(
        pca_df[
            pc_columns
        ].describe()
    )

    # =================================================
    # KMEANS ORIGINAL
    # =================================================

    pca_df["Cluster_2024"] = (
        kmeans.predict(X_pca)
    )

    print("\nDistribució clusters 2024:")

    print(
        pca_df[
            "Cluster_2024"
        ].value_counts()
    )

    # =================================================
    # DATASET CLUSTERS 2023
    # =================================================

    clusters_df = pd.read_csv(
        CLUSTERS_2023
    )

    # =================================================
    # COMPARACIÓ
    # =================================================

    comparison_df = (
        clusters_df
        .merge(
            pca_df[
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
            "Cluster": "Cluster_original"
        },
        inplace=True
    )

    comparison_df["Canvi_cluster"] = (
        comparison_df["Clusters_original"]
        !=
        comparison_df["Cluster_2024"]
    ).astype(int)

    # Posar els dos clusters junts
    cols = comparison_df.columns.tolist()

    cols.remove("Cluster_original")
    cols.remove("Cluster_2024")

    # Inserir-los darrere de Barri
    idx_barri = cols.index("Barri")

    new_cols = (
        cols[:idx_barri + 1]
        + ["Cluster_original", "Cluster_2024"]
        + cols[idx_barri + 1:]
    )

    comparison_df = comparison_df[new_cols]

    comparison_df.to_csv(
        "data/rf/comparacio_clusters_original_2024.csv",
        index=False
    )

    # =================================================
    # EXPORT CSV
    # =================================================

    comparison_df.to_csv(
        "data/rf/comparacio_clusters_original_2024.csv",
        index=False
    )

    # =================================================
    # EXPORT GEOJSON
    # =================================================

    if "geometria_wgs84" in comparison_df.columns:

        comparison_df["geometry"] = (
            comparison_df[
                "geometria_wgs84"
            ].apply(wkt.loads)
        )

        comparison_gdf = gpd.GeoDataFrame(
            comparison_df,
            geometry="geometry",
            crs="EPSG:4326"
        )

        comparison_gdf.to_file(
            "data/rf/comparacio_clusters_original_2024.geojson",
            driver="GeoJSON"
        )

    # =================================================
    # RESUM FINAL
    # =================================================

    print("\nCanvis de cluster:")

    print(
        comparison_df[
            "Canvi_cluster"
        ].value_counts()
    )

    print(
        f"\nBarris que canvien: "
        f"{comparison_df['Canvi_cluster'].sum()}"
    )

    print("\nFitxers generats:")

    print(
        "data/rf/comparacio_clusters_original_2024.csv"
    )

    print(
        "data/rf/comparacio_clusters_original_2024.geojson"
    )


if __name__ == "__main__":
    main()