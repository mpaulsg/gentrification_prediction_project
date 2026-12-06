# forecast_clusters_2024.py

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely import wkt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier


# =====================================================
# CONFIGURACIÓ
# =====================================================

MASTER_DATASET = "data/processed/master_dataset.csv"

CLUSTERS_DATASET = "data/kmeans/dataset_clusters.csv"

FEATURES = [
    "Edat_mitjana",
    "Sense_estudis_%",
    "Estudis_basics_%",
    "Estudis_superiors_%",
    "Nombre_habitants",
    "Renda_mitjana",
    "PreuLloguer_m2",
    "PreuVenta_m2"
]


# =====================================================
# PREDICCIÓ VARIABLES 2024
# =====================================================

def predict_2024(df):

    years = np.array([2020, 2021, 2022, 2023]).reshape(-1, 1)

    prediction_rows = []

    for barri in df["Barri"].unique():

        subset = df[df["Barri"] == barri].copy()

        row = {
            "Barri": barri,
            "Any": 2024
        }

        for variable in FEATURES:

            values = (
                subset
                .sort_values("Any")[variable]
                .values
            )

            if len(values) != 4:
                continue

            model = LinearRegression()

            model.fit(years, values)

            prediction = model.predict([[2024]])[0]

            row[variable] = prediction

        prediction_rows.append(row)

    return pd.DataFrame(prediction_rows)


# =====================================================
# INCREMENTS
# =====================================================

def calculate_increments(df, start_year, end_year):

    start = (
        df[df["Any"] == start_year]
        .set_index("Barri")
    )

    end = (
        df[df["Any"] == end_year]
        .set_index("Barri")
    )

    increment_df = pd.DataFrame(index=start.index)

    for variable in FEATURES:

        increment_df[variable] = (
            end[variable] - start[variable]
        )

    increment_df.reset_index(inplace=True)

    return increment_df


# =====================================================
# PCA 2024
# =====================================================

def build_pca(train_increment, pred_increment):

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train_increment[FEATURES]
    )

    X_pred = scaler.transform(
        pred_increment[FEATURES]
    )

    pca = PCA(n_components=5)

    pca.fit(X_train)

    pred_pcs = pca.transform(X_pred)

    pred_pc_df = pd.DataFrame(
        pred_pcs,
        columns=["PC1", "PC2", "PC3", "PC4", "PC5"]
    )

    pred_pc_df["Barri"] = pred_increment["Barri"].values

    return pred_pc_df


# =====================================================
# RANDOM FOREST
# =====================================================

def train_random_forest(clusters_df):

    X_train = clusters_df[
        ["PC1", "PC2", "PC3", "PC4", "PC5"]
    ]

    y_train = clusters_df["Cluster"]

    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced"
    )

    rf.fit(X_train, y_train)

    return rf


# =====================================================
# MAIN
# =====================================================

def main():

    print("Llegint master dataset...")

    df = pd.read_csv(MASTER_DATASET)

    print("Llegint clusters existents...")

    clusters_df = pd.read_csv(CLUSTERS_DATASET)

    # -----------------------------------------
    # Predicció de variables per al 2024
    # -----------------------------------------

    print("Predient valors 2024...")

    pred_2024 = predict_2024(df)

    pred_2024.to_csv(
        "valors_estimats_2024.csv",
        index=False
    )

    # -----------------------------------------
    # Increment històric
    # -----------------------------------------

    print("Calculant increment 2020-2023...")

    train_increment = calculate_increments(
        df,
        2020,
        2023
    )

    # -----------------------------------------
    # Increment projectat
    # -----------------------------------------

    print("Calculant increment 2020-2024...")

    extended_df = pd.concat(
        [df, pred_2024],
        ignore_index=True
    )

    pred_increment = calculate_increments(
        extended_df,
        2020,
        2024
    )

    # -----------------------------------------
    # PCA
    # -----------------------------------------

    print("Calculant PCs del 2024...")

    pred_pc_df = build_pca(
        train_increment,
        pred_increment
    )

    # -----------------------------------------
    # Random Forest
    # -----------------------------------------

    print("Entrenant Random Forest...")

    rf = train_random_forest(
        clusters_df
    )

    pred_pc_df["Cluster_2024"] = rf.predict(
        pred_pc_df[
            ["PC1", "PC2", "PC3", "PC4", "PC5"]
        ]
    )

    # -----------------------------------------
    # Dataset comparatiu
    # -----------------------------------------

    comparison_df = pred_pc_df.merge(
        clusters_df[
            [
                "Barri",
                "Cluster",
                "geometria_wgs84"
            ]
        ],
        on="Barri",
        how="left"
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
    # Importància de variables
    # -----------------------------------------

    importance = pd.DataFrame({
        "PC": [
            "PC1",
            "PC2",
            "PC3",
            "PC4",
            "PC5"
        ],
        "Importance": rf.feature_importances_
    })

    print("\nImportància components:")
    print(
        importance.sort_values(
            by="Importance",
            ascending=False
        )
    )

    # -----------------------------------------
    # Exportació
    # -----------------------------------------

    pred_pc_df.to_csv(
        "data/rf/clusters_2024_predits.csv",
        index=False
    )

    comparison_df.to_csv(
        "data/rf/comparacio_clusters_2023_2024.csv",
        index=False
    )
    # Convertir WKT a geometria
    comparison_df["geometry"] = (
        comparison_df["geometria_wgs84"]
        .apply(wkt.loads)
    )
    # Crear GeoDataFrame
    comparison_gdf = gpd.GeoDataFrame(
        comparison_df,
        geometry="geometry",
        crs="EPSG:4326"
    )
    # Export GeoJSON
    comparison_gdf.to_file(
        "data/rf/comparacio_clusters_2023_2024.geojson",
        driver="GeoJSON"
    )

    importance.to_csv(
        "data/rf/importancia_components.csv",
        index=False
    )

    print("\nFitxers generats:")
    print(" - valors_estimats_2024.csv")
    print(" - clusters_2024_predits.csv")
    print(" - comparacio_clusters_2023_2024.csv")
    print(" - importancia_components.csv")
    print(" - comparacio_clusters_2023_2024.geojson")


if __name__ == "__main__":
    main()