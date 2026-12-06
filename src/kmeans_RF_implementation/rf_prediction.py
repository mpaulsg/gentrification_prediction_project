# forecast_clusters_2024.py

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely import wkt
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score



# =====================================================
# CONFIGURACIÓ
# =====================================================

MASTER_DATASET = "data/processed/master_dataset.csv"

CLUSTERS_DATASET = "data/kmeans/dataset_clusters.csv"

FEATURES = [
    "Edat_mitjana",
    "Estudis_superiors_%",
    "PreuLloguer_m2",
    "PreuVenta_m2",
    "Espectadors_1000hab",
    "Esport_1000hab",
    "Restaurants_1000hab",
    "Immigrants_1000hab"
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

def transform_with_saved_models(pred_increment):

    scaler = joblib.load(
        "data/kmeans/models/scaler.pkl"
    )

    pca = joblib.load(
        "data/kmeans/models/pca.pkl"
    )

    pca_features = list(
        scaler.feature_names_in_
    )

    X_pred = scaler.transform(
        pred_increment[pca_features]
    )

    pred_pcs = pca.transform(X_pred)

    n_components = pred_pcs.shape[1]

    columns = [
        f"PC{i+1}"
        for i in range(n_components)
    ]

    pred_pc_df = pd.DataFrame(
        pred_pcs,
        columns=columns
    )

    pred_pc_df["Barri"] = (
        pred_increment["Barri"].values
    )

    return pred_pc_df


# =====================================================
# RANDOM FOREST
# =====================================================

def train_random_forest(clusters_df):

    pc_columns = [
        c
        for c in clusters_df.columns
        if c.startswith("PC")
    ]

    X = clusters_df[pc_columns]
    y = clusters_df["Cluster"]

    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced"
    )

    cv_scores = cross_val_score(
        rf,
        X,
        y,
        cv=5
    )

    print("\nCross Validation Accuracy")
    print(cv_scores)

    print(
        f"\nMitjana CV: "
        f"{cv_scores.mean():.3f}"
    )

    rf.fit(X, y)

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
    pred_2024.describe()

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

    print(
        "Transformant amb PCA original..."
    )

    pred_pc_df = (
        transform_with_saved_models(
            pred_increment
        )
    )

    pc_columns = [
        c for c in pred_pc_df.columns
        if c.startswith("PC")
    ]

    print("\nResum PCs 2024")
    print(
        pred_pc_df[pc_columns]
        .describe()
    )

    print("\nResum PCs entrenament")
    print(
        clusters_df[pc_columns]
        .describe()
    )
    # -----------------------------------------
    # Random Forest
    # -----------------------------------------

    print("Entrenant Random Forest...")

    rf = train_random_forest(
        clusters_df
    )

    pc_columns = [
        c
        for c in pred_pc_df.columns
        if c.startswith("PC")
    ]

    X_pred = pred_pc_df[pc_columns]

    pred_pc_df["Cluster_2024"] = rf.predict(
        X_pred
    )

    probs = rf.predict_proba(X_pred)

    pred_pc_df["Confiança"] = (
        probs.max(axis=1)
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
        "PC": pc_columns,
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