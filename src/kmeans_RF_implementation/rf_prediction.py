# forecast_clusters_2024.py

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

# =====================================================
# CONFIGURACIÓ
# =====================================================

INPUT_FILE = "master_dataset.csv"

N_CLUSTERS = 3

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
# PREDICCIÓ 2024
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

            values = subset.sort_values("Any")[variable].values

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
# PCA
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

    train_pcs = pca.fit_transform(X_train)

    pred_pcs = pca.transform(X_pred)

    train_pc_df = pd.DataFrame(
        train_pcs,
        columns=["PC1", "PC2", "PC3", "PC4", "PC5"]
    )

    pred_pc_df = pd.DataFrame(
        pred_pcs,
        columns=["PC1", "PC2", "PC3", "PC4", "PC5"]
    )

    train_pc_df["Barri"] = train_increment["Barri"].values
    pred_pc_df["Barri"] = pred_increment["Barri"].values

    return train_pc_df, pred_pc_df


# =====================================================
# KMEANS
# =====================================================

def create_clusters(train_pc_df):

    X = train_pc_df[
        ["PC1", "PC2", "PC3", "PC4", "PC5"]
    ]

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=42,
        n_init=20
    )

    train_pc_df["cluster"] = kmeans.fit_predict(X)

    return train_pc_df


# =====================================================
# RANDOM FOREST
# =====================================================

def train_rf(train_pc_df):

    X = train_pc_df[
        ["PC1", "PC2", "PC3", "PC4", "PC5"]
    ]

    y = train_pc_df["cluster"]

    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced"
    )

    rf.fit(X, y)

    return rf


# =====================================================
# MAIN
# =====================================================

def main():

    print("Llegint dades...")

    df = pd.read_csv(INPUT_FILE)

    print("Predient valors 2024...")

    pred_2024 = predict_2024(df)

    print("Calculant increments històrics...")

    train_increment = calculate_increments(
        df,
        2020,
        2023
    )

    print("Calculant increments 2020-2024...")

    extended_df = pd.concat(
        [df, pred_2024],
        ignore_index=True
    )

    pred_increment = calculate_increments(
        extended_df,
        2020,
        2024
    )

    print("Executant PCA...")

    train_pc_df, pred_pc_df = build_pca(
        train_increment,
        pred_increment
    )

    print("Executant KMeans...")

    train_pc_df = create_clusters(
        train_pc_df
    )

    print("Entrenant Random Forest...")

    rf = train_rf(train_pc_df)

    print("Classificant barris 2024...")

    pred_pc_df["cluster_2024"] = rf.predict(
        pred_pc_df[
            ["PC1", "PC2", "PC3", "PC4", "PC5"]
        ]
    )

    importance = pd.DataFrame({
        "PC": ["PC1", "PC2", "PC3", "PC4", "PC5"],
        "Importance": rf.feature_importances_
    })

    print("\nImportància components:")
    print(
        importance.sort_values(
            "Importance",
            ascending=False
        )
    )

    train_pc_df.to_csv(
        "clusters_2023.csv",
        index=False
    )

    pred_pc_df.to_csv(
        "clusters_2024_predits.csv",
        index=False
    )

    pred_2024.to_csv(
        "valors_estimats_2024.csv",
        index=False
    )

    print("\nFitxers generats:")
    print(" - valors_estimats_2024.csv")
    print(" - clusters_2023.csv")
    print(" - clusters_2024_predits.csv")


if __name__ == "__main__":
    main()