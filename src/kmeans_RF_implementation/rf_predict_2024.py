# rf_predict_2024.py

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)

# =====================================================
# CONFIGURACIÓ
# =====================================================

INPUT_FILE = "data/processed/master_dataset_rf.csv"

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
# DATASET D'ENTRENAMENT
# =====================================================

def build_temporal_dataset(
    df,
    target_variable,
    train_until=2022
):

    rows = []

    for barri in df["Barri"].unique():

        subset = (
            df[df["Barri"] == barri]
            .sort_values("Any")
        )

        subset = subset[
            subset["Any"] <= train_until
        ]

        for i in range(len(subset) - 1):

            current_row = subset.iloc[i]
            next_row = subset.iloc[i + 1]

            row = {}

            for feature in FEATURES:
                row[feature] = current_row[feature]

            row["target"] = next_row[target_variable]

            rows.append(row)

    return pd.DataFrame(rows)


# =====================================================
# TEST 2023
# =====================================================

def build_test_dataset(
    df,
    target_variable
):

    rows = []

    for barri in df["Barri"].unique():

        row_2022 = df[
            (df["Barri"] == barri)
            &
            (df["Any"] == 2022)
        ]

        row_2023 = df[
            (df["Barri"] == barri)
            &
            (df["Any"] == 2023)
        ]

        if row_2022.empty or row_2023.empty:
            continue

        row = row_2022.iloc[0][FEATURES].to_dict()

        row["target"] = (
            row_2023.iloc[0][target_variable]
        )

        rows.append(row)

    return pd.DataFrame(rows)


# =====================================================
# VALIDACIÓ
# =====================================================

def validate_variable(
    df,
    target_variable
):

    train_df = build_temporal_dataset(
        df,
        target_variable,
        train_until=2022
    )

    test_df = build_test_dataset(
        df,
        target_variable
    )

    X_train = train_df[FEATURES]
    y_train = train_df["target"]

    X_test = test_df[FEATURES]
    y_test = test_df["target"]

    rf = RandomForestRegressor(
        n_estimators=500,
        random_state=42
    )

    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)

    r2 = r2_score(
        y_test,
        y_pred
    )

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = root_mean_squared_error(
        y_test,
        y_pred
    )

    print("\n" + "=" * 50)
    print(target_variable)
    print("=" * 50)

    print(f"R²   = {r2:.4f}")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")

    return {
        "Variable": target_variable,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse
    }


# =====================================================
# ENTRENAMENT FINAL
# =====================================================

def train_final_model(
    df,
    target_variable
):

    train_df = build_temporal_dataset(
        df,
        target_variable,
        train_until=2023
    )

    X = train_df[FEATURES]
    y = train_df["target"]

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42
    )

    model.fit(X, y)

    return model


# =====================================================
# GENERACIÓ DEL 2024
# =====================================================

def predict_2024(df):

    prediction_rows = []

    models = {}

    print("\nVALIDACIÓ 2023")

    metrics = []

    for variable in FEATURES:

        metrics.append(
            validate_variable(
                df,
                variable
            )
        )

        models[variable] = (
            train_final_model(
                df,
                variable
            )
        )

    metrics_df = pd.DataFrame(metrics)

    print("\nRESUM GLOBAL")

    print(metrics_df)

    print(
        "\nR² mig:",
        metrics_df["R2"].mean()
    )

    data_2023 = (
        df[df["Any"] == 2023]
        .copy()
    )

    for _, row in data_2023.iterrows():

        pred_row = {
            "Barri": row["Barri"],
            "Any": 2024
        }

        X_pred = pd.DataFrame(
            [row[FEATURES]]
        )

        for variable in FEATURES:

            pred_row[variable] = (
                models[variable]
                .predict(X_pred)[0]
            )

        prediction_rows.append(
            pred_row
        )

    return (
        pd.DataFrame(prediction_rows),
        metrics_df
    )


# =====================================================
# MAIN
# =====================================================

def main():

    print("Llegint dades...")

    df = pd.read_csv(
        INPUT_FILE
    )

    predictions_2024, metrics_df = (
        predict_2024(df)
    )

    predictions_2024.to_csv(
        "data/rf/variables_2024_rf.csv",
        index=False
    )

    metrics_df.to_csv(
        "data/rf/rf_validation_metrics.csv",
        index=False
    )

    print("\nFitxers generats:")

    print(
        "- data/rf/variables_2024_rf.csv"
    )

    print(
        "- data/rf/rf_validation_metrics.csv"
    )


if __name__ == "__main__":
    main()