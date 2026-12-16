"""
rf_predict_2027.py

Predicció dels valors de les variables de gentrificació dels barris
de Barcelona per a l'any 2027 mitjançant Random Forest Regressor.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)

FEATURES = [
    "Edat_mitjana",
    "Estudis_superiors_%",
    "PreuLloguer_m2",
    "PreuVenda_m2",
    "Espectadors_1000hab",
    "Restaurants_1000hab",
    "Immigrants_1000hab"
]

### Generem un dataset amb dades a partir del 2015

# Funcions auxiliars #
def normalize_variables(df):
    """
    Normalitza les variables de recompte per cada 1000 habitants.
    Args:
        df (DF): DataFrame mestre.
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


def cap_outliers(df):
    """
    Limita els valors extrems de les variables numèriques als percentils 1 i 99.
    Args:
        df (DF): Dataframe sobre el qual es vol aplicar la limitació d'outliers.
    Returns:
        pd.DataFrame:Dataframe amb els valors extrems truncats.
    """

    numeric_columns = df.select_dtypes(include=["number"]).columns

    for col in numeric_columns:
        if col == "Any":
            continue

        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def convert_columns_to_int(df):
    """
    Converteix a enter les columnes definides a 'integer_columns'.
    Args:
        df (DF): Dataframe a modificar.
    Returns:
        pd.DataFrame: Dataframe amb les columnes especificades convertides a 
                        enter.
    """

    # Columnes que han de ser de tipus int
    integer_columns = [
        "Any",
        "Nombre_espectadors_teatre",
        "Nombre_hotels",
        "Nombre_instalacions_esportives",
        "Nombre_restaurants",
        "Nombre_immigrants",
        "Nombre_habitants",
        "Nombre_obres",
        "Nombre_obres_TP",
        "Nombre_parcs",
        "Nombre_vehicles"]
    
    # Columnes del DF
    existing_columns = [col for col in integer_columns if col in df.columns]

    for col in existing_columns:
        df[col] = (pd.to_numeric(df[col], errors="coerce")
                     .fillna(0).astype(int))

    return df

# Generació del dataset
def generacio_dataset_20152023(full_dataset):
    """
    Carrega i prepara el dataset anual dels barris per al període 2015-2023, 
    aplicant neteja, tractament d'outliers, normalització de variables i 
    selecció de columnes.
    Args:
        df (DF): Dataframe amb totes les dades 2015.2023.
    Returns:
        pd.DataFrame: Dataframe processat i llest per a l'anàlisi o la 
            construcció de models predictius.
    """

    df = pd.read_csv(full_dataset, sep=",")
    # Omplim els valors nuls
    df = df.fillna(0)
    df = df[(df["Any"] >= 2015) & (df["Any"] <= 2023)].copy()

    # Apliquem winsorització al percentil 1%-99%
    df = cap_outliers(df)

    # Normalitzem les columnes de recompte per cada 1000 habitants
    df = normalize_variables(df)

    # Limitem a cinc valors decimals
    numeric_columns = df.select_dtypes(include=["float64", "float32"]).columns
    df[numeric_columns] = df[numeric_columns].round(5)

    # Forcem determinades columnes a enter
    df = convert_columns_to_int(df)
    df = (df.sort_values(["Barri", "Any"]).reset_index(drop=True))
    df.drop(
        columns=["Sense_estudis_%",
                 "Estudis_basics_%",
                 "Hotels_1000hab",
                 "Nombre_habitants",
                 "Obres_1000hab",
                 "Obres_TP_1000hab",
                 "Esport_1000hab",
                 "Parcs_1000hab",
                 "Vehicles_1000hab"], inplace=True)

    return df

#############
# PREDICCIÓ #
#############

def build_temporal_dataset(df, target_variable, train_until=2022):
    """
    Genera un dataset temporal per predir el valor d'una variable l'any següent 
    a partir de les característiques de l'any actual de cada barri.
    Args:
        df (DF): Dataframe a modificar.
    Returns:
        pd.DataFrame: Dataframe amb les columnes especificades.
    """

    rows = []

    # Iteració per barri i any
    for barri in df["Barri"].unique():
        subset = (df[df["Barri"] == barri].sort_values("Any"))

        subset = subset[subset["Any"] <= train_until]

        # Descartem els anys superiors al límit
        for i in range(len(subset) - 1):
            # Recorrem les files de dos en dos (any actual i any següent)
            current_row = subset.iloc[i]
            next_row = subset.iloc[i + 1]
            row = {}

            for feature in FEATURES:
                row[feature] = current_row[feature]

            # Guardem les variables
            row["target"] = next_row[target_variable]
            rows.append(row)

    return pd.DataFrame(rows)


# FEM UNA COMPROVACIÓ PER L'ANY 2023 #

def build_test_dataset(df, target_variable):
    """
    Construeix el conjunt de test utilitzant les dades de 2022 com a predictors 
    i el valor real de la variable objectiu el 2023 com a target.
    Args:
        df (DF): Dataframe amb les dades històriques dels barris.
        target_variable (str): Nom de la variable que es vol predir.
    Returns:
        pd.DataFrame: Dataframe de test amb les features i la columna 'target'.
    """

    rows = []

    # Iteració per barri
    for barri in df["Barri"].unique():
        # Busquem la fila per l'any 2022
        row_2022 = df[(df["Barri"] == barri) & (df["Any"] == 2022)]
        
        # Busquem la fila per l'any 2023
        row_2023 = df[(df["Barri"] == barri) & (df["Any"] == 2023)]

        if row_2022.empty or row_2023.empty:
            continue
        
        # Agafem les features del 2022 com a variable d'entrada
        row = row_2022.iloc[0][FEATURES].to_dict()
        # Variables del 2023 com a valor a predir
        row["target"] = (
            row_2023.iloc[0][target_variable]
        )
        rows.append(row)

    return pd.DataFrame(rows)


def validate_variable(df, target_variable):
    """
    Entrena i avalua un model Random Forest per predir una variable objectiu a 
    partir de les dades històriques dels barris.
    Args:
        df (DF): Dataframe amb les dades històriques dels barris.
        target_variable (str): Nom de la variable que es vol predir.
    Returns:
        dict: Diccionari amb el nom de la variable i les mètriques
                d'avaluació del model (R², MAE i RMSE).
    """

    # Construcció d'un dataset d'entrenament
    train_df = build_temporal_dataset(df, target_variable, train_until=2022)

    # Construcció d'un dataset de test
    test_df = build_test_dataset(df, target_variable)

    # Separem les dades en conjunts d'entrenament i de test
    X_train = train_df[FEATURES]
    y_train = train_df["target"]

    X_test = test_df[FEATURES]
    y_test = test_df["target"]

    # Entrenem un RandomForest amb 500 estimadors
    rf = RandomForestRegressor(n_estimators=500, random_state=42)
    rf.fit(X_train, y_train)

    # Prediccions sobre el conjunt de test
    y_pred = rf.predict(X_test)

    # Avaluació
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    # Mostra per pantalla dels resultats
    print("\n" + "=" * 50)
    print(target_variable)
    print("=" * 50)

    print(f"R²   = {r2:.4f}")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")

    return {"Variable": target_variable, "R2": r2, "MAE": mae, "RMSE": rmse}


# Entrenament final del model
def train_final_model(df, target_variable):
    """
    Entrena el model final de Random Forest utilitzant totes les dades 
    disponibles fins a 2023 per a una variable objectiu determinada.
    Args:
        df (DF): Dataframe amb les dades històriques dels barris.
        target_variable (str): Nom de la variable que es vol predir.
    Returns:
        RandomForestRegressor: Model entrenat i preparat per generar
                                prediccions sobre noves dades.
    """

    # Generació del dataset temporal d'entrenament amb dades fins el 2023
    train_df = build_temporal_dataset(df, target_variable, train_until=2023)

    # Divisió de les dades en variables explicatives i objectiu
    X = train_df[FEATURES]
    y = train_df["target"]

    # Generació del model Random Forest Regressor amb 500 estimadors
    model = RandomForestRegressor(n_estimators=500, random_state=42)

    # Entrenem el model
    model.fit(X, y)
    return model


# Generació de les variables pel 2024
def predict_until_year(df, target_year=2027):
    """
    Genera prediccions anuals de les variables de gentrificació utilitzant 
    Random Forest Regressor de manera recursiva.
    Args:
        df (DF): Dataset històric dels barris.
        target_year (int): Últim any que es vol predir.
    Returns:
        tuple:
            - pd.DataFrame: Prediccions anuals per barri.
            - pd.DataFrame: Mètriques de validació.
    """

    models = {}
    metrics = []

    print("\nVALIDACIÓ 2023")

    # Validació i entrenament dels models
    for variable in FEATURES:
        metrics.append(validate_variable(df, variable))
        models[variable] = train_final_model(df, variable)

    metrics_df = pd.DataFrame(metrics)

    print("\nRESUM GLOBAL validació 2023")
    print(metrics_df)
    print("\nR² mig:", metrics_df["R2"].mean())

    # Dades inicials del 2023
    current_data = df[df["Any"] == 2023].copy()

    all_predictions = []

    # Predicció recursiva fins a l'any indicat
    for year in range(2024, target_year + 1):

        print(f"\nGenerant prediccions per al {year}")
        prediction_rows = []

        for _, row in current_data.iterrows():

            pred_row = {"Barri": row["Barri"], "Any": year}
            X_pred = pd.DataFrame([row[FEATURES]])

            # Predicció de totes les variables
            for variable in FEATURES:
                pred_row[variable] = (models[variable].predict(X_pred)[0])

            prediction_rows.append(pred_row)

        # Dataset amb les prediccions de l'any actual
        predictions_year = pd.DataFrame(prediction_rows)

        all_predictions.append(predictions_year)

        # Les prediccions passen a ser les entrades
        # de l'any següent
        current_data = predictions_year.copy()

    predictions_df = pd.concat(all_predictions, ignore_index=True)

    return predictions_df, metrics_df

# MAIN
def predicting_variables(full_dataset, target_year=2027):
    """
    Genera prediccions anuals de les variables de gentrificació
    fins a l'any especificat i guarda un CSV per cada any.
    Args:
        full_dataset (str): Path al dataset històric.
        target_year (int): Últim any de predicció.
    """

    print("Generem un dataset amb variables del 2015 al 2023")

    df = generacio_dataset_20152023(full_dataset)
    predictions, metrics_df = predict_until_year(df, target_year=target_year)

    # Guardem les prediccions de cada any en un CSV diferent
    for year in range(2024, target_year + 1):

        predictions_year = predictions[predictions["Any"] == year].copy()
        output_path = f"data/rf/variables_{year}_rf.csv"
        predictions_year.to_csv(output_path, index=False)
        print(f"Fitxer generat: {output_path}")

    # Guardem les mètriques de validació
    metrics_df.to_csv("data/rf/rf_validation_metrics.csv", index=False)
    print("\nPrediccions generades correctament!")