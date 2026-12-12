"""
generate_clusters_2024.py

A partir de les prediccions generades pels factors pel 2024 i els models 
guardats es generen els clústers pel 2024.

"""

import pandas as pd
import geopandas as gpd
import joblib
from shapely import wkt

# Models
SCALER_FILE = "data/kmeans/models/scaler.pkl"
PCA_FILE = "data/kmeans/models/pca.pkl"
KMEANS_FILE = "data/kmeans/models/kmeans_model.pkl"

def generation_2024_clusters(master_dataset, predictions_2024, clusters_2023):
    """
    Funció que genera els clústers per l'any 2024.
    Args:
        master_dataset: DataFrame amb les dades preprocessades pels anys 2020-2023
        predictions_2024: DataFrame amb els factors estimats per l'any 2024.
        clusters_2023: DataFrame amb els clústers generats pels anys 2020-2023
    """

    print("Llegint dades originals")
    master_df = pd.read_csv(master_dataset)

    print("Llegint prediccions 2024")
    pred_2024 = pd.read_csv(predictions_2024)

    print("Carregant models utilitzats en la generació dels clústers originals")
    scaler = joblib.load(SCALER_FILE)
    pca = joblib.load(PCA_FILE)
    kmeans = joblib.load(KMEANS_FILE)

    # Variables utilitzades per generar els PCs
    pca_features = list(scaler.feature_names_in_)

    # Recuperem les dades de cada variable per l'any 2020
    base_2020 = (
        master_df[master_df["Any"] == 2020][["Barri"] + pca_features].copy())


    # Calculem els increments patits per les variables entre 2020 i 2024
    merged = pred_2024.merge(base_2020, on="Barri", how="inner", 
                             suffixes=("_2024", "_2020"))

    increment_df = pd.DataFrame()
    increment_df["Barri"] = (merged["Barri"])

    for feature in pca_features:
        increment_df[feature] = (merged[f"{feature}_2024"] -
                                  merged[f"{feature}_2020"])
    # Print per pantalla de info dels increments
    print("\nResum increments:")
    print(increment_df[pca_features].describe())

    ### PCA ###
    # Apliquem el mateix escalat aplicat pel cas 2020-2023
    X_scaled = scaler.transform(increment_df[pca_features])

    # Apliquem el mateix PCA aplicat pel cas 2020-2023
    X_pca = pca.transform(X_scaled)
    pc_columns = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    pca_df = pd.DataFrame(X_pca, columns=pc_columns)
    pca_df["Barri"] = (increment_df["Barri"])

    # Resum per pantalla del PCA aplicat
    print("\nResum PCs 2024:")
    print(pca_df[pc_columns].describe())


    ### K-MEANS ###
    # Apliquem el matieix model K-MEans aplicat pel cas 2020-2023
    pca_df["Cluster_2024"] = (kmeans.predict(X_pca))
    print("\nDistribució clusters 2024:")
    print(pca_df["Cluster_2024"].value_counts())


    # Generem un dataset que inclou els clústers del 2023
    clusters_df = pd.read_csv(clusters_2023)

    comparison_df = (clusters_df.merge(pca_df[["Barri", "Cluster_2024"]], 
                                       on="Barri", how="left"))
    comparison_df.rename(columns={"Cluster": "Cluster_original"},inplace=True)

    comparison_df["Canvi_cluster"] = (comparison_df["Cluster_original"] 
                                      != comparison_df["Cluster_2024"] 
                                      ).astype(int)

    canvis = comparison_df[comparison_df["Cluster_original"] 
                           != comparison_df["Cluster_2024"]]
    print("\nBARRIS AMB CANVI DE CLÚSTER")
    print("=" * 50)
    for _, row in canvis.iterrows():
        print(f"{row['Barri']}:  {row['Cluster_original']} -> "
              f"{row['Cluster_2024']}")
    print(f"\nTotal de canvis: {len(canvis)}")

    # Posar els dos clusters junts
    cols = comparison_df.columns.tolist()
    cols.remove("Cluster_original")
    cols.remove("Cluster_2024")
    # Inserir-los darrere de Barri
    idx_barri = cols.index("Barri")

    new_cols = (cols[:idx_barri + 1] + ["Cluster_original", "Cluster_2024"] 
                + cols[idx_barri + 1:])
    comparison_df = comparison_df[new_cols]
    comparison_df.to_csv("data/rf/comparacio_clusters_original_2024.csv", 
                         index=False)

    # Exportem a CSV i a GEOJSON
    comparison_df.to_csv("data/rf/comparacio_clusters_original_2024.csv", 
                         index=False)

    comparison_df["geometry"] = (comparison_df["geometria_wgs84"]
                                 .apply(wkt.loads))
    comparison_gdf = gpd.GeoDataFrame(comparison_df, geometry="geometry", 
                                      crs="EPSG:4326")
    comparison_gdf.to_file("data/rf/comparacio_clusters_original_2024.geojson",
                            driver="GeoJSON")

    # Resum dels resultats
    print("\nCanvis de cluster:")
    print(comparison_df["Canvi_cluster"].value_counts())
    print(f"\nBarris que canvien: {comparison_df['Canvi_cluster'].sum()}")
    print("\nFitxers generats:")
    print("data/rf/comparacio_clusters_original_2024.csv")
    print("data/rf/comparacio_clusters_original_2024.geojson")
