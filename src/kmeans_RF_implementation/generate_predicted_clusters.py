"""
generate_predicted_clusters.py

A partir de les prediccions generades pels factors d'un any determinat
i els models guardats, es generen els clústers corresponents.

Permet generar els clústers per als anys 2024-2027.
"""

import pandas as pd
import geopandas as gpd
import joblib
from shapely import wkt


# Models originals
SCALER_FILE = "data/kmeans/models/scaler.pkl"
PCA_FILE = "data/kmeans/models/pca.pkl"
KMEANS_FILE = "data/kmeans/models/kmeans_model.pkl"


def generation_pred_clusters(master_dataset, predictions, clusters_original, year):
    """
    Genera els clústers de gentrificació per a un any determinat
    utilitzant els models originals de PCA i K-Means.
    Args:
        master_dataset (str): Path al dataset amb les dades originals.
        predictions (str): Path al CSV amb les variables predites.
        clusters_original (str): Path al dataset amb els clústers originals.
        year (int): Any per al qual es generen els clústers.
    """

    print(f"\nGENERACIÓ DE CLÚSTERS {year}")
    print("=" * 50)

    # Llegim les dades originals
    print("Llegint dades originals")
    master_df = pd.read_csv(master_dataset)

    # Llegim les prediccions de l'any corresponent
    print(f"Llegint prediccions {year}")
    pred_df = pd.read_csv(predictions)

    # Comprovem que les prediccions corresponen a l'any indicat
    if "Any" in pred_df.columns:
        pred_df = pred_df[pred_df["Any"] == year].copy()

    if pred_df.empty:
        raise ValueError(f"No s'han trobat prediccions per a l'any {year}")

    # Carreguem els models originals
    print("Carregant models originals")

    scaler = joblib.load(SCALER_FILE)
    pca = joblib.load(PCA_FILE)
    kmeans = joblib.load(KMEANS_FILE)

    # Variables utilitzades per generar els PCs
    pca_features = list(scaler.feature_names_in_)

    # Recuperem les dades originals del 2020
    base_2020 = (master_df[master_df["Any"] == 2020]
                            [["Barri"] + pca_features].copy())

    # Calculem els increments entre 2020 i l'any de predicció
    merged = pred_df.merge(base_2020, on="Barri", how="inner",
                            suffixes=(f"_{year}", "_2020"))

    if merged.empty:
        raise ValueError(
            "No hi ha barris coincidents entre les prediccions "
            "i les dades originals del 2020."
        )

    increment_df = pd.DataFrame()
    increment_df["Barri"] = merged["Barri"]

    for feature in pca_features:
        increment_df[feature] = (merged[f"{feature}_{year}"]
                                    - merged[f"{feature}_2020"])

    # Resum dels increments
    print(f"\nResum increments 2020-{year}:")
    print(increment_df[pca_features].describe())

    # ========== PCA ==========

    # Apliquem el mateix escalat original
    X_scaled = scaler.transform(increment_df[pca_features])

    # Apliquem el mateix PCA original
    X_pca = pca.transform(X_scaled)
    pc_columns = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    pca_df = pd.DataFrame(X_pca, columns=pc_columns)
    pca_df["Barri"] = increment_df["Barri"].values

    # Resum del PCA
    print(f"\nResum PCs {year}:")
    print(pca_df[pc_columns].describe())

    # ========== K-MEANS ==========

    # Apliquem el mateix model K-Means original
    cluster_column = f"Cluster_{year}"
    pca_df[cluster_column] = kmeans.predict(X_pca)

    print(f"\nDistribució clústers {year}:")
    print(pca_df[cluster_column].value_counts())

    # ========== COMPARACIÓ DE CLÚSTERS ==========

    # Llegim els clústers originals
    clusters_df = pd.read_csv(clusters_original)

    # Afegim els clústers de l'any predit
    comparison_df = clusters_df.merge(pca_df[["Barri", cluster_column]],
                                        on="Barri", how="left")

    comparison_df.rename(columns={"Cluster": "Cluster_original"}, inplace=True)

    # Comprovem que tots els barris tenen un clúster predit
    if comparison_df[cluster_column].isna().any():
        missing = comparison_df.loc[
            comparison_df[cluster_column].isna(), "Barri"].tolist()

        raise ValueError(f"Barris sense clúster predit per al {year}: {missing}")

    # Identifiquem els barris que canvien de clúster
    comparison_df["Canvi_cluster"] = (comparison_df["Cluster_original"]
                                    != comparison_df[cluster_column]).astype(int)
    canvis = comparison_df[comparison_df["Canvi_cluster"] == 1]

    print(f"\nBARRIS AMB CANVI DE CLÚSTER ({year})")
    print("=" * 50)

    for _, row in canvis.iterrows():

        print(
            f"{row['Barri']}: "
            f"{row['Cluster_original']} -> "
            f"{row[cluster_column]}"
        )

    print(f"\nTotal de canvis: {len(canvis)}")

    # Col·loquem els dos clústers junts
    cols = comparison_df.columns.tolist()

    cols.remove("Cluster_original")
    cols.remove(cluster_column)

    idx_barri = cols.index("Barri")

    new_cols = (cols[:idx_barri + 1] + ["Cluster_original", cluster_column]
                                     + cols[idx_barri + 1:])
    comparison_df = comparison_df[new_cols]



    # Paths dels fitxers de sortida
    csv_path = (f"data/rf/comparacio_clusters_original_{year}.csv")

    geojson_path = (f"data/rf/comparacio_clusters_original_{year}.geojson")

    # Exportem a CSV
    comparison_df.to_csv(csv_path, index=False)

    # Convertim la geometria a format GeoDataFrame
    comparison_df["geometry"] = (comparison_df["geometria_wgs84"]
                                    .apply(wkt.loads))
    comparison_gdf = gpd.GeoDataFrame(comparison_df, geometry="geometry",
                                        crs="EPSG:4326")

    # Exportem a GeoJSON
    comparison_gdf.to_file(geojson_path, driver="GeoJSON")

    # Resum final
    print(f"\nRESUM CLÚSTERS {year}")
    print("=" * 50)

    print("\nCanvis de clúster:")
    print(comparison_df["Canvi_cluster"].value_counts())

    print(f"\nBarris que canvien: {comparison_df['Canvi_cluster'].sum()}")

    print("\nFitxers generats:")
    print(csv_path)
    print(geojson_path)

    # Ens guardem el registre de canvis de clúster per analitzar els resultats
    txt_path = "data/rf/historic_canvis_clusters.txt"
    # Sobreescrivim el fitxer en començar pel 2024
    # i afegim els resultats dels anys següents
    mode = "w" if year == 2024 else "a"

    with open(txt_path, mode, encoding="utf-8") as file:

        file.write(f"\n{'=' * 50}\n")
        file.write(f"CANVIS DE CLÚSTER - ANY {year}\n")
        file.write(f"{'=' * 50}\n\n")

        file.write(f"Total de barris que canvien: {len(canvis)}\n\n")

        if canvis.empty:
            file.write("Cap barri canvia de clúster.\n")

        else:
            for _, row in canvis.iterrows():

                cluster_original = int(row["Cluster_original"])
                cluster_predicted = int(row[cluster_column])

                file.write(
                    f"{row['Barri']}: "
                    f"Clúster {cluster_original} -> "
                    f"Clúster {cluster_predicted}\n"
                )

    print(f"Registre de canvis actualitzat: {txt_path}")