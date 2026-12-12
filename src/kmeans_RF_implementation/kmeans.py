"""
kmeans_analysis.py

Aplica K-Means sobre el dataset PCA.

"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import joblib
from shapely import wkt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Variables
MIN_K = 2
MAX_K = 10
SCALER = "data/kmeans/models/scaler.pkl"
GENTRIFICATION_VARIABLES = [
    "Edat_mitjana",
    "Estudis_superiors_%",
    "PreuLloguer_m2",
    "PreuVenta_m2",
    "Espectadors_1000hab",
    "Restaurants_1000hab",
    "Immigrants_1000hab",
]


def evaluate_k_values(X):
    """
    Calcula la inèrcia (Elbow) i el Silhouette Score per diferents valors de k.
    Args:
        X: DataFrame que conté els PC
    Returns:
        tuple
    """

    k_values = []
    inertias = []
    silhouettes = []

    print("\n===== RESULTATS =====\n")

    for k in range(MIN_K, MAX_K + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)

        labels = model.fit_predict(X)
        inertia = model.inertia_
        silhouette = silhouette_score(X, labels)        

        k_values.append(k)
        inertias.append(inertia)
        silhouettes.append(silhouette)

        print(
            f"k={k:2d} | "
            f"inertia={inertia:.2f} | "
            f"silhouette={silhouette:.3f}"
        )

    return (k_values, inertias, silhouettes)


def plot_elbow(k_values, inertias):
    """
    Mostra el gràfic Elbow Method.
    Args:
        k_values (list): Llista amb els nombres de clústers considerats.
        inertias (list): Llista amb les inercies corresponents a cada valor de k
    """

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertias, marker="o", linewidth=2)

    plt.xlabel("Nombre de clústers (k)")
    plt.ylabel("Inèrcia")

    plt.title("Mètode del colze")
    plt.xticks(k_values)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("data/kmeans/metode_colze.png")


def plot_silhouette(k_values, silhouettes):
    """
    Mostra el gràfic de Silhouette.
    Args:
        k_values (list): Llista amb els nombres de clústers considerats.
        silhouettes (list): Llista amb els coeficients de Silhouette
                            corresponents a cada valor de k.
    """

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, silhouettes, marker="o", linewidth=2, color="green")

    plt.xlabel("Nombre de clústers (k)")
    plt.ylabel("Silhouette Score")

    plt.title("Silhouette Score")
    plt.xticks(k_values)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("data/kmeans/silhouette_score.png")


def apply_kmeans(df, k=4):
    """
    Aplica K-Means amb el valor de k seleccionat.
    Args:
        df (DF): Dataset amb les variables utilitzades
                           per aplicar l'algorisme K-Means.
        k (int): Nombre de clústers que es volen generar.
                 Per defecte, k=4.
    """

    X = df.drop(columns=["Barri"]) 

    model = KMeans(n_clusters=k, random_state=42, n_init=20)

    df_result = df.copy()
    df_result["Cluster"] = (model.fit_predict(X))

    return model, df_result

def add_geometry(clusters_df):
    """
    Afegeix la geometria dels barris al dataset de clústers.
    Args:
        clusters_df (DF): Dataset que conté el valor del clúster corresponent 
            a cada barri.
    Returns:
        pd.DataFrame
    """
    # Generem un DF amb la geometriad els barris i ens quedem les columnes que 
    # ens interessen
    geometry_df = pd.read_csv("data/raw/BarcelonaCiutat_Barris.csv", sep=",")
    geometry_df = geometry_df[["nom_barri", "geometria_wgs84"]]
    
    # Fem un merge amb el dataset de clústers i eliminem la columna redundant
    result_df = clusters_df.merge(geometry_df, left_on="Barri",
                                  right_on="nom_barri", how="left")
    result_df.drop(columns=["nom_barri"], inplace=True)

    return result_df


def show_cluster_summary(df):
    """
    Mostra el nombre de barris per clúster.
    Args:
        df (DF): Dataset final amb tota la informació dels clústers generats.
    """

    print("\n===== RESUM CLÚSTERS =====\n")

    counts = (df["Cluster"].value_counts().sort_index())

    for cluster, count in counts.items():

        print(f"Cluster {cluster}: {count} barris")


def save_generated_dataset(df):
    """
    Desa el resultat final en CSV i GeoJSON.
    Args:
        df (DF): Dataset final amb tota la informació dels clústers generats.
    """
    # CSV
    csv_output = "data/kmeans/dataset_clusters_2020-2023.csv"
    df.to_csv(csv_output, index=False)
    print(f"\nCSV desat a: {csv_output}")

    # GeoJSON
    geojson_output = "data/kmeans/dataset_clusters_2020-2023.geojson"
    geo_df = df.copy()
    geo_df["geometry"] = geo_df["geometria_wgs84"].apply(wkt.loads)
    geo_gdf = gpd.GeoDataFrame(geo_df, geometry="geometry", crs="EPSG:4326")
    geo_gdf.to_file(geojson_output, driver="GeoJSON")

    print(f"GeoJSON desat a: {geojson_output}")


def generate_gentrification_score(clustered_df, original_df_path):
    """
    Calcula un Gentrification Score per cada clúster.
    Args:
        clustered_df (DF): DataFrame amb Barri i Cluster.
        original_df_path (str): Path al dataset original d'increments.
    Returns:
        pd.DataFrame
    """
    # Carreguem dataset original
    df_original = pd.read_csv(original_df_path)
    df_original = df_original[df_original["Any"] == 2023]

    # Afegim el cluster de cada barri
    df_original = df_original.merge(clustered_df[["Barri", "Cluster"]], 
                                    on="Barri", how="inner")

    # Ens quedem només les variables i el cluster
    profile_df = (df_original.groupby("Cluster")[GENTRIFICATION_VARIABLES] 
                  .mean().reset_index() )

    # Recuperem l'scaler utilitzat abans del PCA
    scaler = joblib.load(SCALER)
    print(scaler.feature_names_in_)
    scaled_values = scaler.transform(profile_df[GENTRIFICATION_VARIABLES])
    scaled_df = pd.DataFrame(scaled_values, columns=GENTRIFICATION_VARIABLES)

    # Score global del clúster
    profile_df["GentrificationScore"] = (scaled_df.sum(axis=1))

    # Ordenem de menys a més gentrificat
    profile_df = profile_df.sort_values("GentrificationScore"
                    ).reset_index(drop=True)

    # Etiquetes interpretables
    labels = ["Baixa", "Moderada", "Alta", "Molt alta"]

    profile_df["Nivell_Gentrificacio"] = labels[:len(profile_df)]
    output_file = ("data/kmeans/cluster_gentrification_scores.csv" )
    profile_df.to_csv(output_file, index=False)

    print(profile_df[
        ["Cluster", "GentrificationScore", "Nivell_Gentrificacio"]])

    print(f"\nResultats desats a: {output_file}")

    return profile_df


def execute_kmeans(pca_dataset_path, original_df_path):
    """
    Funicó que actua com a main de generació dels clústers.
        Args:
            pca_dataset_path(str): Path al dataset amb totes les variables 
                postprocessades, dades entre 2020 i 2023.
            original_df_path (str): Path al dataset original d'increments.
    """

    # Carregar dataset PCA i elimina els barris
    df = pd.read_csv(pca_dataset_path)
    X = df.drop(columns=["Barri"]) 

    # Elbow + Silhouette
    (k_values, inertias, silhouettes) = evaluate_k_values(X)

    # Gràfics
    plot_elbow(k_values, inertias)

    plot_silhouette(k_values, silhouettes)

    # Decidir el millor k
    print("\nRevisa els gràfics d'Elbow i Silhouette.")
    user_input = input("\nIntrodueix el valor de k (Enter per utilitzar k=4): ")
    if user_input.strip() == "":
        optimal_k = 4
    else:
        optimal_k = int(user_input)


    # Aplicar KMeans definitiu
    model,clustered_df = apply_kmeans(df, optimal_k)

    # Afegir la geometria dels barris
    clustered_df = add_geometry(clustered_df)

    # Resum clústers
    show_cluster_summary(clustered_df)

    # Guardar resultat
    save_generated_dataset(clustered_df)

    # Generem el gentrifiaction score
    generate_gentrification_score(clustered_df, original_df_path)

    # Guardem també el model
    joblib.dump(model, "data/kmeans/models/kmeans_model.pkl")