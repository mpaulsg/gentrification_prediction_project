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
from sklearn.preprocessing import StandardScaler
from src.kmeans_RF_implementation.pca_analysis import compute_changes_2020_2023

# Variables
MIN_K = 2
MAX_K = 10
SCALER = "data/kmeans/models/scaler.pkl"
GENTRIFICATION_VARIABLES = [
    "Edat_mitjana",
    "Estudis_superiors_%",
    "PreuLloguer_m2",
    "PreuVenda_m2",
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


def analyze_centroids(model, df):
    """
    Analitza els centroides dels clústers en l'espai PCA.
    Args:
        model (KMeans): Model K-Means entrenat.
        df (DF): Dataset utilitzat per entrenar el model.
    Returns:
        pd.DataFrame: Centroides de cada clúster.
    """

    # Noms de les components principals
    feature_columns = [col for col in df.columns
                            if col not in ["Barri", "Cluster"]]

    # Obtenim els centroides
    centroids_df = pd.DataFrame(model.cluster_centers_, columns=feature_columns)

    # Afegim el número de clúster
    centroids_df.insert(0, "Cluster", range(model.n_clusters))

    # Desem els resultats
    output_file = "data/kmeans/cluster_centroids.csv"
    centroids_df.to_csv(output_file, index=False)

    return centroids_df


def plot_cluster_centroids(model, clustered_df):
    """
    Representa els barris i els centroides dels clústers sobre les dues primeres
    components principals.
    Args:
        model (KMeans): Model K-Means entrenat.
        clustered_df (DF): Dataset amb les components principals i la columna 
                            Cluster.
    """

    # Recuperem les components principals
    feature_columns = [ col for col in clustered_df.columns
                        if col not in ["Barri", "Cluster", "geometria_wgs84"]]

    pc1, pc2 = feature_columns[:2]
    plt.figure(figsize=(9, 7))

    # Representem els barris de cada clúster
    for cluster in sorted(clustered_df["Cluster"].unique()):

        # Agrupem per clústers
        subset = clustered_df[ clustered_df["Cluster"] == cluster]

        plt.scatter(subset[pc1], subset[pc2], label=f"Clúster {cluster}", 
                    alpha=0.6, s=45)

    # Representem els centroides
    centroids = model.cluster_centers_

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=250,
        c="black",
        edgecolors="white",
        linewidths=1.5,
        label="Centroides",
        zorder=10
    )

    plt.xlabel(pc1)
    plt.ylabel(pc2)
    plt.title("Representació dels clústers i els seus centroides")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("data/kmeans/cluster_centroids.png", dpi=300)

    plt.close()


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


def plot_cluster_sizes(df):
    """
    Genera un gràfic de barres amb el nombre de barris
    que pertanyen a cada clúster.
    Args:
        df (DF): Dataset amb la columna Cluster.
    """

    # Calculem el nombre de barris per clúster
    cluster_sizes = (df["Cluster"].value_counts().sort_index())

    # Generem el gràfic
    plt.figure(figsize=(8, 5))

    bars = plt.bar(cluster_sizes.index.astype(str), cluster_sizes.values,
                    color="steelblue")

    # Afegim el nombre de barris sobre cada barra
    for bar in bars:
        height = bar.get_height()

        plt.text(bar.get_x() + bar.get_width() / 2,
            height,
            str(int(height)),
            ha="center",
            va="bottom")

    plt.xlabel("Clúster")
    plt.ylabel("Nombre de barris")
    plt.title("Mida dels clústers")
    plt.tight_layout()

    # Desem el gràfic
    output_file = "data/kmeans/cluster_sizes.png"

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\nGràfic de mida dels clústers desat a: {output_file}")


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
    Calcula el Gentrification Score de cada clúster utilitzant
    els mateixos increments i escalador que el PCA.
    Args:
        clustered_df (DF): DataFrame amb Barri i Cluster.
        original_df_path (str): Ruta al dataset original amb dades anuals.
    Returns:
        pd.DataFrame: Perfil dels clústers amb el Gentrification Score.
    """

    # Carreguem les dades originals
    df_original = pd.read_csv(original_df_path)

    # Calculem els mateixos increments que al PCA
    delta_df = compute_changes_2020_2023(df_original)

    # Recuperem l'escalador original
    scaler = joblib.load(SCALER)

    # Utilitzem exactament les variables del PCA
    feature_columns = list(scaler.feature_names_in_)

    # Estandarditzem els increments
    scaled_values = scaler.transform(delta_df[feature_columns])

    scaled_df = pd.DataFrame(scaled_values, columns=feature_columns,
                                index=delta_df.index)

    # Recuperem el barri com a columna
    scaled_df = scaled_df.reset_index()

    # Afegim els clústers
    scaled_df = scaled_df.merge(clustered_df[["Barri", "Cluster"]],
                                on="Barri", how="inner", validate="one_to_one")

    # Calculem el perfil mitjà de cada clúster
    profile_df = (scaled_df.groupby("Cluster")[feature_columns]
                            .mean().reset_index())

    # Calculem el Gentrification Score
    profile_df["GentrificationScore"] = (profile_df[feature_columns].sum(axis=1))

    # Ordenem els clústers segons el score
    profile_df = (profile_df.sort_values("GentrificationScore")
                            .reset_index(drop=True))

    # Assignem els nivells de gentrificació
    labels = ["Baixa", "Moderada", "Alta", "Molt alta"]

    if len(profile_df) != 4:
        raise ValueError("S'esperaven exactament quatre clústers.")

    profile_df["Nivell_Gentrificacio"] = labels

    # Desem els resultats
    output_file = "data/kmeans/cluster_gentrification_scores.csv"

    profile_df.to_csv(output_file, index=False)
    print(profile_df[["Cluster", "GentrificationScore", "Nivell_Gentrificacio"]])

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


    # Carregar dataset PCA
    df = pd.read_csv(pca_dataset_path)
    X = df.drop(columns=["Barri"])

    # Elbow + Silhouette
    k_values, inertias, silhouettes = evaluate_k_values(X)

    # Gràfics d'avaluació
    plot_elbow(k_values, inertias)
    plot_silhouette(k_values, silhouettes)

    # Seleccionar el nombre de clústers
    print("\nRevisa els gràfics d'Elbow i Silhouette.")

    user_input = input("\nIntrodueix el valor de k (Enter per utilitzar k=4): ")

    if user_input.strip() == "":
        optimal_k = 4
    else:
        optimal_k = int(user_input)

    # Aplicar K-Means
    model, clustered_df = apply_kmeans(df, optimal_k)

    # Analitzar els centroides
    analyze_centroids(model, df)

    # Representar els centroides
    plot_cluster_centroids(model, clustered_df)

    # Afegir geometria
    clustered_df = add_geometry(clustered_df)

    # Mostrar el nombre de barris per clúster
    show_cluster_summary(clustered_df)

    # Representar la mida dels clústers
    plot_cluster_sizes(clustered_df)

    # Guardar els resultats
    save_generated_dataset(clustered_df)

    # Generar el Gentrification Score
    generate_gentrification_score(clustered_df, original_df_path)

    # Guardar el model
    joblib.dump(model, "data/kmeans/models/kmeans_model.pkl")