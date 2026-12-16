"""
dashboard.py

Desenvolupament d'un dashboard interactiu amb Streamlit per visualitzar
i analitzar les variables socioeconòmiques i els nivells de gentrificació
dels barris de Barcelona.
"""

import streamlit as st
import geopandas as gpd
import pandas as pd
import plotly.express as px


#   Configuració de la pàgina #
st.set_page_config(page_title="Anàlisi dels Barris de Barcelona", 
                   layout="wide")

st.title("Predicció de la gentrificació i els seus factors - Barcelona")


# Datasets 
DATASETS = {

    "Factors de gentrificació":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/processed/master_dataset_geo.geojson",

    "Clusters de gentrificació 2020 a 2023":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/kmeans/dataset_clusters_2020-2023.geojson",

    "Comparació clusters 2020-2023 i 2027":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/rf/comparacio_clusters_original_2027.geojson"
}


# Càrrega de les dades
def load_dataset(url):
    return gpd.read_file(url)

# Barra lateral
st.sidebar.header("Filtres")

# Selecció del dataset a representar
dataset_option = st.sidebar.selectbox("Dataset", list(DATASETS.keys()))
dataset = load_dataset(DATASETS[dataset_option])


# Transformació del dataset de comparació 
if dataset_option == "Comparació clusters 2020-2023 i 2027":

    rows = []

    # Iteració pel files
    for _, row in dataset.iterrows():

        base = row.drop(labels=["Cluster_original", "Cluster_2027", 
                                "Canvi_cluster"],
                        errors="ignore").to_dict()

        # Dades 2023
        row_2023 = base.copy()
        row_2023["Any"] = 2023
        row_2023["Cluster"] = row["Cluster_original"]

        # Dades 2027
        row_2027 = base.copy()
        row_2027["Any"] = 2027
        row_2027["Cluster"] = row["Cluster_2027"]

        rows.append(row_2023)
        rows.append(row_2027)

    dataset = gpd.GeoDataFrame(rows, geometry="geometry", crs=dataset.crs)


    
# Representació dels factors de gentrificació
if dataset_option == "Factors de gentrificació":

    # Definició dels factors
    variables = ["Estudis_superiors_%",
                 "Espectadors_1000hab",
                 "Esport_1000hab",
                 "Restaurants_1000hab",
                 "Edat_mitjana",
                 "Immigrants_1000hab",
                 "Nombre_habitants",
                 "Renda_mitjana",
                 "Obres_1000hab",
                 "Obres_TP_1000hab",
                 "Parcs_1000hab",
                 "PreuLloguer_m2",
                 "PreuVenda_m2",
                 "Vehicles_1000hab"]

else:
    variables = ["Cluster"]

# Selector de variables a la barra lateral
variable = st.sidebar.selectbox("Variable", variables)

# Selector de barris a la barra lateral
barri = st.sidebar.selectbox("Barri", sorted(dataset["Barri"].unique()))


# Filtra amb barra lliscant per l'any
if "Any" in dataset.columns:
    anys_disponibles = sorted(dataset["Any"].unique())

    any_seleccionat = st.sidebar.slider("Any", 
                                        min_value=int(min(anys_disponibles)),
                                        max_value=int(max(anys_disponibles)),
                                        value=int(max(anys_disponibles)))

    # DAtaset filtrat per any
    df_filtrat = dataset[dataset["Any"] == any_seleccionat].copy()
    hover_columns = ["Any"] + variables

else:
    df_filtrat = dataset.copy()
    hover_columns = variables


# Generació del mapa
if dataset_option in [
    "Clusters de gentrificació 2020 a 2023",
    "Comparació clusters 2020-2023 i 2027"]:
    fig = px.choropleth_map(df_filtrat,
                            geojson=df_filtrat.geometry,
                            locations=df_filtrat.index,
                            color=df_filtrat["Cluster"].astype(str),
                            hover_name="Barri",
                            hover_data=hover_columns,
                            center={"lat": 41.3874, "lon": 2.1686},
                            zoom=10.5,
                            color_discrete_map={"0": "#C22020",
                                                "1": "#5EC962",
                                                "2": "#FDE725",
                                                "3": "#FF7F0E"})
    fig.update_layout(showlegend=False)

else:
    fig = px.choropleth_map(df_filtrat,
                            geojson=df_filtrat.geometry,
                            locations=df_filtrat.index,
                            color=variable,
                            hover_name="Barri",
                            hover_data=hover_columns,
                            center={"lat": 41.3874, "lon": 2.1686},
                            zoom=10.5,
                            color_continuous_scale="Viridis")


# Marquem el barri seleccionat sobre el mapa
df_barri_seleccionat = df_filtrat[df_filtrat["Barri"] == barri]

for geom in df_barri_seleccionat.geometry:
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy

        fig.add_scattermap(lon=list(x),
                           lat=list(y),
                           mode="lines",
                           line=dict(color="black", width=3),
                           showlegend=False)

    # Afegim linies una sobre l'altra
    elif geom.geom_type == "MultiPolygon":
        for poly in geom.geoms:
            x, y = poly.exterior.xy
            fig.add_scattermap(lon=list(x),
                               lat=list(y),
                               mode="lines",
                               line=dict(color="black", width=3),
                               showlegend=False)

fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, use_container_width=True)


# Cas de la representació dels factors de gentrificació
if dataset_option == "Factors de gentrificació":

    df_barri = (dataset[dataset["Barri"] == barri].sort_values("Any"))

    fig2 = px.line(df_barri, 
                   x="Any",
                   y=variable,
                   markers=True,
                   title=f"Evolució temporal de {variable} a {barri}")

    fig2.update_xaxes(tickmode="linear", dtick=1)
    col1, col2, col3 = st.columns([3, 2, 1])

    with col1:
        st.plotly_chart(fig2, use_container_width=True)
        st.subheader(f"Variables corresponents a {barri}" )
        st.dataframe(df_barri[["Any"] + variables], use_container_width=True)


# Representació dels clústers obtinguts a partir de les dades 2020 a 2023
elif dataset_option == "Clusters de gentrificació 2020 a 2023":
    cluster_labels = {0: "Molt alta",
                      3: "Alta",
                      1: "Moderada",
                      2: "Baixa"}


    df_barri = dataset[dataset["Barri"] == barri]
    st.subheader(f"Informació del barri: {barri}")
    cluster_actual = int(df_barri.iloc[0]["Cluster"])

    nivell_gentrificacio = cluster_labels.get(cluster_actual, 
                                              f"Cluster {cluster_actual}")
    st.metric("Nivell de gentrificació", nivell_gentrificacio)

    st.dataframe(df_barri[["Barri", "Cluster"]], use_container_width=True)

    st.subheader(f"Altres barris del cluster {cluster_actual}")

    barris_cluster = dataset[dataset["Cluster"] == cluster_actual
                             ][["Barri"]].sort_values("Barri")

    st.dataframe(barris_cluster, use_container_width=True)


# Generació mapa de la comparació dels clústers de 2023 - 2027
elif dataset_option == "Comparació clusters 2020-2023 i 2027":

    df_barri = (dataset[dataset["Barri"] == barri].sort_values("Any"))

    st.subheader(f"Evolució del clúster de {barri}")

    st.dataframe(df_barri[["Barri", "Any", "Cluster"]], 
                 use_container_width=True)

    cluster_2023 = int(df_barri[df_barri["Any"] == 2023]["Cluster"].iloc[0])

    cluster_2027 = int( df_barri[df_barri["Any"] == 2027]["Cluster"].iloc[0])

    cluster_labels = {
        0: "Molt alta",
        3: "Alta",
        1: "Moderada",
        2: "Baixa"
    }

    nivell_2023 = cluster_labels.get(cluster_2023, "Desconegut")
    nivell_2027 = cluster_labels.get(cluster_2027, "Desconegut")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Nivell de gentrificació 2020-2023", nivell_2023)

    with col2:
        st.metric("Nivell de gentrificació 2024", nivell_2027)

    with col3:
        st.metric(
            "Canvi",
            "Sí" if cluster_2023 != cluster_2027 else "No"
        )

    if cluster_2023 != cluster_2027:
        st.success("El barri canvia de cluster entre 2020-2023 i 2027.")

    else:
        st.info("El barri manté el mateix cluster entre 2020-2023 i 2027.")