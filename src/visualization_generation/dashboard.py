"""
dashboard.py

Dashboard interactiu per visualitzar els factors socioeconòmics i els nivells
observats i predits de gentrificació dels barris de Barcelona.
"""

import pandas as pd
import geopandas as gpd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Anàlisi dels Barris de Barcelona", layout="wide")
st.title("Predicció de la gentrificació i els seus factors - Barcelona")

BASE_URL = (
    "https://raw.githubusercontent.com/mpaulsg/"
    "gentrification_prediction_project/refs/heads/main/")

FACTORS = "Factors de gentrificació"
ORIGINAL = "Clústers de gentrificació 2020 a 2023"
COMPARACIO = "Comparació de clústers 2020-2023 i prediccions 2024-2027"

DATASETS = {
    FACTORS: BASE_URL + "data/processed/master_dataset_geo.geojson",
    ORIGINAL: BASE_URL + "data/kmeans/dataset_clusters_2020-2023.geojson"}

PREDICTION_URLS = {
    year: BASE_URL + f"data/rf/comparacio_clusters_original_{year}.geojson"
    for year in range(2024, 2028)}

#CLUSTER_LABELS = {0: "Moderada", 3: "Alta", 1: "Baixa", 2: "Molt alta"}
#CLUSTER_COLORS = {"0": "#C22020", "1": "#5EC962", "2": "#FDE725", "3": "#FF7F0E"}
CLUSTER_LABELS = {0: "Moderada", 1: "Alta", 2: "Baixa"}
CLUSTER_COLORS = {"1": "#C22020", "2": "#5EC962", "0": "#FDE725"}


FACTOR_VARIABLES = [
    "Estudis_superiors_%", "Espectadors_1000hab", "Esport_1000hab",
    "Restaurants_1000hab", "Edat_mitjana", "Immigrants_1000hab",
    "Nombre_habitants", "Renda_mitjana", "Obres_1000hab",
    "Obres_TP_1000hab", "Parcs_1000hab", "PreuLloguer_m2",
    "PreuVenda_m2", "Vehicles_1000hab"]


@st.cache_data(show_spinner=False)
def load_dataset(url):
    return gpd.read_file(url)


def level(cluster):
    if pd.isna(cluster):
        return "Sense dades"
    return CLUSTER_LABELS.get(int(cluster), f"Clúster {int(cluster)}")


def load_comparisons():
    """Carrega els quatre GeoJSON i prepara una fila per barri i any."""
    frames = []
    original = None
    for year, url in PREDICTION_URLS.items():
        df = load_dataset(url)
        required = {"Barri", "Cluster_original", f"Cluster_{year}", "geometry"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Fitxer {year}: falten columnes {sorted(missing)}")
        if df["Barri"].duplicated().any():
            raise ValueError(f"Fitxer {year}: hi ha barris duplicats")
        if df[["Cluster_original", f"Cluster_{year}"]].isna().any().any():
            raise ValueError(f"Fitxer {year}: hi ha clústers sense valor")

        if original is None:
            original = df[["Barri", "Cluster_original", "geometry"]].copy()
            original["Any"] = 2023
            original["Cluster"] = original["Cluster_original"].astype(int)
            original["Tipus"] = "Original (2020-2023)"
            frames.append(original[["Barri", "Any", "Cluster", "Tipus", "geometry"]])
        else:
            reference = original.set_index("Barri")["Cluster_original"]
            current = df.set_index("Barri")["Cluster_original"]
            if set(reference.index) != set(current.index) or not reference.sort_index().equals(current.sort_index()):
                raise ValueError(f"Fitxer {year}: els clústers originals no coincideixen")

        annual = df[["Barri", f"Cluster_{year}", "geometry"]].copy()
        annual = annual.rename(columns={f"Cluster_{year}": "Cluster"})
        annual["Any"] = year
        annual["Cluster"] = annual["Cluster"].astype(int)
        annual["Tipus"] = "Predicció"
        frames.append(annual[["Barri", "Any", "Cluster", "Tipus", "geometry"]])

    result = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), 
                              geometry="geometry", crs=frames[0].crs)
    result["Nivell"] = result["Cluster"].map(level)
    return result


st.sidebar.header("Filtres")
dataset_option = st.sidebar.selectbox("Dataset", [FACTORS, ORIGINAL, COMPARACIO])

try:
    if dataset_option == COMPARACIO:
        dataset = load_comparisons()
    else:
        dataset = load_dataset(DATASETS[dataset_option])
except Exception as exc:
    st.error(f"No s'han pogut carregar les dades: {exc}")
    st.stop()

variables = [v for v in FACTOR_VARIABLES if v in dataset.columns] if dataset_option == FACTORS else ["Cluster"]
variable = st.sidebar.selectbox("Variable", variables)
barri = st.sidebar.selectbox("Barri", sorted(dataset["Barri"].dropna().unique()))

if dataset_option == COMPARACIO:
    available_years = sorted(dataset["Any"].unique().tolist())
    any_seleccionat = st.sidebar.select_slider(
        "Any", options=available_years, value=available_years[-1]
    )
elif "Any" in dataset.columns:
    available_years = sorted(dataset["Any"].dropna().astype(int).unique().tolist())
    any_seleccionat = st.sidebar.slider(
        "Any", min_value=min(available_years), max_value=max(available_years),
        value=max(available_years)
    )
else:
    any_seleccionat = None

df_filtrat = dataset[dataset["Any"] == any_seleccionat].copy() if any_seleccionat is not None else dataset.copy()
if df_filtrat.empty:
    st.warning("No hi ha dades per a l'any seleccionat.")
    st.stop()

hover_columns = (["Any"] if "Any" in df_filtrat.columns else []) + variables
if dataset_option == COMPARACIO:
    hover_columns += ["Nivell", "Tipus"]

if dataset_option != FACTORS:
    fig = px.choropleth_map(
        df_filtrat, geojson=df_filtrat.geometry, locations=df_filtrat.index,
        color=df_filtrat["Cluster"].astype(str), hover_name="Barri",
        hover_data=hover_columns, center={"lat": 41.3874, "lon": 2.1686},
        zoom=10.5, color_discrete_map=CLUSTER_COLORS,
        category_orders={"color": ["0", "3", "1", "2"]},
    )
    fig.update_layout(showlegend=False)
else:
    fig = px.choropleth_map(
        df_filtrat, geojson=df_filtrat.geometry, locations=df_filtrat.index,
        color=variable, hover_name="Barri", hover_data=hover_columns,
        center={"lat": 41.3874, "lon": 2.1686}, zoom=10.5,
        color_continuous_scale="Viridis",
    )

for geom in df_filtrat.loc[df_filtrat["Barri"] == barri, "geometry"]:
    polygons = [geom] if geom.geom_type == "Polygon" else list(geom.geoms) if geom.geom_type == "MultiPolygon" else []
    for poly in polygons:
        x, y = poly.exterior.xy
        fig.add_scattermap(lon=list(x), lat=list(y), mode="lines", line=dict(color="black", width=3), showlegend=False)

fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, use_container_width=True)

if dataset_option == FACTORS:
    df_barri = dataset[dataset["Barri"] == barri].sort_values("Any")
    fig2 = px.line(df_barri, x="Any", y=variable, markers=True, title=f"Evolució temporal de {variable} a {barri}")
    fig2.update_xaxes(tickmode="linear", dtick=1)
    col1, col2, col3 = st.columns([3, 2, 1])
    with col1:
        st.plotly_chart(fig2, use_container_width=True)
        st.subheader(f"Variables corresponents a {barri}")
        st.dataframe(df_barri[["Any"] + variables], use_container_width=True)

elif dataset_option == ORIGINAL:
    df_barri = dataset[dataset["Barri"] == barri]
    cluster_actual = int(df_barri.iloc[0]["Cluster"])
    st.subheader(f"Informació del barri: {barri}")
    st.metric("Nivell de gentrificació", level(cluster_actual))
    st.dataframe(df_barri[["Barri", "Cluster"]], use_container_width=True)
    st.subheader(f"Altres barris del clúster {cluster_actual}")
    st.dataframe(dataset.loc[dataset["Cluster"] == cluster_actual, ["Barri"]].sort_values("Barri"), use_container_width=True)

else:
    df_barri = dataset[dataset["Barri"] == barri].sort_values("Any")
    original_cluster = int(df_barri.loc[df_barri["Any"] == 2023, "Cluster"].iloc[0])
    selected_cluster = int(df_barri.loc[df_barri["Any"] == any_seleccionat, "Cluster"].iloc[0])

    st.subheader(f"Evolució dels nivells de gentrificació: {barri}")
    cols = st.columns(3)
    cols[0].metric("Nivell original (2020-2023)", level(original_cluster))
    cols[1].metric(f"Nivell {any_seleccionat}", level(selected_cluster))
    cols[2].metric("Canvi respecte a l'original", "Sí" if original_cluster != selected_cluster else "No")

    st.dataframe(
        df_barri[["Any", "Tipus", "Cluster", "Nivell"]].rename(
            columns={"Any": "Any de referència", "Cluster": "Clúster", "Nivell": "Nivell de gentrificació"}
        ), hide_index=True, use_container_width=True
    )

    if any_seleccionat != 2023:
        if original_cluster != selected_cluster:
            st.success(f"El barri canvia de clúster entre el període original i el {any_seleccionat}.")
        else:
            st.info(f"El barri manté el mateix clúster respecte al període original el {any_seleccionat}.")

    st.subheader("Comparació de tots els barris")
    comparison = dataset.pivot(index="Barri", columns="Any", values="Nivell")
    comparison = comparison.rename(columns={2023: "Original (2020-2023)"})
    comparison = comparison.reset_index()
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption("Els nivells de 2024-2027 són estimacions recursives; el 2023 representa la classificació original del període 2020-2023.")
