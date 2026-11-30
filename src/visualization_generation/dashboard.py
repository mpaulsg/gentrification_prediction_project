import streamlit as st
import geopandas as gpd
import plotly.express as px
import pandas as pd
import plotly.graph_objects as go

# Configuració de pàgina
st.set_page_config(
    page_title="Anàlisi dels Barris de Barcelona",
    layout="wide"
)

st.title("Factors socioeconòmics dels barris de Barcelona")

# Carregar dades
gdf = gpd.read_file("data/processed/master_dataset_geo.geojson")

# Variables disponibles
variables = [
    "Nombre_espectadors_teatre",
    "Nombre_hotels",
    "Nombre_instalacions_esportives",
    "Nombre_restaurants",
    "Edat_mitjana",
    "Sense_estudis",
    "Estudis_basics",
    "Estudis_superiors",
    "Nombre_immigrants",
    "Nombre_habitants",
    "Renda_mitjana",
    "Nombre_Obres",
    "Nombre_obres_TP",
    "Nombre_parcs",
    "PreuLloguer_m2",
    "Preu_Venta_m2",
    "Nombre_vehicles"
]

# Definim hover_columns
hover_columns = ["Any"] + variables

# Sidebar
st.sidebar.header("Filtres")

variable = st.sidebar.selectbox(
    "Variable",
    variables
)

any_disponibles = sorted(gdf["Any"].unique())

any_seleccionat = st.sidebar.slider(
    "Any",
    min_value=int(min(any_disponibles)),
    max_value=int(max(any_disponibles)),
    value=int(max(any_disponibles))
)

# Filtrar dades per any
gdf_filtrat = gdf[gdf["Any"] == any_seleccionat]

# Selecció de barri
barri = st.selectbox(
    "Selecciona un barri",
    sorted(gdf["Barri"].unique())
)

# Geometria del barri seleccionat
gdf_barri_seleccionat = gdf_filtrat[
    gdf_filtrat["Barri"] == barri
]

# Mapa principal
# Mapa principal
fig = px.choropleth_map(
    gdf_filtrat,
    geojson=gdf_filtrat.geometry,
    locations=gdf_filtrat.index,
    color=variable,
    hover_name="Barri",
    hover_data=hover_columns,
    center={"lat": 41.3874, "lon": 2.1686},
    zoom=10.5
)

# Ressaltar barri seleccionat
for geom in gdf_barri_seleccionat.geometry:

    if geom.geom_type == "Polygon":

        x, y = geom.exterior.xy

        fig.add_scattermap(
            lon=list(x),
            lat=list(y),
            mode="lines",
            line=dict(
                color="black",
                width=2
            ),
            showlegend=False
        )

fig.update_layout(
    margin=dict(l=0, r=0, t=0, b=0)
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# Evolució temporal
df_barri = (
    gdf[gdf["Barri"] == barri]
    .sort_values("Any")
)

fig2 = px.line(
    df_barri,
    x="Any",
    y=variable,
    markers=True,
    title=f"Evolució temporal de {variable} a {barri}"
)

fig2.update_xaxes(
    tickmode="linear",
    dtick=1
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# Taula resum
st.subheader("Informació detallada")

st.dataframe(
    df_barri[
        ["Any"] + variables
    ]
)