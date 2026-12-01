import streamlit as st
import geopandas as gpd
import plotly.express as px


# Configuració de pàgina
st.set_page_config(page_title="Anàlisi dels Barris de Barcelona",
                   layout="wide")
st.title("Factors urbanístics, socials i comercials - Barcelona")

# Càrrega de les dades
dataset = gpd.read_file("data/processed/master_dataset_geo.geojson")

# Generem una llista de les variables disponibles per a la visualització. 
variables = [
    "Nombre_espectadors_teatre",
    "Nombre_hotels",
    "Nombre_instalacions_esportives",
    "Nombre_restaurants",
    "Edat_mitjana",
    "Sense_estudis_%",
    "Estudis_basics_%",
    "Estudis_superiors_%",
    "Nombre_immigrants",
    "Nombre_habitants",
    "Renda_mitjana",
    "Nombre_Obres",
    "Nombre_obres_TP",
    "Nombre_parcs",
    "PreuLloguer_m2",
    "PreuVenta_m2",
    "Nombre_vehicles"]

hover_columns = ["Any"] + variables

# Columna lateral amb els filtres per a la visualització
st.sidebar.header("Filtres")

# Factor
variable = st.sidebar.selectbox("Factor", variables)

# Barri
barri = st.sidebar.selectbox("Barri", sorted(dataset["Barri"].unique()))

# Any
any_disponibles = sorted(dataset["Any"].unique())

any_seleccionat = st.sidebar.slider("Any", 
                                    min_value=int(min(any_disponibles)),
                                    max_value=int(max(any_disponibles)),
                                    value=int(max(any_disponibles)))


# Filtre per any
df_filtrat = (dataset[dataset["Any"] == any_seleccionat].copy())


# Generació del mapa coroplètic amb plotly express
fig = px.choropleth_map(df_filtrat, geojson=df_filtrat.geometry,
                        locations=df_filtrat.index, color=variable,
                        hover_name="Barri", hover_data=hover_columns,
                        center={ "lat": 41.3874, "lon": 2.1686}, zoom=10.5)

# Resaltem amb negre el barri seleccionat
df_barri_seleccionat = df_filtrat[df_filtrat["Barri"] == barri]

for geom in df_barri_seleccionat.geometry:
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        fig.add_scattermap(lon=list(x), lat=list(y), mode="lines",
                           line=dict(color="black", width=2 ), showlegend=False)

    elif geom.geom_type == "MultiPolygon":
        for poly in geom.geoms:
            x, y = poly.exterior.xy
            fig.add_scattermap(lon=list(x), lat=list(y), mode="lines",
                line=dict(color="black", width=2), showlegend=False)

# Fixem la mida i generem el plot
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, use_container_width=True)


# Dades del barri seleccionat
df_barri = (dataset[dataset["Barri"] == barri].sort_values("Any"))


# Gràfic lineal de l'evolució temporal del barri seleccionat
fig2 = px.line(df_barri, x="Any", y=variable, markers=True,
               title=f"Evolució temporal de {variable} a {barri}")
fig2.update_xaxes(tickmode="linear", dtick=1)

# Fixem la mida i la col·locació del plot
col1, col2, col3 = st.columns([3, 2, 1])

with col1:
    st.plotly_chart(fig2, use_container_width=True)


# Taula amb totes les variables del barri
st.subheader(f"Variables corresponents a {barri}")

st.dataframe(df_barri[["Any"] + variables], use_container_width=True)