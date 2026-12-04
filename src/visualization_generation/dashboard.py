import streamlit as st
import geopandas as gpd
import plotly.express as px

# ============================================================
# CONFIGURACIÓ
# ============================================================

st.set_page_config(
    page_title="Anàlisi dels Barris de Barcelona",
    layout="wide"
)

st.title(
    "Factors urbanístics, socials i comercials - Barcelona"
)

# ============================================================
# DATASETS DISPONIBLES
# ============================================================

DATASETS = {
    "Factors de gentrificació":
    "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/processed/master_dataset_geo.geojson",

    "Clusters de gentrificació 2020 a 2023":
    "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/kmeans/dataset_clusters.geojson"
}

# ============================================================
# CARREGA DE DADES
# ============================================================

@st.cache_data
def load_dataset(url):
    return gpd.read_file(url)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Filtres")

dataset_option = st.sidebar.selectbox(
    "Dataset",
    list(DATASETS.keys())
)

dataset = load_dataset(
    DATASETS[dataset_option]
)

# ============================================================
# VARIABLES DISPONIBLES
# ============================================================

if dataset_option == "Factors de gentrificació":

    variables = [
        "Estudis_superiors_%",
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
        "PreuVenta_m2",
        "Vehicles_1000hab"
    ]

else:

    variables = [
        "Cluster"
    ]

# ============================================================
# FILTRES
# ============================================================

variable = st.sidebar.selectbox(
    "Variable",
    variables
)

barri = st.sidebar.selectbox(
    "Barri",
    sorted(dataset["Barri"].unique())
)

# ============================================================
# FILTRE TEMPORAL
# ============================================================

if "Any" in dataset.columns:

    any_disponibles = sorted(
        dataset["Any"].unique()
    )

    any_seleccionat = st.sidebar.slider(
        "Any",
        min_value=int(min(any_disponibles)),
        max_value=int(max(any_disponibles)),
        value=int(max(any_disponibles))
    )

    df_filtrat = dataset[
        dataset["Any"] == any_seleccionat
    ].copy()

    hover_columns = ["Any"] + variables

else:

    df_filtrat = dataset.copy()

    hover_columns = variables

# ============================================================
# MAPA COROPLÈTIC
# ============================================================

fig = px.choropleth_map(
    df_filtrat,
    geojson=df_filtrat.geometry,
    locations=df_filtrat.index,
    color=variable,
    hover_name="Barri",
    hover_data=hover_columns,
    center={
        "lat": 41.3874,
        "lon": 2.1686
    },
    zoom=10.5,
    color_continuous_scale="Viridis"
)

# ============================================================
# RESALTAR BARRI SELECCIONAT
# ============================================================

df_barri_seleccionat = df_filtrat[
    df_filtrat["Barri"] == barri
]

for geom in df_barri_seleccionat.geometry:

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

    elif geom.geom_type == "MultiPolygon":

        for poly in geom.geoms:

            x, y = poly.exterior.xy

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
    margin=dict(
        l=0,
        r=0,
        t=0,
        b=0
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ============================================================
# VISUALITZACIONS TEMPORALS
# ============================================================

if "Any" in dataset.columns:

    df_barri = (
        dataset[
            dataset["Barri"] == barri
        ]
        .sort_values("Any")
    )

    fig2 = px.line(
        df_barri,
        x="Any",
        y=variable,
        markers=True,
        title=(
            f"Evolució temporal de "
            f"{variable} a {barri}"
        )
    )

    fig2.update_xaxes(
        tickmode="linear",
        dtick=1
    )

    col1, col2, col3 = st.columns(
        [3, 2, 1]
    )

    with col1:

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.subheader(
        f"Variables corresponents a {barri}"
    )

    st.dataframe(
        df_barri[
            ["Any"] + variables
        ],
        use_container_width=True
    )

# ============================================================
# VISTA DELS CLUSTERS
# ============================================================

else:

    df_barri = dataset[
        dataset["Barri"] == barri
    ]

    cluster_actual = int(
        df_barri.iloc[0]["Cluster"]
    )

    st.subheader(
        f"Informació del barri: {barri}"
    )

    st.metric(
        "Cluster assignat",
        cluster_actual
    )

    st.dataframe(
        df_barri[
            ["Barri", "Cluster"]
        ],
        use_container_width=True
    )

    st.subheader(
        f"Altres barris del cluster {cluster_actual}"
    )

    barris_cluster = dataset[
        dataset["Cluster"] == cluster_actual
    ][["Barri"]].sort_values("Barri")

    st.dataframe(
        barris_cluster,
        use_container_width=True
    )