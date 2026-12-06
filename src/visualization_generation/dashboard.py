import streamlit as st
import geopandas as gpd
import pandas as pd
import plotly.express as px

# =====================================================
# CONFIGURACIÓ
# =====================================================

st.set_page_config(
    page_title="Anàlisi dels Barris de Barcelona",
    layout="wide"
)

st.title(
    "Predicció de la gentrificació i els seus factors - Barcelona"
)

# =====================================================
# DATASETS
# =====================================================

DATASETS = {

    "Factors de gentrificació":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/processed/master_dataset_geo.geojson",

    "Clusters de gentrificació 2020 a 2023":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/main/data/kmeans/dataset_clusters_2020-2023.geojson",

    "Comparació clusters original-2024":
        "https://raw.githubusercontent.com/mpaulsg/gentrification_prediction_project/refs/heads/main/data/rf/comparacio_clusters_original_2024.geojson"
}


# =====================================================
# CÀRREGA DE DADES
# =====================================================


def load_dataset(url):

    return gpd.read_file(url)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("Filtres")

dataset_option = st.sidebar.selectbox(
    "Dataset",
    list(DATASETS.keys())
)

dataset = load_dataset(DATASETS[dataset_option])
st.write(dataset.columns.tolist())


# =====================================================
# TRANSFORMACIÓ DEL DATASET COMPARATIU
# =====================================================

if dataset_option == "Comparació clusters original-2024":

    # Comprovar distribució original
    st.subheader("Distribució original dels clusters")

    st.write("Clusters original:")
    st.write(
        dataset["Cluster_original"]
        .value_counts(dropna=False)
        .sort_index()
    )

    st.write("Clusters 2024:")
    st.write(
        dataset["Cluster_2024"]
        .value_counts(dropna=False)
        .sort_index()
    )

    rows = []

    for _, row in dataset.iterrows():

        base = row.drop(
            labels=[
                "Cluster_original",
                "Cluster_2024",
                "Canvi_cluster"
            ],
            errors="ignore"
        ).to_dict()

        # Dades 2023
        row_2023 = base.copy()
        row_2023["Any"] = 2023
        row_2023["Cluster"] = row["Cluster_original"]

        # Dades 2024
        row_2024 = base.copy()
        row_2024["Any"] = 2024
        row_2024["Cluster"] = row["Cluster_2024"]

        rows.append(row_2023)
        rows.append(row_2024)

    dataset = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs=dataset.crs
    )


    
# =====================================================
# VARIABLES DISPONIBLES
# =====================================================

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


variable = st.sidebar.selectbox(
    "Variable",
    variables
)


barri = st.sidebar.selectbox(
    "Barri",
    sorted(dataset["Barri"].unique())
)

# =====================================================
# FILTRE D'ANY
# =====================================================

if "Any" in dataset.columns:

    anys_disponibles = sorted(
        dataset["Any"].unique()
    )

    any_seleccionat = st.sidebar.slider(
        "Any",
        min_value=int(min(anys_disponibles)),
        max_value=int(max(anys_disponibles)),
        value=int(max(anys_disponibles))
    )

    df_filtrat = dataset[
        dataset["Any"] == any_seleccionat
    ].copy()

    hover_columns = ["Any"] + variables

else:

    df_filtrat = dataset.copy()

    hover_columns = variables


# =====================================================
# DEPURACIÓ DEL MAPA
# =====================================================

st.subheader("Depuració del mapa")

st.write("Dataset seleccionat:", dataset_option)

st.write("Variable seleccionada:", variable)

st.write("Columnes disponibles:", df_filtrat.columns.tolist())

st.write("Variables del hover:", hover_columns)

st.write("Nombre de registres:", len(df_filtrat))

# Comprovem si falten columnes
columnes_necessaries = [
    variable,
    "Barri"
] + hover_columns

columnes_faltants = [
    col for col in set(columnes_necessaries)
    if col not in df_filtrat.columns
]

if columnes_faltants:
    st.error(f"Columnes inexistents: {columnes_faltants}")

else:
    st.success("Totes les columnes necessàries existeixen.")

# =====================================================
# MAPA
# =====================================================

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

# =====================================================
# BARRI DESTACAT
# =====================================================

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
                width=3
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
                    width=3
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

# =====================================================
# FACTORS DE GENTRIFICACIÓ
# =====================================================

if dataset_option == "Factors de gentrificació":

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
        title=f"Evolució temporal de {variable} a {barri}"
    )

    fig2.update_xaxes(
        tickmode="linear",
        dtick=1
    )

    col1, col2, col3 = st.columns([3, 2, 1])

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

# =====================================================
# CLUSTERS HISTÒRICS
# =====================================================

elif dataset_option == "Clusters de gentrificació 2020 a 2023":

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

# =====================================================
# COMPARACIÓ 2023-2024
# =====================================================

elif dataset_option == "Comparació clusters 2023-2024":

    df_barri = (
        dataset[
            dataset["Barri"] == barri
        ]
        .sort_values("Any")
    )

    st.subheader(
        f"Evolució del cluster de {barri}"
    )

    st.dataframe(
        df_barri[
            ["Barri", "Any", "Cluster"]
        ],
        use_container_width=True
    )

    fig_cluster = px.line(
        df_barri,
        x="Any",
        y="Cluster",
        markers=True,
        title=f"Comparació de cluster 2023-2024 a {barri}"
    )

    fig_cluster.update_xaxes(
        tickmode="linear",
        dtick=1
    )

    st.plotly_chart(
        fig_cluster,
        use_container_width=True
    )

    cluster_2023 = int(
        df_barri[
            df_barri["Any"] == 2023
        ]["Cluster"].iloc[0]
    )

    cluster_2024 = int(
        df_barri[
            df_barri["Any"] == 2024
        ]["Cluster"].iloc[0]
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Cluster 2023",
            cluster_2023
        )

    with col2:

        st.metric(
            "Cluster 2024",
            cluster_2024
        )

    with col3:

        st.metric(
            "Canvi",
            cluster_2024 - cluster_2023
        )

    if cluster_2023 != cluster_2024:

        st.success(
            "El barri canvia de cluster entre 2023 i 2024."
        )

    else:

        st.info(
            "El barri manté el mateix cluster entre 2023 i 2024."
        )