import random
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


VARIABLES_ANALISI = [
    "Espectadors_1000hab",
    "Esport_1000hab",
    "Restaurants_1000hab",
    "Edat_mitjana",
    "Estudis_superiors_%",
    "Immigrants_1000hab",
    "Obres_1000hab",
    "Obres_TP_1000hab",
    "Parcs_1000hab",
    "PreuLloguer_m2",
    "PreuVenta_m2",
    "Vehicles_1000hab",
]


DISTRICTES_INTERES = [
    "Ciutat Vella",
    "Eixample",
    "Gràcia",
]


def get_selected_neighborhoods(
    neighborhoods_file: str,
    random_per_district: int = 2,
) -> list[str]:

    districts_df = pd.read_csv(neighborhoods_file)

    districts_interest = [
        "Ciutat Vella",
        "Eixample",
        "Gràcia",
    ]

    selected = set()

    # Tots els barris dels districtes d'interès
    selected.update(
        districts_df.loc[
            districts_df["nom_districte"].isin(districts_interest),
            "nom_barri",
        ]
    )

    # Mostra aleatòria de la resta
    other_districts = (
        districts_df.loc[
            ~districts_df["nom_districte"].isin(districts_interest),
            "nom_districte",
        ]
        .unique()
    )

    random.seed(42)

    for district in other_districts:

        neighborhoods = (
            districts_df.loc[
                districts_df["nom_districte"] == district,
                "nom_barri",
            ]
            .tolist()
        )

        n = min(random_per_district, len(neighborhoods))

        selected.update(
            random.sample(neighborhoods, n)
        )

    return sorted(selected)


def generate_radar_plot(
    neighborhood_name: str,
    neighborhood_values: pd.Series,
    output_folder: Path,
):
    """
    Genera un gràfic radar comparant un barri
    amb la mitjana de Barcelona (valor = 1).
    """

    categories = VARIABLES_ANALISI.copy()

    neighborhood_r = neighborhood_values.tolist()
    global_r = [1] * len(VARIABLES_ANALISI)

    categories.append(categories[0])
    neighborhood_r.append(neighborhood_r[0])
    global_r.append(global_r[0])

    max_value = max(
        max(neighborhood_r),
        1.0,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=neighborhood_r,
            theta=categories,
            fill="toself",
            name=neighborhood_name,
            line=dict(width=3),
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=global_r,
            theta=categories,
            fill=None,
            name="Mitjana Barcelona",
            line=dict(width=3, dash="dash"),
        )
    )

    fig.update_layout(
        title=f"{neighborhood_name} vs Mitjana Barcelona (2023)",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max_value * 1.1],
            )
        ),
        showlegend=True,
        width=1000,
        height=800,
    )

    filename = (
        neighborhood_name
        .replace("/", "-")
        .replace(" ", "_")
    )

    output_path = output_folder / f"{filename}.png"

    fig.write_image(output_path)

    print(f"Radar generat: {output_path}")


def generate_radar_analysis(
    dataset_path: str,
    random_per_district: int = 2,
):
    """
    Genera radars per als barris seleccionats.
    """

    print("\nCarregant dataset...")

    df = pd.read_csv(dataset_path)

    df_2023 = (
        df[df["Any"] == 2023]
        .copy()
        .reset_index(drop=True)
    )

    global_mean = df_2023[
        VARIABLES_ANALISI
    ].mean()

    neighborhoods = get_selected_neighborhoods(
        "src/config/Barris_Districtes_Barcelona.csv",
        random_per_district=random_per_district,
    )

    output_folder = Path(
        "data/plots/radars"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Generant {len(neighborhoods)} radars..."
    )

    for neighborhood in neighborhoods:

        neighborhood_row = (
            df_2023[
                df_2023["Barri"] == neighborhood
            ]
            .iloc[0]
        )

        neighborhood_values = (
            neighborhood_row[VARIABLES_ANALISI]
            / global_mean
        )

        generate_radar_plot(
            neighborhood_name=neighborhood,
            neighborhood_values=neighborhood_values,
            output_folder=output_folder,
        )

    print(
        "\nProcés complet."
    )
