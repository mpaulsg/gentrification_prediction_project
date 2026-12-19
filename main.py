"""
main.py

Fitxer principal del projecte que permet executar les diferents
funcionalitats implementades.

"""

from pathlib import Path
import yaml
import subprocess
import src.data_process as data_process
import src.variables_analysis as variables_analysis
import src.kmeans_RF_implementation as kmeans

# FUNCIONS INICIALS
def load_config(config_file):
    """
    Carrega el fitxer de configuració YAML.
    Args:
        config_file (str): Ruta del fitxer YAML.
    Returns:
        dict: Diccionari amb tota la configuració del pipeline.
    """
    with open(config_file, "r", encoding="cp1252") as f:
        return yaml.safe_load(f)

def basic_preprocessing(config):
    """
    Aplica el preprocessat bàsic a un dataset brut.
    Args:
        config (dict): Configuració carregada des del YAML.
    Returns:
        df: Dataframe preprocessat.
    """
    # Llegim i carreguem la informació
    input_config = {**config,
                    "csv": {**config.get("csv", {}),
                            "separator": ";",
                            "encoding": "cp1252"}}
    
    raw_df = data_process.utils.load_csv(input_config)

    raw_df = data_process.utils.remove_nulls(raw_df)
    raw_df = data_process.utils.wide_to_long(raw_df)
    raw_df = data_process.utils.keep_only_neighborhoods(raw_df)

    return raw_df, {}


def public_works_processing(config):
    """
    Processa el dataset d'obres d'espai públic, netejant-lo i retornant-lo.
    Args:
        config (dict): Configuració carregada des del YAML.
    Returns:
        df: Dataframe preprocessat.
    """
    input_config = {**config,
                    "csv": {**config.get("csv", {}),
                            "separator": ",",
                            "encoding": "utf-8-sig"}}

    raw_df = data_process.utils.load_csv(input_config)

    clean_df = data_process.process_obres_espai_public(raw_df)
    TP_mask = (raw_df["tipusobra"]
                .astype("string")
                .str.strip()
                .eq("Infraestructura del transport")
                .fillna(False))
    infrastructure_tp_df = data_process.process_obres_espai_public(raw_df.loc[TP_mask])

    infrastructure_tp_df = infrastructure_tp_df.rename(
            columns={"Valor": "Nombre_obres_TP"})
    output_path = Path(config["output_file"])
    infrastructure_output_file = output_path.with_name(
            f"{output_path.stem}_Infraestructura_Transport.csv")
    
    return clean_df, {infrastructure_output_file: infrastructure_tp_df}


def parks_processing(config):
    """
    Processa el dataset de parcs i jardins, netejant-lo i retornant-lo.
    Args:
        config (dict): Configuració carregada des del YAML.
    Returns:
        df: Dataframe preprocessat.
    """
    input_config = {**config,
                    "csv": {**config.get("csv", {}),
                            "separator": ",",
                            "encoding": "utf-16",}}

    raw_df = data_process.utils.load_csv(input_config)
    clean_df = data_process.process_parcs_jardins(raw_df)

    return clean_df, {}


PROCESSORS  = {
    "public_works": public_works_processing,
    "parks": parks_processing,
    "basic": basic_preprocessing,
    "vehicles": data_process.vehicle_processing,
    "age": data_process.age_processing,
    "studies": data_process.education_processing,
    "income": data_process.income_processing,
    "origen_processing": data_process.population_origin_processing,
    "restaurants": data_process.restaurants_processing,
    "teatres": data_process.theatre_spectators_processing,
    "esport": data_process.theatre_spectators_processing,
    "hotels": data_process.hotels_processing,
    "immigracio": data_process.immigration_processing,
    "poblacio": data_process.population_processing,
    "generate_master_dataset": data_process.generate_master_dataset
}


def run_preprocessing():
    """
    Funció que executa el preprocessat de dades segons la configuració especificada.
    """

    config = load_config("src/config/config.yaml")

    processor_name = config["processor"]
    processor = PROCESSORS.get(processor_name)

    if processor is None:
        raise ValueError(f"Unknown processor: {processor_name!r}")

    clean_df, additional_outputs = processor(config)

    # Guardem el dataset principal
    clean_df.to_csv(config["output_file"], index=False)

    print(f"Processed file saved to "
          f"{config['output_file']}")
    

    # Si estem generant el dataset mestre afegim la geometriad els barris per 
    # obtenir el .csv amb el que generarem les visualitzacions.
    if processor_name == "generate_master_dataset":

        # Afegim la geometriad els barris al dataset
        geo_df = data_process.add_neighborhood_geometry(clean_df)

        # Generem el fitxer
        geo_csv_output = (config["output_file"].replace(".csv", 
                                                                   "_geo.csv"))

        geo_df.to_csv(geo_csv_output, index=False)

        data_process.utils.export_geojson(geo_df,
                                          geo_csv_output.replace(".csv", 
                                                                 ".geojson"))

    # Guardem sortides addicionals
    for output_file, output_df in additional_outputs.items():

        output_df.to_csv(output_file, index=False)
        print(f"Filtered file saved to {output_file}")

def run_correlation_analysis():
    """
    Inicia l'aplicació de visualització de correlacions.
    """
    config = load_config("src/config/config.yaml")
    dataset_path = config["variables_analysis_dataset"]
    variables_analysis.run_analysis(dataset_path)

def run_pca_execution():
    """
    Inicia l'execució de l'anàlisi PCA per a la reducció de dimensionalitat.
    """
    config = load_config("src/config/config.yaml")
    dataset_path = config["output_file"]
    kmeans.execute_pca(dataset_path)

def run_kmeans_execution():
    """
    Inicia l'execució de l'anàlisi K-Means per a la segmentació de barris.
    """
    config = load_config("src/config/config.yaml")
    pca_dataset_path = config["pca_dataset"]
    original_df_path = config["output_file"]
    kmeans.execute_kmeans(pca_dataset_path, original_df_path)

def run_2027_variable_prediction():
    """
    Inicia l'execució de la predicció de variables pel 2027.
    """
    config = load_config("src/config/config.yaml")
    full_dataset = config["full_dataset"]
    kmeans.predicting_variables(full_dataset)

def run_clusters_generation():
    """
    Inicia l'execució del càlcul dels clústers per als anys 
    2024, 2025, 2026 i 2027.
    """
    config = load_config("src/config/config.yaml")

    master_dataset = config["output_file"]
    clusters_2023 = config["clusters_2023"]

    for year in range(2024, 2028):
        predictions = config[f"predictions_{year}"]
        print(f"\nGenerant clústers per a l'any {year}")

        kmeans.generation_pred_clusters(master_dataset, predictions,
                                        clusters_2023, year)

def main():
    """
    Punt d'entrada principal de l'aplicació.
    """

    functionalities = {
        "1": ("Preprocessing", run_preprocessing),
        "2": ("Variables Correlation Analysis", run_correlation_analysis),
        "3": ("PCA Execution", run_pca_execution),
        "4": ("K-Means Execution", run_kmeans_execution),
        "5": ("Variables prediction for 2027", run_2027_variable_prediction),
        "6": ("Cluster generation for 2027", run_clusters_generation)
    }

    while True:
        print("\nSelect a functionality:")

        for choice, (name, _) in functionalities.items():
            print(f"{choice}. {name}")

        print("0. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == "0":
            break

        selected = functionalities.get(choice)

        if selected is None:
            print("Invalid choice.")
            continue

        _, functionality = selected
        functionality()

if __name__ == "__main__":
    main()