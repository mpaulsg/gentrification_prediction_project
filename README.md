# Gentrification Prediction Project

Aquest projecte implementa un pipeline complet per al preprocessament, anàlisi i predicció de la gentrificació als barris de Barcelona.

## Flux de treball

El projecte està estructurat en les següents etapes:

1. Preprocessament dels datasets originals.
2. Generació del dataset mestre.
3. Anàlisi de correlacions entre variables.
4. Reducció de dimensionalitat amb PCA.
5. Generació dels clústers de gentrificació mitjançant K-Means.
6. Predicció de les variables del 2024 amb Random Forest.
7. Generació dels clústers estimats per al 2024.

---

# Estructura del projecte

```text
src/
├── config/
│   └── config.yaml
├── data_process/
├── variables_analysis/
├── kmeans_RF_implementation/
└── main.py

data/
├── raw/
├── processed/
├── kmeans/
└── rf/
```

---

# Configuració

La configuració es defineix mitjançant el fitxer:

```text
src/config/config.yaml
```

Exemple de configuració:

```yaml
input_file: data/raw/factors_urbanistics/Raw_MitjanaLloguerBarris.csv
output_file: data/processed/MitjanaLloguerBarris.csv

processor: basic
```

## Processadors disponibles

```yaml
basic
public_works
parks
vehicles
age
studies
income
restaurants
teatres
esport
hotels
immigracio
poblacio
generate_master_dataset
```

## Filtres temporals

Els filtres de configuració permeten limitar els anys que es conservaran al dataset final:

```yaml
filters:
  start_year: 2020
  end_year: 2023
```

---

# Execució

L'aplicació es llança amb:

```bash
python src/main.py
```

Apareixerà el següent menú:

```text
1. Preprocessing
2. Variables Correlation Analysis
3. PCA Execution
4. K-Means Execution
5. Variables prediction for 2024
6. Cluster generation for 2024
0. Exit
```

---

# 1. Preprocessament de dades

Cada factor s'ha de preprocessar individualment.

Per a cadascun dels datasets originals cal:

1. Modificar el camp `input_file`.
2. Modificar el camp `output_file`.
3. Seleccionar el `processor` corresponent.
4. Executar l'opció **1 - Preprocessing**.

Exemple:

```yaml
input_file: data/raw/factors_urbanistics/Raw_MitjanaLloguerBarris.csv

output_file: data/processed/MitjanaLloguerBarris.csv

processor: basic
```

Posteriorment:

```bash
python src/main.py
```

i seleccionar:

```text
1. Preprocessing
```

Aquest procediment s'ha de repetir per a tots els factors disponibles.

---

# 2. Generació del dataset mestre

Quan tots els factors hagin estat preprocessats, es pot generar el dataset consolidat configurant:

```yaml
processor: generate_master_dataset
```

i definint:

```yaml
output_file: data/processed/master_dataset.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
1. Preprocessing
```

Aquest procés:

- Fusiona tots els datasets preprocessats.
- Genera el dataset complet utilitzat durant l'anàlisi.
- Incorpora la geometria dels barris.
- Genera automàticament els fitxers:

```text
master_dataset.csv
master_dataset_geo.csv
master_dataset_geo.geojson
```

---

# 3. Anàlisi de correlacions

Configurar:

```yaml
variables_analysis_dataset:
    data/processed/master_dataset.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
2. Variables Correlation Analysis
```

Aquesta funcionalitat permet explorar la relació existent entre les variables del dataset.

---

# 4. PCA

Configurar:

```yaml
output_file:
    data/processed/master_dataset.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
3. PCA Execution
```

Aquest procés:

- Estandarditza les variables.
- Calcula els components principals.
- Redueix la dimensionalitat del problema.
- Genera el dataset PCA utilitzat posteriorment per K-Means.

---

# 5. K-Means

Configurar:

```yaml
pca_dataset:
    data/kmeans/dataset_pca.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
4. K-Means Execution
```

Aquest mòdul:

- Carrega el dataset PCA.
- Genera els clústers de gentrificació.
- Exporta els resultats corresponents al període 2020-2023.

---

# 6. Predicció de les variables del 2024

Configurar:

```yaml
full_dataset:
    data/processed/master_full_dataset.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
5. Variables prediction for 2024
```

Aquest procés:

- Entrena un model Random Forest per a cada variable.
- Valida el model mitjançant la predicció dels valors de 2023.
- Calcula les mètriques R², MAE i RMSE.
- Genera les prediccions de les variables del 2024.

Fitxer generat:

```yaml
predictions_2024:
    data/rf/variables_2024_rf.csv
```

---

# 7. Generació dels clústers del 2024

Configurar:

```yaml
predictions_2024:
    data/rf/variables_2024_rf.csv

clusters_2023:
    data/kmeans/dataset_clusters_2020-2023.csv
```

Executar:

```bash
python src/main.py
```

i seleccionar:

```text
6. Cluster generation for 2024
```

Aquest procés:

1. Carrega les prediccions de les variables per al 2024.
2. Aplica el mateix StandardScaler utilitzat durant l'entrenament.
3. Aplica el mateix PCA.
4. Aplica el model K-Means entrenat amb les dades 2020-2023.
5. Genera els clústers estimats de gentrificació per al 2024.

---

# Ordre recomanat d'execució

```text
1. Preprocessar tots els factors individualment.
2. Generar el dataset mestre.
3. Executar l'anàlisi de correlacions.
4. Executar el PCA.
5. Executar el K-Means.
6. Predir les variables del 2024.
7. Generar els clústers del 2024.
```

Durant la fase de preprocessament és necessari modificar el fitxer
`config.yaml` per a cada factor, actualitzant els camps
`input_file`, `output_file` i `processor` i executant de nou l'opció
de preprocessament.

Un cop tots els factors hagin estat preprocessats i s'hagi generat el
dataset mestre, la resta d'etapes del pipeline poden executar-se
seqüencialment sense necessitat de modificar novament el fitxer
`config.yaml`. Només cal iniciar l'aplicació una vegada i anar
seleccionant les opcions corresponents del menú principal seguint
l'ordre indicat anteriorment.

Seguint aquest flux és possible reproduir completament el procés
d'anàlisi i predicció de la gentrificació implementat en el projecte.