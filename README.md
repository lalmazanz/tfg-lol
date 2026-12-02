
# Predicción de victorias en League of Legends

Trabajo de Fin de Grado en Ciencia de Datos – Universitat Oberta de Catalunya (UOC).

**Autor:** Luis Almazán Zalvide  
**Tutor:** Arturo González Martínez  
**Estado:** En desarrollo – PEC 3

## Descripción

El proyecto tiene como objetivo estimar la probabilidad de victoria de un equipo de League of Legends minuto a minuto mediante técnicas de aprendizaje automático y estudiar la evolución de la importancia de las variables durante la partida mediante técnicas de inteligencia artificial explicable (XAI).

## Conjunto de datos

- Fuente: API de Riot Games.
- Región: EUW.
- Modalidad: Ranked Solo/Duo.
- Parche: 16.20.
- Partidas recopiladas: 3.000.
- Partidas válidas: 2.977.
- Observaciones temporales: 77.292.

La división de los datos se realiza a nivel de partida para evitar la fuga de información entre los conjuntos de entrenamiento, validación y prueba.

## Modelos desarrollados

- Baseline económico.
- Regresión logística.
- Random Forest.
- XGBoost.
- LightGBM.
- Arquitectura híbrida.

Se evalúan diferentes configuraciones de características económicas, estratégicas y temporales, así como el efecto de la optimización de hiperparámetros.

## Estructura del proyecto

```text
tfg-lol/
├── src/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

Los datos, modelos entrenados y resultados experimentales se mantienen fuera del repositorio. Los datos procesados y los resultados numéricos se proporcionan por separado como entregables académicos.

## Scripts

### Adquisición e inspección de datos

- `download_matches.py`: descarga partidas mediante la API de Riot Games.
- `test_api.py`: comprueba la conexión con la API.
- `test_match.py`: comprueba la obtención de información de una partida.
- `inspect_match.py`: inspecciona la estructura de los datos originales.

### Auditoría y validación

- `audit_matches.py`: audita las partidas recopiladas.
- `audit_objectives.py`: analiza los objetivos registrados durante las partidas.
- `check_sampling.py`: verifica la selección de partidas.
- `check_towers.py`: comprueba la información relativa a las torres.
- `validate_all.py`: realiza comprobaciones generales de los datos.
- `validate_dataset.py`: valida el conjunto de datos procesado.
- `validate_events.py`: contrasta los eventos con los datos originales.
- `validate_timeline.py`: valida las observaciones temporales.

### Preparación de datos

- `build_dataset.py`: construye el conjunto de datos procesado.
- `create_splits.py`: divide las partidas en entrenamiento, validación y prueba.
- `build_temporal_features.py`: genera las características temporales.

### Entrenamiento y optimización

- `train_baseline.py`: implementa el modelo de referencia inicial.
- `train_gold_baseline.py`: evalúa las referencias basadas en la ventaja económica.
- `train_logistic.py`: entrena las configuraciones de regresión logística.
- `train_tree_models.py`: entrena Random Forest, XGBoost y LightGBM.
- `train_temporal_models.py`: entrena modelos con características temporales.
- `tune_tree_models.py`: optimiza los hiperparámetros de los modelos basados en árboles.
- `tune_random_forest_temporal.py`: optimiza Random Forest con características temporales.
- `build_hybrid_model.py`: desarrolla y evalúa la arquitectura híbrida.

### Evaluación y comparación

- `diagnose_logistic.py`: analiza el comportamiento de las regresiones logísticas.
- `analyze_correlations.py`: analiza las correlaciones globales y temporales.
- `evaluate_models.py`: evalúa y compara los modelos predictivos.
- `evaluate_phases.py`: analiza el rendimiento por fase de partida.
- `compare_models_bootstrap.py`: compara estadísticamente los modelos mediante bootstrap.
- `evaluate_test.py`: evalúa los modelos sobre el conjunto de prueba.
- `compare_test_bootstrap.py`: realiza comparaciones estadísticas sobre prueba.
- `compare_match_predictions.py`: analiza predicciones individuales de partidas.

### Explicabilidad

- `explain_models.py`: aplica SHAP a los modelos individuales.
- `explain_hybrid_model.py`: analiza la explicabilidad de la arquitectura híbrida.

## Instalación

El proyecto se ha desarrollado utilizando Python 3.9.6.

```bash
git clone https://github.com/lalmazanz/tfg-lol.git
cd tfg-lol

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

El archivo `requirements-lock.txt` recoge las versiones exactas de las dependencias instaladas en el entorno experimental.

En macOS puede ser necesario instalar OpenMP para ejecutar LightGBM:

```bash
brew install libomp
```

## Reproducibilidad

Para reproducir los experimentos a partir de los datos procesados, deben situarse los archivos CSV proporcionados en los entregables académicos dentro de `data/processed/`.

La reconstrucción completa del conjunto de datos requiere los archivos JSON originales de las partidas obtenidas mediante la API de Riot Games, que no se incluyen en el repositorio.

Las credenciales de la API deben configurarse localmente mediante variables de entorno y no deben incorporarse al control de versiones.

## Tecnologías

Python, pandas, NumPy, scikit-learn, SciPy, XGBoost, LightGBM, SHAP y Matplotlib.

## Estado del proyecto

- [x] Adquisición y validación de datos.
- [x] Construcción del conjunto de datos.
- [x] Ingeniería de características.
- [x] Entrenamiento y optimización.
- [x] Evaluación sobre el conjunto de prueba.
- [x] Análisis de explicabilidad.
- [ ] Interfaz interactiva mediante Streamlit.
- [ ] Entrega definitiva del TFG.
