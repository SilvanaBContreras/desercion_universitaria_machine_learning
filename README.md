# Predicción de la deserción universitaria con machine learning

Análisis comparativo de modelos de aprendizaje automático supervisado para anticipar qué estudiantes de educación superior tienen mayor probabilidad de abandonar sus estudios, a partir de información académica, demográfica y socioeconómica disponible durante el primer año de cursada.

Trabajo de análisis para Aprendizaje Automático, Maestría en Ciencia de Datos e IA, UBA. Octubre de 2025.

**Autores:** Daniela Carbonell, Silvana Contreras, Christian Lombardo.

## Pregunta de investigación

¿Qué variables permiten anticipar la probabilidad de deserción de un estudiante universitario?

## Datos

- 57.510 registros de estudiantes y 28 variables originales, relevadas al momento de la inscripción y durante el primer año de cursada. El conjunto fue provisto por la cátedra en el marco de la consigna del trabajo práctico.
- Variable objetivo con tres categorías: Desertor (62,1%), En curso (24,5%) y Graduado (13,5%).
- Luego del preprocesamiento (codificación ordinal, binaria y one-hot, y creación de atributos derivados como los ratios de materias aprobadas sobre inscritas por semestre), el conjunto final quedó en 51 predictores numéricos.
- Partición estratificada 70/30 entre entrenamiento y prueba, y validación cruzada estratificada durante la optimización de hiperparámetros.

![Distribución de la variable objetivo](figuras/fig1_distribucion_target.png)

## Enfoque

Se plantearon dos esquemas de clasificación:

| Esquema | Clases | Modelos |
|---|---|---|
| Binario | Desertor / No desertor | Regresión logística, SVM, árbol de decisión, ensamble por votación |
| Ternario | Desertor / En curso / Graduado | Árbol de decisión, KNN, AdaBoost, Random Forest |

Los hiperparámetros se optimizaron con GridSearchCV, RandomizedSearchCV y Optuna (búsqueda bayesiana). La capacidad de generalización se evaluó con curvas de complejidad. Las métricas principales fueron AUC-ROC, recall (sensibilidad) sobre la clase Desertor, F1 y F1 ponderado.

## Resultados principales

| | Regresión logística | Árbol (bin.) | SVM | AdaBoost (tern.) | Random Forest (tern.) |
|---|---|---|---|---|---|
| Sensibilidad (Desertor) | 0,918 | 0,91 | 0,917 | 0,932 | 0,93 |
| AUC / F1 ponderado | AUC 0,917 | AUC 0,9084 | - | F1 pond. 0,772 | F1 pond. 0,78 |
| Desertores detectados en test | 9.824 | 9.729 | 9.820 | 9.979 | 9.956 |

- En clasificación binaria los modelos tuvieron desempeños muy similares. La regresión logística obtuvo el mejor resultado y el ensamble no mejoró a los modelos individuales.
- En clasificación ternaria, los ensambles detectaron más desertores. AdaBoost alcanzó la mayor cantidad de verdaderos desertores identificados, aunque todos los modelos tuvieron dificultades para distinguir entre Graduado y En curso.
- El análisis de importancia de atributos mostró un patrón consistente entre modelos: el rendimiento académico del primer año, en particular los ratios de materias aprobadas sobre inscritas, fue el predictor más fuerte. El pago de matrícula al día también mostró relevancia. Las variables sociodemográficas tuvieron una influencia marginal.
- Estos resultados provienen de un único conjunto de datos y de un análisis inductivo. Sugieren que un sistema de alerta temprana basado en estos modelos podría ser útil, pero su aplicabilidad debería evaluarse con datos de cada institución.

El informe completo está en [`informe_desercion_universitaria.pdf`](informe_desercion_universitaria.pdf). La versión entregada originalmente se conserva en [`AA TP1 G8.pdf`](AA%20TP1%20G8.pdf).

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `AA_TP1_G8_EDA.ipynb` | Análisis exploratorio, preprocesamiento, ingeniería de atributos y partición de datos |
| `AA_TP1_G8_regresionlogística.ipynb` | Regresión logística (binaria) |
| `AA_TP1_G8_SVM.ipynb` | Support Vector Machines (binaria), optimización con Optuna |
| `AA_TP1_G8_árboles_de_decisión.ipynb` | Árboles de decisión (binaria y ternaria) |
| `AA_TP1_G8_ensamble_voting.ipynb` | Ensamble por votación de los modelos binarios |
| `AA_TP1_G8_kNN.ipynb` | K-Nearest Neighbors (ternaria) |
| `AA_TP1_G8_AdaBoost.ipynb` | AdaBoost (ternaria), comparación SAMME y SAMME.R |
| `AA_TP1_G8_RandomForest.ipynb` | Random Forest (ternaria) |
| `AA_TP1_G8_figuras_informe.ipynb` | Figuras del informe: distribución de la variable objetivo y curvas de complejidad de todos los modelos |
| `figuras/` | Figuras del informe en `.png` |
| `datos_curvas/` | Valores de cada curva de complejidad en `.csv` |
| `informe_desercion_universitaria.pdf` | Informe completo |
| `AA TP1 G8.pdf` | Informe en su versión entregada originalmente |
| `datos_TP1_2025.csv` | Datos originales |
| `X_*.parquet`, `y_*.parquet` | Conjuntos transformados y particiones de entrenamiento y prueba (binaria y ternaria) generados en el notebook de EDA |

## Cómo reproducir

1. Clonar el repositorio.
2. Instalar las dependencias: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `pyarrow`, `optuna` y `scipy`.
3. Ejecutar primero `AA_TP1_G8_EDA.ipynb`, que genera los archivos `.parquet`, y luego el notebook de cada modelo. Los notebooks de modelos también pueden leer los `.parquet` directamente desde este repositorio.
4. `AA_TP1_G8_figuras_informe.ipynb` genera todas las figuras del informe. Reutiliza los valores guardados en `datos_curvas/`; para recalcular una curva desde cero alcanza con borrar su `.csv`.

Las particiones y los modelos usan semillas fijas (`random_state`), por lo que los resultados son reproducibles. El notebook de ensamble lee las predicciones que guardan los notebooks de regresión logística, SVM y árboles en una carpeta `outputs/` local.

## Herramientas

Python, pandas, scikit-learn, Optuna, matplotlib y seaborn.
