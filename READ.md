# Proyecto Integrador MLOps — Catálogo de Streaming y Sistema de Recomendación

API REST desarrollada con **FastAPI** y desplegada en **Render** que unifica los catálogos de **Netflix, Amazon Prime, Hulu y Disney+** junto con más de 2 millones de valoraciones de usuarios, incorporando un sistema de recomendación basado en contenido (**TF-IDF + similitud del coseno**).

- **API desplegada:** https://pi-mlops-streaming.onrender.com
- **Documentación interactiva (Swagger UI):** https://pi-mlops-streaming.onrender.com/docs


---


## Estructura del repositorio

| Archivo | Descripción |
| :--- | :--- |
| `01_ETL.ipynb` | Extracción, limpieza, normalización, depuración de duplicados y generación de `catalogo_procesado.parquet`. |
| `02_EDA.ipynb` | Análisis exploratorio de datos: nulos por plataforma, duplicados, composición, outliers de duración, análisis crítico de valoraciones y nube de palabras. |
| `03_recomendacion.ipynb` | Construcción, evaluación cuantitativa (200 títulos al azar) y depuración cualitativa del sistema de recomendación. |
| `catalogo_procesado.parquet` | Dataset unificado y limpio listo para producción (22.998 títulos, 18 columnas, 4,96 MB). |
| `main.py` | Aplicación FastAPI con los 7 endpoints solicitados y cálculo bajo demanda de recomendaciones. |
| `requirements.txt` | Dependencias mínimas necesarias para el despliegue en producción. |

---

## 1. Proceso de ETL (`01_ETL.ipynb`)

- **Unificación de catálogos:** se integraron 4 fuentes con un identificador único (`id` con prefijo de plataforma + `show_id`): Netflix (**8.807**), Amazon Prime (**9.668**), Hulu (**3.073**) y Disney+ (**1.450**), totalizando **22.998 títulos** con 100% de IDs únicos.
- **Corrección de inconsistencias en `rating`/`duration`:** se detectaron y corrigieron **295 registros** (292 en Hulu y 3 en Netflix) donde la duración estaba cargada erróneamente en `rating`, trasladándola a `duration` y dejando `rating` como nulo real (`NaN`).
- **Normalización de duración y fechas:** se separó `duration` en `duration_int` (`Int64`) y `duration_type` (`minutos`: 16.232 / `temporadas`: 6.579 / nulos: 187). Se convirtió `date_added` a formato fecha (`datetime64`) sin imputar nulos y se derivaron `mes_incorporacion` y `dia_incorporacion` en español.
- **Campos multivalor:** `director`, `cast`, `country` y `listed_in` se transformaron en listas reales de Python (respetando los nulos como `None`) para habilitar búsquedas exactas por elemento en lugar de subcadenas.
- **Depuración de valoraciones:** se unieron `rating1.csv` (524.289 filas) y `rating2.csv` (1.500.000 filas) totalizando **2.024.289** registros (0 nulos, 0 IDs sin correspondencia en catálogo, rango `0.5` a `5.0`). Se eliminaron **22.612** valoraciones duplicadas del mismo usuario para el mismo título conservando la más reciente según `timestamp`, quedando **2.001.677** valoraciones válidas que cubren los **22.998 títulos**.
- **Formato de salida:** se exportó en **Parquet** (`4,96 MB`) para preservar tipos nativos (listas, fechas, `Int64`) y optimizar el arranque y consumo de memoria en Render.

---

## 2. Hallazgos principales del EDA (`02_EDA.ipynb`)

- **Nulos por plataforma:**
  - **Amazon Prime** presenta **98,40%** de nulos en `date_added` y **93,05%** en `country`.
  - **Hulu** presenta **100,00%** de nulos en `cast`, **99,90%** en `director`, **6,09%** en `duration_int` y **0,13%** en `description`.
- **Duplicados y anomalías de catálogo:** existen **50 filas** con título repetido dentro de la misma plataforma (34 en Amazon Prime, 12 en Netflix y 4 en Hulu) y **878 títulos únicos** compartidos entre más de una plataforma. Además, se detectaron registros internos de prueba/onboarding en Amazon Prime (ej. `ACT 4 - Title before 1C onboarding`, `Asin_tombstone_test_target`) con duración `0` o descripciones de un carácter.
- **Composición y duración:** predominan las películas (**71,7%** — 16.481) frente a las series (**28,3%** — 6.517), con estrenos de **1920 a 2021** y pico en 2019. Las películas con duración en minutos tienen media de **93,57 min** y mediana de **94 min** (rango IQR: 39 a 151 min), con outliers legítimos de 541–601 min correspondientes a videos de sonido ambiente para dormir en Amazon Prime.
- **Análisis crítico de valoraciones:**
  - La desviación estándar observada de los promedios por título (**0,1144**, rango 2,92–3,99) es prácticamente idéntica a la esperada por azar (**0,1142**), lo que demuestra que los puntajes promedio no reflejan diferencias reales de calidad entre títulos.
  - En cambio, entre los 13.088 usuarios con al menos 20 votos, la desviación estándar observada (**0,4733**) supera en más de 5 veces a la esperada por azar (**0,0882**), evidenciando perfiles de puntuación consistentes por usuario.
  - **Umbral para `votos_titulo`:** dado que el percentil 90 es 99 votos, se fijó un umbral mínimo de **100 valoraciones**, que selecciona al **9,1% superior del catálogo** (2.085 títulos).

---

## 3. Sistema de Recomendación (`03_recomendacion.ipynb`)

- **Enfoque elegido:** filtrado basado en contenido mediante **TF-IDF + similitud del coseno** (`linear_kernel`) sobre la concatenación de `description` y `listed_in`.
- **Descarte de filtrado colaborativo:** fundamentado en el hallazgo del EDA donde las valoraciones resultaron estadísticamente equivalentes al azar respecto de los títulos.
- **Evaluación cuantitativa (muestra reproducible de 200 títulos al azar, proporción de recomendaciones que comparten al menos un género):**

| Modelo evaluado | Acierto de género |
| :--- | :---: |
| Línea base (5 títulos al azar) | 13,60% |
| TF-IDF solo descripción | 27,00% |
| **TF-IDF descripción + géneros (modelo en producción)** | **48,70%** |

- **Depuración de candidatos:** se excluyeron **41 registros** internos de prueba/relleno de Amazon Prime y sinopsis menores a 10 caracteres como candidatos a recomendar, conservando intactos los 22.998 títulos del catálogo.
- **Gestión de memoria:** la similitud se calcula bajo demanda (1 vector contra la matriz dispersa TF-IDF) en lugar de precomputar la matriz completa de 22.998 × 22.998, manteniendo el consumo por debajo del límite de 512 MB de RAM en Render.

---

## 4. Endpoints de la API (`main.py`)

Todas las consultas normalizan mayúsculas, espacios y tildes, y devuelven códigos HTTP apropiados (`200`, `400`, `404`).

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Estado de la API y total de títulos cargados. |
| `GET` | `/cantidad_filmaciones_mes/{mes}` | Cantidad de títulos incorporados en un mes en español (ej. `septiembre`). |
| `GET` | `/cantidad_filmaciones_dia/{dia}` | Cantidad de títulos incorporados un día de la semana (ej. `miercoles` o `sábado`). |
| `GET` | `/score_titulo/{titulo}` | Año de estreno y score promedio de todas las coincidencias de un título. |
| `GET` | `/votos_titulo/{titulo}` | Cantidad de valoraciones y promedio aplicando el umbral mínimo de 100 votos. |
| `GET` | `/get_actor/{nombre_actor}` | Cantidad de títulos y promedio para un actor/actriz (coincidencia exacta). |
| `GET` | `/get_director/{nombre_director}` | Listado de títulos, plataforma, año, duración y promedio de un director/a. |
| `GET` | `/recomendacion/{titulo}` | Devuelve los 5 títulos más similares según TF-IDF + similitud del coseno. |

### Ejecución local

```bash
pip install -r requirements.txt
uvicorn main:app --reload
