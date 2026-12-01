# API de Catálogo de Streaming y Sistema de Recomendación (PI MLOps)

Proyecto Integrador de Ingeniería de Datos, Análisis Exploratorio y Machine Learning aplicado a un catálogo unificado de plataformas de streaming (**Netflix, Amazon Prime, Hulu y Disney+**) junto con más de dos millones de valoraciones de usuarios.

- **API desplegada (Render):** https://pi-mlops-streaming.onrender.com
- **Documentación interactiva (Swagger UI):** https://pi-mlops-streaming.onrender.com/docs

> **Nota sobre el plan gratuito de Render:** si la instancia permanece inactiva durante ~15 minutos entra en reposo (*spin down*). La primera consulta puede demorar alrededor de 50 segundos en reactivar el servicio; las consultas posteriores responden de forma inmediata.

---

## Estructura del repositorio

| Archivo | Descripción |
| :--- | :--- |
| `01_ETL.ipynb` | Extracción, limpieza, normalización de fechas/duraciones, depuración de valoraciones y exportación a Parquet. |
| `02_EDA.ipynb` | Análisis exploratorio: nulos por plataforma, duplicados, composición, duraciones, análisis estadístico de valoraciones y nube de palabras. |
| `03_recomendacion.ipynb` | Construcción y evaluación cuantitativa del sistema de recomendación basado en contenido (TF-IDF + similitud del coseno). |
| `main.py` | API REST en FastAPI con los 7 endpoints de consulta y recomendación. |
| `catalogo_procesado.parquet` | Dataset final limpio y liviano (`4.96 MB`) consumido directamente por la API. |
| `requirements.txt` | Dependencias mínimas requeridas para el despliegue en producción. |

*(Los archivos CSV originales y el archivo intermedio de valoraciones no se incluyen en el repositorio para mantenerlo liviano y respetando los límites de memoria de Render).*

---

## 1. Pipeline ETL (`01_ETL.ipynb`)

- **Unificación de catálogos:** se consolidaron **22.998 títulos** con identificadores únicos prefijados por plataforma (`n`, `a`, `h`, `d`): Netflix (`8.807`), Amazon Prime (`9.668`), Hulu (`3.073`) y Disney+ (`1.450`).
- **Corrección de inconsistencias en `rating` y `duration`:** se detectaron y corrigieron **295 registros** cuya duración había sido cargada erróneamente en `rating` (`292` en Hulu y `3` en Netflix), trasladando el dato a `duration` y dejando `rating` como nulo real.
- **Separación de duración y fechas:** se descompuso `duration` en `duration_int` (`Int64`) y `duration_type` (`minutos` / `temporadas`), y se normalizó `date_added` a `datetime` derivando `mes_incorporacion` y `dia_incorporacion` en español sin imputar valores faltantes.
- **Campos multivalor:** `director`, `cast`, `country` y `listed_in` se transformaron en listas limpias para permitir búsquedas por coincidencia exacta sin falsos positivos por subcadenas.
- **Depuración de valoraciones:** se unificaron `rating1.csv` (`524.289` filas) y `rating2.csv` (`1.500.000` filas), validando `0` IDs huérfanos y `0` nulos. Se eliminaron **22.612 valoraciones duplicadas** (mismo `userId` y `movieId`), conservando la valoración más reciente según `timestamp`, resultando en **2.001.677 valoraciones limpias** agregadas por título (`score_count` y `score_mean`).
- **Exportación:** guardado en `catalogo_procesado.parquet` (`4.96 MB`) para preservar tipos nativos (listas, fechas y enteros anulables) y minimizar el uso de RAM.

---

## 2. Hallazgos clave del EDA (`02_EDA.ipynb`)

- **Patrones de nulos por plataforma:**
  - **Amazon Prime** presenta **98,40%** de nulos en `date_added` y **93,05%** en `country` (los endpoints de mes/día prácticamente no reflejan su catálogo).
  - **Hulu** presenta **100,00%** de nulos en `cast`, **99,90%** en `director`, **6,09%** en `duration_int` y **0,13%** en `description` (no aporta registros a `get_actor` ni `get_director`).
- **Duplicados y anomalías:** se detectaron **50 filas** con título repetido dentro de una misma plataforma (`34` en Amazon Prime, `12` en Netflix, `4` en Hulu), **878 títulos** compartidos entre múltiples plataformas y registros internos de prueba en Amazon Prime (ej. `ACT 2 - Series 10`, `Testing title`).
- **Composición y duración:** predominan las películas (`71,7%` frente a `28,3%` de series), salvo en Hulu donde las series superan levemente a las películas. Las `16.232` películas con duración en minutos presentan una media de **93,57 min** y mediana de **94 min** (rango IQR: `39` a `151` min), con valores extremos de `0 min` (registros de prueba/error) y hasta `601 min` (videos reales de sonido ambiente para dormir en Amazon Prime).
- **Análisis crítico de valoraciones:**
  - La desviación estándar observada de `score_mean` entre títulos es **0,1144**, prácticamente idéntica a la esperada por puro azar (**0,1142**, con promedios concentrados entre `2,92` y `3,99`). Esto indica que los promedios por título no distinguen calidad real.
  - Por el contrario, entre los `13.088` usuarios con al menos 20 votos, la desviación estándar observada es **0,4733** frente a **0,0882** esperada por azar, confirmando diferencias sistemáticas por usuario.
  - **Umbral para `votos_titulo`:** el percentil 90 de valoraciones por título es `99`, por lo que se adoptó el umbral de **100 valoraciones** (selecciona el **9,1%** superior del catálogo: `2.085` títulos).

---

## 3. Sistema de Recomendación (`03_recomendacion.ipynb`)

- **Enfoque seleccionado:** filtrado basado en contenido mediante **TF-IDF + similitud del coseno** (`linear_kernel`) sobre la concatenación de `description` y `listed_in`.
- **Descarte de filtrado colaborativo:** dado que el EDA demostró que las valoraciones están distribuidas casi al azar entre títulos, un enfoque colaborativo no aportaría señal real de similitud.
- **Evaluación cuantitativa (muestra de 200 títulos al azar — proporción de recomendaciones que comparten al menos un género):**
  - Línea base al azar: **13,60%**
  - TF-IDF solo descripción: **27,00%**
  - **TF-IDF descripción + géneros (modelo en producción): 48,70%**
- **Limpieza de candidatos y eficiencia en memoria:** se excluyeron **41 registros** internos de prueba/relleno y descripciones menores a 10 caracteres como candidatos a recomendar (manteniendo los `22.998` títulos intactos en el catálogo). La similitud se calcula bajo demanda (vector consulta contra matriz dispersa TF-IDF) para operar holgadamente dentro del límite de 512 MB de RAM.

---

## 4. Endpoints de la API (`main.py`)

Todas las consultas normalizan mayúsculas, espacios sobrantes y tildes, y devuelven códigos HTTP apropiados (`400` para entradas inválidas, `404` para elementos no encontrados).

| Método | Endpoint | Descripción | Ejemplo |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Estado del servicio y total de títulos cargados | `/` |
| `GET` | `/cantidad_filmaciones_mes/{mes}` | Cantidad de títulos incorporados en un mes en español | `/cantidad_filmaciones_mes/septiembre` |
| `GET` | `/cantidad_filmaciones_dia/{dia}` | Cantidad de títulos incorporados en un día de la semana | `/cantidad_filmaciones_dia/miercoles` |
| `GET` | `/score_titulo/{titulo}` | Título, plataforma, año de estreno y score promedio (devuelve todas las coincidencias si se repite) | `/score_titulo/10 Things I Hate About You` |
| `GET` | `/votos_titulo/{titulo}` | Cantidad de valoraciones y promedio si alcanza el umbral de 100 votos | `/votos_titulo/Toy Story` |
| `GET` | `/get_actor/{nombre_actor}` | Cantidad de títulos, score promedio y plataformas por nombre exacto | `/get_actor/Adam Sandler` |
| `GET` | `/get_director/{nombre_director}` | Promedio general y detalle de títulos dirigidos por nombre exacto | `/get_director/Quentin Tarantino` |
| `GET` | `/recomendacion/{titulo}` | Lista de 5 títulos recomendados por similitud de contenido | `/recomendacion/Breaking Bad` |

---

## 5. Ejecución local

```bash
pip install -r requirements.txt
uvicorn main:app --reload
