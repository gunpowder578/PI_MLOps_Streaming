# Proyecto Final — Ingeniería de Datos y Sistema de Recomendación (MLOps)

Flujo completo de ingeniería de datos y despliegue en la nube sobre un catálogo unificado de plataformas de streaming (**Netflix, Amazon Prime, Hulu y Disney+**) y más de 2 millones de valoraciones de usuarios. Incluye procesos de **ETL**, **EDA**, un **sistema de recomendación basado en contenido** y una **API REST con FastAPI** publicada en **Render**.

- **API desplegada:** https://pi-mlops-streaming.onrender.com
- **Documentación interactiva (Swagger UI):** https://pi-mlops-streaming.onrender.com/docs

> **Nota sobre el plan gratuito de Render:** tras ~15 minutos de inactividad, la instancia entra en suspensión. La primera consulta posterior puede demorar alrededor de 50 segundos en reactivar el servicio; las consultas siguientes responden en milisegundos.

---

## Tecnologías utilizadas

- **Lenguaje y notebooks:** Python 3, Google Colab / Jupyter Notebook
- **Procesamiento y análisis de datos:** Pandas, NumPy, PyArrow (Parquet)
- **Visualización:** Matplotlib, Seaborn, WordCloud
- **Sistema de recomendación:** scikit-learn (`TfidfVectorizer`, `linear_kernel`)
- **API y despliegue:** FastAPI, Uvicorn, GitHub, Render

---

## Estructura del repositorio

| Archivo | Descripción |
| :--- | :--- |
| `01_ETL.ipynb` | Extracción, limpieza, normalización, depuración de duplicados y exportación a Parquet. |
| `02_EDA.ipynb` | Análisis exploratorio de datos, detección de anomalías, análisis crítico de valoraciones y nube de palabras. |
| `03_recomendacion.ipynb` | Modelo TF-IDF + similitud del coseno, evaluación sobre 200 títulos al azar y depuración de candidatos. |
| `catalogo_procesado.parquet` | Catálogo unificado y limpio con valoraciones agregadas (22.998 títulos, 18 columnas, 4,96 MB). |
| `main.py` | Código de la API en FastAPI con los 7 endpoints solicitados. |
| `requirements.txt` | Dependencias mínimas de producción para el despliegue en Render. |
| `.gitignore` | Exclusión de entornos virtuales, archivos temporales y datasets crudos pesados. |
| `README.md` | Documentación técnica, decisiones, limitaciones y evidencia de funcionamiento. |

---

## 1. Etapa 1 — ETL (`01_ETL.ipynb`)

- **Unificación de catálogos:** se integraron las 4 fuentes generando una clave única `id` (`prefijo + show_id`) y la columna `plataforma`: Netflix (**8.807**), Amazon Prime (**9.668**), Hulu (**3.073**) y Disney+ (**1.450**), sumando exactamente **22.998 títulos** con 100% de IDs únicos.
- **Inconsistencias de Hulu (y Netflix):** se detectaron y corrigieron **295 registros** (292 en Hulu y 3 en Netflix) donde la duración figuraba en la columna `rating`, trasladando el valor a `duration` y dejando `rating` como nulo real (`NaN`).
- **Normalización de duración y fechas:** se dividió `duration` en `duration_int` (`Int64`) y `duration_type` (`minutos`: 16.232; `temporadas`: 6.579; nulos: 187). `date_added` se convirtió a `datetime` (`AAAA-mm-dd`) sin imputar nulos, `release_year` quedó como `Int64`, y se derivaron `mes_incorporacion` y `dia_incorporacion` en español.
- **Campos multivalor:** `director`, `cast`, `country` y `listed_in` se convirtieron en listas reales de Python (manteniendo los faltantes como `None`), permitiendo búsquedas exactas por elemento sin recurrir a subcadenas.
- **Depuración y agregación de valoraciones:** se unieron `rating1.csv` (524.289) y `rating2.csv` (1.500.000) totalizando **2.024.289** registros (0 nulos, 0 `movieId` sin correspondencia en catálogo, rango `0.5` a `5.0`). Se detectaron y eliminaron **22.612** valoraciones duplicadas del mismo usuario para un mismo título conservando la más reciente según `timestamp`, quedando **2.001.677** valoraciones válidas que cubren los **22.998 títulos** (0 títulos sin votos).
- **Criterio de exportación:** se guardó en formato **Parquet** (`4,96 MB`) para conservar tipos nativos (listas, fechas, `Int64`) y mantener el repositorio liviano sin subir los CSV originales.

---

## 2. Etapa 2 — EDA (`02_EDA.ipynb`)

- **Nulos por plataforma:**
  - **Amazon Prime:** **98,40%** de nulos en `date_added` y **93,05%** en `country`.
  - **Hulu:** **100,00%** de nulos en `cast`, **99,90%** en `director`, **6,09%** en `duration_int` y **0,13%** en `description`.
- **Duplicados y registros de relleno:** se identificaron **50 filas** con títulos repetidos dentro de una misma plataforma (34 en Amazon Prime, 12 en Netflix, 4 en Hulu) y **878 títulos únicos** compartidos entre distintas plataformas. También se detectaron registros internos de prueba/onboarding en Amazon Prime (ej. `ACT 4 - Title before 1C onboarding`, `Asin_tombstone_test_target`) con duración `0` o descripciones de un solo carácter.
- **Composición y duración:** predominan las películas (**71,7%**, 16.481) frente a las series (**28,3%**, 6.517), con estrenos de **1920 a 2021** y pico en 2019. Las 16.232 películas con duración en minutos tienen media de **93,57 min** y mediana de **94 min** (rango normal IQR: 39 a 151 min); los valores máximos (541–601 min) corresponden a videos reales de sonido ambiente para dormir en Amazon Prime.
- **Análisis crítico de valoraciones:**
  - **Por título:** la desviación estándar observada de los promedios (**0,1144**, rango 2,92 a 3,99) es prácticamente idéntica a la esperada por puro azar ($\sigma/\sqrt{n}$ = **0,1142**). Esto indica que los puntajes promedio no distinguen calidad real entre títulos, aspecto clave al interpretar `score_titulo` y `votos_titulo`.
  - **Por usuario:** entre los 13.088 usuarios con al menos 20 votos, la desviación estándar observada (**0,4733**, rango 0,50 a 5,00) supera en más de 5 veces a la esperada por azar (**0,0882**), demostrando perfiles consistentes por usuario.
  - **Umbral elegido para `votos_titulo`:** dado que el percentil 90 de valoraciones por título es 99, se fijó el umbral mínimo en **100 valoraciones**, que selecciona al **9,1% superior del catálogo** (2.085 títulos).
- **Nube de palabras:** las descripciones están dominadas por términos de vínculos humanos (`family`, `love`, `friend`, `home`, `father`, `mother`) junto con acción y suspenso (`adventure`, `fight`, `secret`, `murder`, `crime`).

---

## 3. Etapa 3 — Sistema de Recomendación (`03_recomendacion.ipynb`)

- **Enfoque seleccionado:** filtrado basado en contenido mediante **TF-IDF + similitud del coseno** (`linear_kernel`) aplicado sobre `description` + `listed_in`.
- **Descarte de filtrado colaborativo:** se descartó utilizar las valoraciones de usuarios para recomendar debido a que el EDA demostró que los puntajes asignados a los títulos presentan una variabilidad equivalente al azar (`0,1144` observada vs. `0,1142` teórica).
- **Evaluación cuantitativa (muestra reproducible de 200 títulos al azar, proporción de recomendaciones que comparten al menos un género):**

| Enfoque | Acierto de género |
| :--- | :---: |
| Línea base (5 títulos al azar) | 13,60% |
| TF-IDF solo descripción | 27,00% |
| **TF-IDF descripción + géneros (en producción)** | **48,70%** |

> **Interpretación:** el salto al 48,70% al incorporar `listed_in` debe interpretarse con cautela porque el género forma parte de la misma métrica que se evalúa; aun así, incluso usando solo la descripción (27,00%) el modelo duplica la línea base aleatoria (13,60%).

- **Depuración cualitativa y memoria:** se excluyeron **41 registros** de prueba/relleno (títulos internos de Amazon Prime y sinopsis menores a 10 caracteres) como candidatos a recomendar, conservando los 22.998 títulos en el catálogo. La similitud se calcula bajo demanda (1 fila contra la matriz dispersa TF-IDF) para no exceder los 512 MB de RAM en Render.

---

## 4. Evidencia de funcionamiento — Endpoints de la API (`main.py`)

Todas las rutas normalizan mayúsculas, espacios y tildes, devuelven códigos HTTP `200`, `400` o `404`, y cargan el catálogo procesado una sola vez al iniciar la aplicación.

### 1) `GET /cantidad_filmaciones_mes/{mes}`
**Consulta:** `GET /cantidad_filmaciones_mes/septiembre`
```json
{
  "mensaje": "1200 cantidad de títulos fueron incorporados al catálogo en el mes de septiembre.",
  "mes": "septiembre",
  "cantidad": 1200,
  "nota": "Se calcula solo sobre registros con fecha de incorporación cargada (Amazon Prime tiene 98.4% de fechas nulas)."
}
```

### 2) `GET /cantidad_filmaciones_dia/{dia}`
**Consulta:** `GET /cantidad_filmaciones_dia/miercoles`
```json
{
  "mensaje": "1838 cantidad de títulos fueron incorporados al catálogo en los días miércoles.",
  "dia": "miércoles",
  "cantidad": 1838,
  "nota": "Se calcula solo sobre registros con fecha de incorporación cargada (Amazon Prime tiene 98.4% de fechas nulas)."
}
```

### 3) `GET /score_titulo/{titulo}`
**Consulta:** `GET /score_titulo/The Hateful Eight: Extended Version`
```json
{
  "mensaje": "El título The Hateful Eight: Extended Version (plataforma netflix) fue estrenado en el año 2015 con un score promedio de 3.52.",
  "titulo": "The Hateful Eight: Extended Version",
  "plataforma": "netflix",
  "tipo": "TV Show",
  "anio_estreno": 2015,
  "score_promedio": 3.52
}
```
*(Cuando un título aparece en más de una plataforma, como `10 Things I Hate About You`, el endpoint devuelve todas las coincidencias indicando plataforma y año de estreno).*

### 4) `GET /votos_titulo/{titulo}`
**Consulta (ejemplo por debajo del umbral de 100 valoraciones):** `GET /votos_titulo/Toy Story`
```json
{
  "mensaje": "El título 'Toy Story' (plataforma disney_plus, año 1995) no cumple con el mínimo requerido de 100 valoraciones, por lo que no se devuelven valores."
}
```
*(Cuando el título cuenta con 100 o más valoraciones, devuelve el año de estreno, la cantidad total de valoraciones y su score promedio).*

### 5) `GET /get_actor/{nombre_actor}`
**Consulta:** `GET /get_actor/Adam Sandler`
```json
{
  "mensaje": "El actor Adam Sandler ha participado en 21 títulos, con un score promedio de 3.51 por título.",
  "actor": "Adam Sandler",
  "cantidad_titulos": 21,
  "score_promedio": 3.51,
  "plataformas": [
    "disney_plus",
    "netflix"
  ],
  "nota": "Hulu posee 100% de valores nulos en 'cast', por lo que no aporta registros a esta consulta."
}
```

### 6) `GET /get_director/{nombre_director}`
**Consulta:** `GET /get_director/Quentin Tarantino`
```json
{
  "mensaje": "El director Quentin Tarantino ha dirigido 8 títulos, con un score promedio de 3.56.",
  "director": "Quentin Tarantino",
  "cantidad_titulos": 8,
  "score_promedio": 3.56,
  "titulos": [
    {
      "titulo": "The Hateful Eight: Extended Version",
      "anio_estreno": 2015,
      "plataforma": "netflix",
      "tipo": "TV Show",
      "duracion": "1 temporada",
      "score_promedio": 3.52
    }
  ],
  "nota": "Hulu posee 99.9% de valores nulos en 'director'."
}
```
*(La respuesta completa en `/docs` incluye el detalle de los 8 títulos ordenados por año de estreno).*

### 7) `GET /recomendacion/{titulo}`
**Consulta:** `GET /recomendacion/Toy Story`
```json
{
  "mensaje": "Recomendaciones basadas en contenido para 'Toy Story'.",
  "titulo_consultado": "Toy Story",
  "plataforma_referencia": "disney_plus",
  "recomendaciones": [
    "Toy Story 3",
    "Toy Story 2",
    "Up",
    "Toy Story Toons: Small Fry",
    "The Fox and the Hound 2"
  ]
}
```

---

## Decisiones tomadas y limitaciones conocidas

- **Fechas de incorporación vs. estreno:** `date_added` refleja la fecha de alta en la plataforma (casi vacía en Amazon Prime) y no el estreno; para el año de estreno se utiliza exclusivamente `release_year`.
- **Cobertura incompleta de metadatos:** `get_actor` y `get_director` prácticamente no incluyen títulos de Hulu por ausencia de datos en origen; las taxonomías de género (`Drama` vs. `Dramas`) y clasificaciones (`TV-MA` vs. `18+`) varían según cada plataforma y se conservaron sin alteraciones arbitrarias.
- **Interpretación de scores:** las diferencias pequeñas entre promedios de títulos no implican mayor o menor calidad real debido a la distribución aleatoria detectada en el EDA.
- **Búsqueda exacta:** las consultas por título, actor o director exigen coincidencia exacta (normalizada sin mayúsculas ni tildes) para evitar falsos positivos por subcadenas.

---

## Instrucciones para ejecución local

```bash
# 1. Clonar el repositorio
git clone <[https://github.com/gunpowder578/PI_MLOps_Streaming.git](https://github.com/gunpowder578/PI_MLOps_Streaming.git)>
cd PI_MLOps_Streaming

# 2. Crear y activar el entorno virtual
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux / macOS:
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Iniciar la API localmente
uvicorn main:app --reload
```

Una vez iniciado el servidor, abrir la documentación interactiva en `http://127.0.0.1:8000/docs`.
