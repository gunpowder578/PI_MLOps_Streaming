import os
import unicodedata
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

app = FastAPI(
    title="API de Streaming y Recomendación (PI MLOps)",
    description=(
        "Consulta unificada sobre 22.998 títulos de Netflix, Amazon Prime, Hulu y Disney+ "
        "junto con un sistema de recomendación basado en contenido (TF-IDF + similitud del coseno)."
    ),
    version="1.0.0",
)


# 1. UTILIDADES DE NORMALIZACIÓN
def normalizar_texto(texto) -> str:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def lista_a_set_norm(valor) -> set:
    if isinstance(valor, (list, np.ndarray)):
        return {normalizar_texto(x) for x in valor if pd.notna(x) and str(x).strip() != ""}
    return set()


def unir_lista_texto(valor) -> str:
    if isinstance(valor, (list, np.ndarray)):
        return " ".join(str(x) for x in valor if pd.notna(x))
    return ""



# 2. CARGA DE DATOS Y MODELO TF-IDF AL INICIAR EL SERVIDOR (UNA SOLA VEZ)
RUTAS_POSIBLES = ["catalogo_procesado.parquet", "datos/catalogo_procesado.parquet"]
ruta_parquet = next((r for r in RUTAS_POSIBLES if os.path.exists(r)), None)

if ruta_parquet is None:
    raise FileNotFoundError(
        "No se encontró 'catalogo_procesado.parquet' ni en la raíz ni en 'datos/'."
    )

df = pd.read_parquet(ruta_parquet).reset_index(drop=True)

# Columnas normalizadas en memoria para búsquedas rápidas y exactas
df["title_norm"] = df["title"].apply(normalizar_texto)
df["mes_norm"] = df["mes_incorporacion"].apply(normalizar_texto)
df["dia_norm"] = df["dia_incorporacion"].apply(normalizar_texto)
df["cast_norm"] = df["cast"].apply(lista_a_set_norm)
df["director_norm"] = df["director"].apply(lista_a_set_norm)

# Registros de prueba/relleno excluidos como candidatos a recomendar (detectados en el EDA)
PATRON_PRUEBA = r"^(?:ACT\s+\d+|Series\s+before|Asin_tombstone|Testing title|Movie_Project)"
es_relleno = (
    df["title"].str.contains(PATRON_PRUEBA, case=False, regex=True, na=False)
    | (df["description"].fillna("").str.strip().str.len() < 10)
)

# Matriz dispersa TF-IDF (descripción + géneros): bajo consumo de RAM (< 512 MB en Render)
texto_modelo = df["description"].fillna("") + " " + df["listed_in"].apply(unir_lista_texto)
vectorizador = TfidfVectorizer(stop_words="english")
matriz_tfidf = vectorizador.fit_transform(texto_modelo)

MESES_VALIDOS = {
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
}
DIAS_BONITOS = {
    "lunes": "lunes",
    "martes": "martes",
    "miercoles": "miércoles",
    "jueves": "jueves",
    "viernes": "viernes",
    "sabado": "sábado",
    "domingo": "domingo",
}
UMBRAL_VOTOS = 100



# 3. ENDPOINTS DE LA API
@app.get("/", tags=["Inicio"])
def inicio():
    return {
        "mensaje": "API de Catálogo de Streaming y Recomendación en funcionamiento.",
        "documentacion_interactiva": "/docs",
        "total_titulos_cargados": int(len(df)),
    }


@app.get("/cantidad_filmaciones_mes/{mes}", tags=["Consultas de catálogo"])
def cantidad_filmaciones_mes(mes: str):
    mes_norm = normalizar_texto(mes)
    if mes_norm not in MESES_VALIDOS:
        raise HTTPException(
            status_code=400,
            detail=f"Mes inválido: '{mes}'. Ingresá un mes en español (enero a diciembre).",
        )

    cantidad = int((df["mes_norm"] == mes_norm).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en el mes de {mes_norm}.",
        "mes": mes_norm,
        "cantidad": cantidad,
        "nota": "Se calcula solo sobre registros con fecha de incorporación cargada (Amazon Prime tiene 98.4% de fechas nulas).",
    }


@app.get("/cantidad_filmaciones_dia/{dia}", tags=["Consultas de catálogo"])
def cantidad_filmaciones_dia(dia: str):
    dia_norm = normalizar_texto(dia)
    if dia_norm not in DIAS_BONITOS:
        raise HTTPException(
            status_code=400,
            detail=f"Día inválido: '{dia}'. Ingresá un día de la semana en español (lunes a domingo).",
        )

    dia_mostrar = DIAS_BONITOS[dia_norm]
    cantidad = int((df["dia_norm"] == dia_norm).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en los días {dia_mostrar}.",
        "dia": dia_mostrar,
        "cantidad": cantidad,
        "nota": "Se calcula solo sobre registros con fecha de incorporación cargada (Amazon Prime tiene 98.4% de fechas nulas).",
    }


@app.get("/score_titulo/{titulo}", tags=["Valoraciones"])
def score_titulo(titulo: str):
    consulta = normalizar_texto(titulo)
    coincidencias = df[df["title_norm"] == consulta]

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}' en el catálogo.",
        )

    resultados = []
    for _, fila in coincidencias.iterrows():
        nombre = str(fila["title"])
        plat = str(fila["plataforma"])
        anio = int(fila["release_year"])
        promedio = round(float(fila["score_mean"]), 2)
        resultados.append({
            "mensaje": f"El título {nombre} (plataforma {plat}) fue estrenado en el año {anio} con un score promedio de {promedio}.",
            "titulo": nombre,
            "plataforma": plat,
            "tipo": str(fila["type"]),
            "anio_estreno": anio,
            "score_promedio": promedio,
        })

    if len(resultados) == 1:
        return resultados[0]

    return {
        "mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.",
        "titulo_consultado": titulo,
        "coincidencias_encontradas": len(resultados),
        "resultados": resultados,
    }


@app.get("/votos_titulo/{titulo}", tags=["Valoraciones"])
def votos_titulo(titulo: str):
    consulta = normalizar_texto(titulo)
    coincidencias = df[df["title_norm"] == consulta]

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}' en el catálogo.",
        )

    resultados = []
    for _, fila in coincidencias.iterrows():
        nombre = str(fila["title"])
        plat = str(fila["plataforma"])
        anio = int(fila["release_year"])
        votos = int(fila["score_count"])

        if votos >= UMBRAL_VOTOS:
            promedio = round(float(fila["score_mean"]), 2)
            resultados.append({
                "mensaje": (
                    f"El título {nombre} fue estrenado en el año {anio}. "
                    f"El mismo cuenta con un total de {votos} valoraciones, con un promedio de {promedio}."
                ),
                "titulo": nombre,
                "plataforma": plat,
                "anio_estreno": anio,
                "cantidad_votos": votos,
                "score_promedio": promedio,
            })
        else:
            # Si no cumple el umbral mínimo, solo se informa la condición y no se devuelven valores
            resultados.append({
                "mensaje": (
                    f"El título '{nombre}' (plataforma {plat}, año {anio}) no cumple con el mínimo "
                    f"requerido de {UMBRAL_VOTOS} valoraciones, por lo que no se devuelven valores."
                )
            })

    if len(resultados) == 1:
        return resultados[0]

    return {
        "mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.",
        "titulo_consultado": titulo,
        "coincidencias_encontradas": len(resultados),
        "resultados": resultados,
    }


@app.get("/get_actor/{nombre_actor}", tags=["Personas"])
def get_actor(nombre_actor: str):
    consulta = normalizar_texto(nombre_actor)
    coincidencias = df[df["cast_norm"].apply(lambda conjunto: consulta in conjunto)]

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró al actor/actriz '{nombre_actor}' en el catálogo (búsqueda por nombre completo exacto).",
        )

    cantidad = int(len(coincidencias))
    promedio = round(float(coincidencias["score_mean"].mean()), 2)
    plataformas = sorted(coincidencias["plataforma"].unique().tolist())

    return {
        "mensaje": f"El actor {nombre_actor} ha participado en {cantidad} títulos, con un score promedio de {promedio} por título.",
        "actor": nombre_actor,
        "cantidad_titulos": cantidad,
        "score_promedio": promedio,
        "plataformas": plataformas,
        "nota": "Hulu posee 100% de valores nulos en 'cast', por lo que no aporta registros a esta consulta.",
    }


@app.get("/get_director/{nombre_director}", tags=["Personas"])
def get_director(nombre_director: str):
    consulta = normalizar_texto(nombre_director)
    coincidencias = df[df["director_norm"].apply(lambda conjunto: consulta in conjunto)]

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró al director/a '{nombre_director}' en el catálogo (búsqueda por nombre completo exacto).",
        )

    promedio_general = round(float(coincidencias["score_mean"].mean()), 2)
    titulos = []
    for _, fila in coincidencias.sort_values("release_year", ascending=False).iterrows():
        if pd.notna(fila["duration_int"]):
            dur_val = int(fila["duration_int"])
            dur_tipo = str(fila["duration_type"])
            if dur_val == 1 and dur_tipo == "temporadas":
                dur_tipo = "temporada"
            duracion = f"{dur_val} {dur_tipo}"
        else:
            duracion = None

        titulos.append({
            "titulo": str(fila["title"]),
            "anio_estreno": int(fila["release_year"]),
            "plataforma": str(fila["plataforma"]),
            "tipo": str(fila["type"]),
            "duracion": duracion,
            "score_promedio": round(float(fila["score_mean"]), 2),
        })

    return {
        "mensaje": f"El director {nombre_director} ha dirigido {len(titulos)} títulos, con un score promedio de {promedio_general}.",
        "director": nombre_director,
        "cantidad_titulos": len(titulos),
        "score_promedio": promedio_general,
        "titulos": titulos,
        "nota": "Hulu posee 99.9% de valores nulos en 'director'.",
    }


@app.get("/recomendacion/{titulo}", tags=["Sistema de recomendación"])
def recomendacion(titulo: str):
    consulta = normalizar_texto(titulo)
    coincidencias = df[df["title_norm"] == consulta]

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}' en el catálogo para generar recomendaciones.",
        )

    posicion = coincidencias.index[0]
    similitudes = linear_kernel(matriz_tfidf[posicion], matriz_tfidf).flatten()

    recomendaciones = []
    for i in similitudes.argsort()[::-1]:
        if es_relleno.iat[i]:
            continue
        nombre = str(df.at[i, "title"])
        if df.at[i, "title_norm"] == consulta or nombre in recomendaciones:
            continue
        recomendaciones.append(nombre)
        if len(recomendaciones) == 5:
            break

    return {
        "mensaje": f"Recomendaciones basadas en contenido para '{df.at[posicion, 'title']}'.",
        "titulo_consultado": str(df.at[posicion, "title"]),
        "plataforma_referencia": str(df.at[posicion, "plataforma"]),
        "recomendaciones": recomendaciones,
    }
