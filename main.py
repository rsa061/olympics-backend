import os  
import pickle
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from snowflake.connector import connect

app = FastAPI(
    title="Olympus Analytics API",
    description="API REST para la predicción de medallas olímpicas en tiempo real",
    version="1.0.0"
)


SNOWFLAKE_CREDS = {
    'user': os.environ.get('SNOWFLAKE_USER', 'adrianrs2510'),
    'password': os.environ.get('SNOWFLAKE_PASSWORD'),
    'account': os.environ.get('SNOWFLAKE_ACCOUNT', 'BJTRIPU-XG32471'),
    'warehouse': os.environ.get('SNOWFLAKE_WAREHOUSE', 'COMPUTE_WH'),
    'database': os.environ.get('SNOWFLAKE_DATABASE', 'DEV_OLYMPICS_GOLD_DB'),
    'schema': os.environ.get('SNOWFLAKE_SCHEMA', 'GOLD')
}

# 3. Cargar el modelo entrenado en memoria al arrancar la API
try:
    with open('modelo_olimpico.pkl', 'rb') as f:
        ml_model = pickle.load(f)
    print("✅ Modelo predictivo cargado correctamente en la API.")
except Exception as e:
    print(f"❌ Error crítico al cargar el modelo: {e}")

# Definir el orden de las columnas exactas que espera XGBoost
FEATURES_ORDER = ['ANIO', 'TOTAL_RESULTS', 'EVENTS_PARTICIPATED', 'MEDALS_LAST_GAMES', 'MEDALS_2_GAMES_AGO', 'COUNTRY_SUCCESS_RATE']

# 4. Definir el esquema de la petición (Request Body) mediante Pydantic
class PredictionInput(BaseModel):
    id_pais: str              # Ej: "ESP"
    disciplina: str           # Ej: "TENNIS"
    estimados_atletas: int = 4
    sub_eventos: int = 3
    anio_proximo: int = 2028

# =================================================================
# ENDPOINTS DE LA API
# =================================================================

@app.get("/")
def root():
    return {"status": "online", "message": "Servidor de Olympus Analytics operativo [cite: 1]"}

@app.post("/predict")
def predict_medal(payload: PredictionInput):
    id_pais_upper = payload.id_pais.upper()
    disciplina_upper = payload.disciplina.upper()
    
    # Consulta SQL optimizada para extraer la última fila de métricas normalizadas
    query_realtime = f"""
        WITH base AS (
            SELECT 
                f.id_pais, f.disciplina, g.anio, f.total_medals,
                LAG(f.total_medals, 1) OVER (PARTITION BY f.id_pais, f.disciplina ORDER BY g.anio) as medals_last_games,
                LAG(f.total_medals, 2) OVER (PARTITION BY f.id_pais, f.disciplina ORDER BY g.anio) as medals_2_games_ago,
                AVG(CASE WHEN f.total_medals > 0 THEN 1 ELSE 0 END) OVER (PARTITION BY f.id_pais ORDER BY g.anio ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) as country_success_rate
            FROM DEV_OLYMPICS_GOLD_DB.gold.fct_country_sport_games f
            INNER JOIN DEV_OLYMPICS_GOLD_DB.gold.dim_games g ON f.id_juego = g.cod_juego
            WHERE g.estacion = 'SUMMER'
        )
        SELECT 
            COALESCE(medals_last_games, 0) as medals_last_games,
            COALESCE(medals_2_games_ago, 0) as medals_2_games_ago,
            COALESCE(country_success_rate, 0) as country_success_rate
        FROM base
        WHERE id_pais = '{id_pais_upper}' AND disciplina = '{disciplina_upper}'
        ORDER BY anio DESC
        LIMIT 1
    """
    
    # Interrogar a Snowflake en caliente
    try:
        conn = connect(**SNOWFLAKE_CREDS)
        df_live = pd.read_sql(query_realtime, conn)
        conn.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error de conexión con Snowflake: {str(e)}")
    
    # Validar si Snowflake devolvió datos para esa combinación
    if df_live.empty:
        raise HTTPException(
            status_code=404, 
            detail=f"No se encontraron registros para el país '{id_pais_upper}' en la disciplina '{disciplina_upper}'."
        )

    # Extraer las métricas calculadas en Snowflake
    med_pasadas = float(df_live['MEDALS_LAST_GAMES'].iloc[0])
    med_2_atras = float(df_live['MEDALS_2_GAMES_AGO'].iloc[0])
    tasa_exito_pais = float(df_live['COUNTRY_SUCCESS_RATE'].iloc[0])

    # Construir la estructura de entrada para el modelo
    input_data = pd.DataFrame([{
        'ANIO': payload.anio_proximo,
        'TOTAL_RESULTS': payload.estimados_atletas,
        'EVENTS_PARTICIPATED': payload.sub_eventos,
        'MEDALS_LAST_GAMES': med_pasadas,
        'MEDALS_2_GAMES_AGO': med_2_atras,
        'COUNTRY_SUCCESS_RATE': tasa_exito_pais
    }])
    
    # Asegurar orden exacto de las features y realizar la predicción probabilística
    input_data = input_data[FEATURES_ORDER]
    probabilidad_medalla = float(ml_model.predict_proba(input_data)[0][1])

    # Devolver JSON estructurado con la información
    return {
        "metadata": {
            "id_pais": id_pais_upper,
            "disciplina": disciplina_upper,
            "anio_prediccion": payload.anio_proximo
        },
        "features_extraidas_snowflake": {
            "medallas_ultima_edicion": int(med_pasadas),
            "medallas_dos_ediciones_atras": int(med_2_atras),
            "tasa_efectividad_historica_pais": round(tasa_exito_pais, 4)
        },
        "prediccion_modelo": {
            "probabilidad_medalla": round(probabilidad_medalla, 4),
            "probabilidad_sin_podio": round(1 - probabilidad_medalla, 4)
        }
    }
