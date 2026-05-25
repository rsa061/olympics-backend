# 🔌 Olympus Analytics - Real-Time Prediction API (FastAPI)

Este repositorio aloja la API REST de Olympus Analytics, encargada de servir las predicciones de Machine Learning en tiempo real. Está construida con FastAPI y desplegada en la nube a través de los servidores de Render.

## 🔄 Funcionamiento del Motor en Caliente
Cuando la API recibe una petición HTTP POST en el endpoint `/predict`, el backend realiza las siguientes acciones concurrentes en milisegundos:
1. Conecta de forma segura a **Snowflake** a través del conector oficial de Python.
2. Lanza una consulta analítica en tiempo real sobre la tabla de hechos `fct_country_sport_games` para recuperar el historial físico y la tasa normalizada del país consultado.
3. Alimenta el vector de entrada del modelo `XGBoost` cargado en memoria con dichos datos históricos.
4. Devuelve la probabilidad exacta en un formato JSON limpio listo para su consumo externo.

## 🔐 Gobernanza y Seguridad del Dato (Variables de Entorno)
Siguiendo las directrices estrictas de seguridad de la información, el código fuente **nunca** almacena contraseñas o credenciales en texto plano. Los datos de acceso a Snowflake se gestionan mediante variables de entorno del sistema operativo.

### Configuración Local:
Antes de levantar el servidor, configura tus credenciales en la terminal de tu sistema operativo:
```bash
export SNOWFLAKE_USER="tu_usuario"
export SNOWFLAKE_PASSWORD="tu_contraseña_secreta"
export SNOWFLAKE_ACCOUNT="tu_identificador_cuenta"
