"""
API REST para el Modelo de Predicción de Precios
Usa FastAPI para crear un endpoint que permite hacer predicciones
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional
import uvicorn

# Inicializar FastAPI
app = FastAPI(
    title="API de Predicción de Precios",
    description="API REST para predecir precios de propiedades usando modelos de ML",
    version="1.0.0"
)

# Definir rutas
base_dir = Path(__file__).parent
models_dir = base_dir / "models"

# Cargar modelos (se cargan al iniciar la API)
modelos = {}

def cargar_modelos():
    """Carga todos los modelos disponibles"""
    modelos_nombres = {
        "modelo_linear.pkl": "linear",
        "modelo_random_forest.pkl": "random_forest",
        "modelo_xgboost.pkl": "xgboost",
        "modelo_gradient_boosting.pkl": "gradient_boosting",
        "modelo_adaboost.pkl": "adaboost",
        "modelo_svr.pkl": "svr",
        "modelo_neural_network.pkl": "neural_network",
        "modelo_ridge.pkl": "ridge",
        "modelo_lasso.pkl": "lasso",
        "modelo_elasticnet.pkl": "elasticnet",
        "modelo_ajustado.pkl": "ajustado",
        "modelo_mejorado.pkl": "mejorado",
        "modelo_optimizado_gridsearch.pkl": "optimizado"
    }
    
    for archivo, nombre in modelos_nombres.items():
        modelo_file = models_dir / archivo
        if modelo_file.exists():
            modelos[nombre] = joblib.load(modelo_file)

# Cargar modelos al iniciar
cargar_modelos()

# Modelo de datos para la request
class Propiedad(BaseModel):
    tamaño_m2: float
    habitaciones: int
    baños: float
    antiguedad_años: int
    ubicacion: str  # "centro" o "suburbio"
    garaje: str  # "si" o "no"
    balcon: str  # "si" o "no"
    
    class Config:
        schema_extra = {
            "example": {
                "tamaño_m2": 120,
                "habitaciones": 3,
                "baños": 2,
                "antiguedad_años": 10,
                "ubicacion": "suburbio",
                "garaje": "si",
                "balcon": "si"
            }
        }

class PrediccionResponse(BaseModel):
    precio_predicho: float
    modelo_usado: str
    predicciones_todos_modelos: Optional[dict] = None

@app.get("/")
def read_root():
    """Endpoint raíz con información de la API"""
    return {
        "mensaje": "API de Predicción de Precios",
        "version": "1.0.0",
        "modelos_disponibles": list(modelos.keys()),
        "endpoints": {
            "/": "Esta página de información",
            "/predict": "Hacer una predicción (POST)",
            "/predict/{modelo}": "Hacer predicción con modelo específico (POST)",
            "/models": "Listar modelos disponibles (GET)",
            "/health": "Estado de la API (GET)",
            "/docs": "Documentación interactiva (Swagger)"
        }
    }

@app.get("/health")
def health_check():
    """Verificar estado de la API"""
    return {
        "status": "healthy",
        "modelos_cargados": len(modelos),
        "modelos": list(modelos.keys())
    }

@app.get("/models")
def list_models():
    """Listar todos los modelos disponibles"""
    return {
        "modelos_disponibles": list(modelos.keys()),
        "total": len(modelos)
    }

@app.post("/predict", response_model=PrediccionResponse)
def predecir_precio(propiedad: Propiedad, modelo: Optional[str] = None):
    """
    Hacer una predicción de precio usando el modelo especificado o el mejor disponible.
    
    - **tamaño_m2**: Tamaño en metros cuadrados
    - **habitaciones**: Número de habitaciones
    - **baños**: Número de baños
    - **antiguedad_años**: Años de antigüedad
    - **ubicacion**: "centro" o "suburbio"
    - **garaje**: "si" o "no"
    - **balcon**: "si" o "no"
    - **modelo**: (opcional) "linear", "random_forest", o "ajustado"
    """
    # Validar ubicación
    if propiedad.ubicacion.lower() not in ["centro", "suburbio"]:
        raise HTTPException(status_code=400, detail="Ubicación debe ser 'centro' o 'suburbio'")
    
    if propiedad.garaje.lower() not in ["si", "no", "sí"]:
        raise HTTPException(status_code=400, detail="Garaje debe ser 'si' o 'no'")
    
    if propiedad.balcon.lower() not in ["si", "no", "sí"]:
        raise HTTPException(status_code=400, detail="Balcón debe ser 'si' o 'no'")
    
    # Preparar datos
    ubicacion_num = 1 if propiedad.ubicacion.lower() == "centro" else 0
    garaje_num = 1 if propiedad.garaje.lower() in ["si", "sí"] else 0
    balcon_num = 1 if propiedad.balcon.lower() in ["si", "sí"] else 0
    
    datos = pd.DataFrame({
        'tamaño_m2': [propiedad.tamaño_m2],
        'habitaciones': [propiedad.habitaciones],
        'baños': [propiedad.baños],
        'antiguedad_años': [propiedad.antiguedad_años],
        'ubicacion': [ubicacion_num],
        'garaje': [garaje_num],
        'balcon': [balcon_num]
    })
    
    # Seleccionar modelo
    if modelo:
        if modelo not in modelos:
            raise HTTPException(
                status_code=404, 
                detail=f"Modelo '{modelo}' no encontrado. Modelos disponibles: {list(modelos.keys())}"
            )
        modelo_seleccionado = modelos[modelo]
        modelo_nombre = modelo
    else:
        # Usar el mejor modelo disponible (prioridad: optimizado > mejorado > ajustado > xgboost > random_forest > otros)
        prioridad = ['optimizado', 'mejorado', 'ajustado', 'xgboost', 'gradient_boosting', 
                    'random_forest', 'neural_network', 'svr', 'adaboost', 'ridge', 'lasso', 
                    'elasticnet', 'linear']
        
        modelo_seleccionado = None
        modelo_nombre = None
        
        for nombre in prioridad:
            if nombre in modelos:
                modelo_seleccionado = modelos[nombre]
                modelo_nombre = nombre
                break
        
        if modelo_seleccionado is None:
            raise HTTPException(status_code=500, detail="No hay modelos disponibles")
    
    # Hacer predicción
    precio_predicho = modelo_seleccionado.predict(datos)[0]
    
    # Predicciones con todos los modelos disponibles
    predicciones_todos = {}
    for nombre, mod in modelos.items():
        pred = mod.predict(datos)[0]
        predicciones_todos[nombre] = round(float(pred), 2)
    
    return PrediccionResponse(
        precio_predicho=round(float(precio_predicho), 2),
        modelo_usado=modelo_nombre,
        predicciones_todos_modelos=predicciones_todos
    )

@app.post("/predict/{modelo}", response_model=PrediccionResponse)
def predecir_con_modelo_especifico(propiedad: Propiedad, modelo: str):
    """
    Hacer una predicción usando un modelo específico.
    
    Modelos disponibles:
    - **linear**: Regresión Lineal
    - **random_forest**: Random Forest
    - **ajustado**: Random Forest con hiperparámetros optimizados
    """
    return predecir_precio(propiedad, modelo=modelo)

@app.get("/stats")
def obtener_estadisticas():
    """Obtener estadísticas de los modelos"""
    stats = {}
    
    for nombre, modelo in modelos.items():
        if hasattr(modelo, 'feature_importances_'):
            # Random Forest
            stats[nombre] = {
                "tipo": "Random Forest",
                "n_estimators": getattr(modelo, 'n_estimators', 'N/A'),
                "tiene_importancias": True
            }
        else:
            # Linear Regression
            stats[nombre] = {
                "tipo": "Linear Regression",
                "coeficientes": len(modelo.coef_) if hasattr(modelo, 'coef_') else 'N/A',
                "tiene_importancias": False
            }
    
    return {
        "total_modelos": len(modelos),
        "modelos": stats
    }

if __name__ == "__main__":
    print("🚀 Iniciando API de Predicción de Precios...")
    print("📚 Documentación disponible en: http://localhost:8000/docs")
    print("🔍 Health check en: http://localhost:8000/health")
    uvicorn.run(app, host="0.0.0.0", port=8000)

