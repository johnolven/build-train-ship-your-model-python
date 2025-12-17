# Curso de Python: Machine Learning Completo

Este repositorio contiene un proyecto completo de Machine Learning en Python que cubre todo el ciclo de vida de un modelo: desde la carga de datos hasta el ajuste y reentrenamiento.

## 📋 Estructura del Proyecto

```
python2026/
├── data/
│   ├── datos_raw.csv          # Datos originales sin procesar
│   └── datos_limpios.csv       # Datos después de la limpieza (generado)
├── models/
│   ├── modelo_linear.pkl       # Modelo de regresión lineal (generado)
│   ├── modelo_random_forest.pkl # Modelo Random Forest (generado)
│   ├── modelo_ajustado.pkl     # Modelo ajustado (generado)
│   ├── metricas_*.json         # Métricas de los modelos (generado)
│   └── evaluacion_*.png        # Gráficos de evaluación (generado)
├── scripts/
│   ├── 0_ejecutar_todo.py       # Script principal (ejecuta todo el flujo)
│   ├── 1_limpieza_datos.py     # Script de limpieza de datos
│   ├── 2_entrenar_modelo.py    # Script de entrenamiento
│   ├── 3_evaluar_resultados.py  # Script de evaluación
│   ├── 4_ajustar_reentrenar.py  # Script de ajuste y reentrenamiento
│   ├── 5_predecir.py           # Script para hacer predicciones
│   └── 6_feature_engineering.py # Script de feature engineering
├── notebooks/
│   ├── 01_curso_ml_completo.ipynb  # Notebook interactivo con todo el flujo
│   └── README.md                    # Guía de uso de notebooks
├── app.py                      # 🌐 Aplicación web interactiva (Streamlit)
├── api.py                      # 🔌 API REST (FastAPI)
├── test_api.py                 # 🧪 Pruebas de la API
├── requirements.txt            # Dependencias del proyecto
├── INSTRUCCIONES_WEB.md        # Guía de la interfaz web
├── README_API.md               # Guía de la API REST
├── MEJORAS_SUGERIDAS.md        # Lista de mejoras adicionales
└── README.md                   # Este archivo
```

## 🚀 Instalación

1. **Clonar o descargar el repositorio**

2. **Crear un entorno virtual (recomendado):**
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

## 📚 Guía de Uso

### Opción Rápida: Ejecutar Todo el Flujo

Para ejecutar todos los pasos en secuencia:

```bash
python scripts/0_ejecutar_todo.py
```

Este script ejecutará automáticamente todos los pasos del proyecto.

### Paso a Paso: Ejecución Manual

### Paso 1: Limpieza de Datos

Ejecuta el primer script para cargar y limpiar los datos:

```bash
python scripts/1_limpieza_datos.py
```

**¿Qué hace este script?**
- Carga el CSV con datos raw
- Identifica valores faltantes
- Rellena valores faltantes con estrategias apropiadas
- Convierte variables categóricas a numéricas
- Elimina outliers
- Guarda los datos limpios en `data/datos_limpios.csv`

### Paso 2: Entrenamiento de Modelos

Entrena dos modelos diferentes para comparar resultados:

```bash
python scripts/2_entrenar_modelo.py
```

**¿Qué hace este script?**
- Carga los datos limpios
- Divide los datos en entrenamiento y prueba (80/20)
- Entrena un modelo de Regresión Lineal
- Entrena un modelo de Random Forest
- Evalúa ambos modelos con métricas (RMSE, MAE, R²)
- Guarda los modelos y métricas en `models/`

### Paso 3: Evaluación de Resultados

Visualiza y analiza los resultados de los modelos:

```bash
python scripts/3_evaluar_resultados.py
```

**¿Qué hace este script?**
- Carga los modelos entrenados
- Genera predicciones
- Calcula métricas de error
- Crea visualizaciones:
  - Predicciones vs Valores Reales
  - Distribución de Errores
  - Errores Absolutos
  - Comparación de Distribuciones
- Guarda gráficos en `models/evaluacion_*.png`

### Paso 4: Ajuste y Reentrenamiento

Ajusta hiperparámetros y reentrena el modelo para mejorar resultados:

```bash
python scripts/4_ajustar_reentrenar.py
```

**¿Qué hace este script?**
- Compara modelo base vs modelo ajustado
- Realiza búsqueda de hiperparámetros con Grid Search
- Reentrena el modelo con los mejores hiperparámetros
- Muestra mejoras en las métricas
- Analiza importancia de características
- Guarda el modelo final ajustado

### Paso 5: Hacer Predicciones (Opcional)

Usa el modelo entrenado para hacer predicciones sobre nuevas propiedades:

```bash
python scripts/5_predecir.py
```

**¿Qué hace este script?**
- Carga el modelo ajustado entrenado
- Hace predicciones de ejemplo con diferentes tipos de propiedades
- Muestra cómo usar el modelo para predecir precios

También puedes usar la función `hacer_prediccion()` en tu propio código. 
Crea un script Python y copia la función del archivo `scripts/5_predecir.py`:

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'scripts'))

# Importar usando importlib para módulos con números
import importlib.util
spec = importlib.util.spec_from_file_location("predecir", "scripts/5_predecir.py")
predecir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predecir)

precio = predecir.hacer_prediccion(
    tamaño_m2=120,
    habitaciones=3,
    baños=2,
    antiguedad_años=10,
    ubicacion='suburbio',
    garaje='si',
    balcon='si'
)
print(f"Precio predicho: ${precio:,.2f}")
```

O simplemente ejecuta el script directamente para ver ejemplos de predicciones.

## 📊 Datos

El dataset contiene información sobre propiedades inmobiliarias:
- **tamaño_m2**: Tamaño en metros cuadrados
- **habitaciones**: Número de habitaciones
- **baños**: Número de baños
- **antiguedad_años**: Años de antigüedad
- **ubicacion**: Centro o Suburbio
- **garaje**: Si tiene garaje (sí/no)
- **balcon**: Si tiene balcón (sí/no)
- **precio**: Precio de la propiedad (variable objetivo)

## 🤖 Modelos Disponibles

El proyecto incluye **10 modelos diferentes** de Machine Learning:

1. **Regresión Lineal** - Modelo básico y interpretable
2. **Random Forest** - Ensemble de árboles, robusto
3. **XGBoost** ⭐ - Gradient Boosting optimizado (mejor rendimiento)
4. **Gradient Boosting** - Boosting secuencial
5. **AdaBoost** - Adaptive Boosting
6. **Ridge Regression** - Regularización L2
7. **Lasso Regression** - Regularización L1 con feature selection
8. **ElasticNet** - Combinación de Ridge y Lasso
9. **Support Vector Regression (SVR)** - Máquinas de soporte vectorial
10. **Neural Network (MLP)** - Red neuronal multicapa

📚 Ver `MODELOS_DISPONIBLES.md` para más detalles sobre cada modelo.

## 🎯 Objetivos de Aprendizaje

Al completar este proyecto aprenderás:

1. **Limpieza de Datos**
   - Manejo de valores faltantes
   - Detección y eliminación de outliers
   - Transformación de variables categóricas

2. **Entrenamiento de Modelos**
   - División de datos (train/test split)
   - Entrenamiento de múltiples modelos de regresión
   - Comparación de diferentes algoritmos
   - Evaluación con múltiples métricas

3. **Evaluación**
   - Interpretación de métricas (RMSE, MAE, R²)
   - Visualización de resultados
   - Análisis de errores
   - Identificación del mejor modelo

4. **Optimización**
   - Ajuste de hiperparámetros
   - Grid Search con validación cruzada
   - Reentrenamiento con mejores parámetros
   - Feature Engineering

## 📈 Métricas Utilizadas

- **RMSE (Root Mean Squared Error)**: Error cuadrático medio en la raíz
- **MAE (Mean Absolute Error)**: Error absoluto medio
- **R² (Coeficiente de Determinación)**: Qué tan bien el modelo explica la varianza

📚 **¿No entiendes estas métricas?** 
- Ver explicación detallada en `METRICAS_EXPLICACION.md`
- O expande la sección "¿Qué significan estas métricas?" en la app web

## 🔧 Personalización

Puedes modificar los scripts para:
- Cambiar el tamaño del conjunto de prueba
- Agregar más modelos
- Modificar los hiperparámetros en el Grid Search
- Agregar más visualizaciones
- Probar con tus propios datos

## 📓 Notebooks de Jupyter

También puedes usar el notebook interactivo para aprender paso a paso:

```bash
# Instalar Jupyter (si no lo tienes)
pip install jupyter

# Iniciar Jupyter Notebook
jupyter notebook
```

Luego abre `notebooks/01_curso_ml_completo.ipynb` para una experiencia interactiva con visualizaciones y explicaciones.

## 🌐 Interfaz Web Interactiva

**¡NUEVO!** Ahora puedes usar una interfaz web visual e interactiva:

```bash
# Ejecutar la aplicación web
streamlit run app.py
```

La aplicación incluye:
- 📊 **Exploración de datos** interactiva
- 🧹 **Limpieza de datos** paso a paso
- 🤖 **Entrenamiento de modelos** con controles ajustables
- 📈 **Evaluación** y comparación de modelos
- 🔮 **Predicciones interactivas** con sliders para experimentar

### Características principales:
- ✅ Interfaz visual y fácil de usar
- ✅ Controles interactivos (sliders, selectores)
- ✅ Visualizaciones en tiempo real
- ✅ Perfecto para demostraciones y presentaciones
- ✅ Muestra el flujo completo: código → producto

Ver `INSTRUCCIONES_WEB.md` para más detalles.

## 🔌 API REST

**¡NUEVO!** API REST para usar los modelos desde otras aplicaciones:

```bash
# Iniciar la API
python api.py
```

La API estará disponible en `http://localhost:8000` con documentación interactiva en `/docs`.

**Características:**
- ✅ Endpoints REST para hacer predicciones
- ✅ Documentación automática (Swagger)
- ✅ Soporte para múltiples modelos
- ✅ Fácil integración con otras apps

Ver `README_API.md` para más detalles y ejemplos de uso.

## 📝 Notas

- Los archivos en `models/` y `data/datos_limpios.csv` se generan automáticamente al ejecutar los scripts
- Asegúrate de ejecutar los scripts en orden (1 → 2 → 3 → 4)
- El script de ajuste puede tardar varios minutos debido a la búsqueda de hiperparámetros
- Los notebooks son complementarios a los scripts y perfectos para experimentar

## 🤝 Contribuciones

Este es un proyecto educativo. Siéntete libre de:
- Agregar más modelos
- Mejorar las visualizaciones
- Agregar más funcionalidades
- Compartir tus mejoras

## 📄 Licencia

Este proyecto es de uso educativo y está disponible para cualquier propósito.

---

¡Feliz aprendizaje! 🎓

