# 🤖 Modelos de Machine Learning Disponibles

Este documento describe todos los modelos de Machine Learning disponibles en el proyecto.

## 📋 Lista de Modelos

### 1. **Regresión Lineal (Linear Regression)**
- **Tipo:** Modelo lineal básico
- **Ventajas:** Simple, rápido, interpretable
- **Desventajas:** Asume relación lineal
- **Uso:** Baseline, datos con relaciones lineales simples

### 2. **Random Forest**
- **Tipo:** Ensemble de árboles de decisión
- **Ventajas:** Maneja relaciones no lineales, robusto a outliers
- **Desventajas:** Menos interpretable, puede ser lento con muchos árboles
- **Uso:** Problemas generales, buen rendimiento

### 3. **XGBoost** ⭐
- **Tipo:** Gradient Boosting optimizado
- **Ventajas:** Muy potente, excelente rendimiento
- **Desventajas:** Requiere instalación adicional, más complejo
- **Uso:** Competencias, máximo rendimiento
- **Instalación:** `pip install xgboost`

### 4. **Gradient Boosting**
- **Tipo:** Ensemble secuencial de árboles
- **Ventajas:** Buen rendimiento, maneja relaciones complejas
- **Desventajas:** Puede sobreajustar, más lento que Random Forest
- **Uso:** Cuando Random Forest no es suficiente

### 5. **AdaBoost**
- **Tipo:** Adaptive Boosting
- **Ventajas:** Simple, efectivo en algunos casos
- **Desventajas:** Sensible a outliers
- **Uso:** Problemas específicos donde funciona bien

### 6. **Ridge Regression**
- **Tipo:** Regresión lineal con regularización L2
- **Ventajas:** Reduce sobreajuste, maneja multicolinealidad
- **Desventajas:** No elimina características irrelevantes
- **Uso:** Cuando hay muchas características correlacionadas

### 7. **Lasso Regression**
- **Tipo:** Regresión lineal con regularización L1
- **Ventajas:** Selecciona características automáticamente
- **Desventajas:** Puede eliminar características importantes
- **Uso:** Feature selection automático

### 8. **ElasticNet**
- **Tipo:** Combinación de Ridge y Lasso
- **Ventajas:** Combina ventajas de ambos
- **Desventajas:** Más parámetros que ajustar
- **Uso:** Cuando necesitas regularización flexible

### 9. **Support Vector Regression (SVR)**
- **Tipo:** Máquinas de vectores de soporte
- **Ventajas:** Efectivo con relaciones no lineales
- **Desventajas:** Lento con muchos datos, sensible a parámetros
- **Uso:** Datasets pequeños-medianos con relaciones complejas

### 10. **Neural Network (MLP)**
- **Tipo:** Red neuronal multicapa
- **Ventajas:** Muy flexible, puede aprender patrones complejos
- **Desventajas:** Requiere más datos, puede sobreajustar
- **Uso:** Problemas complejos con suficientes datos

---

## 🎯 ¿Cuál Modelo Usar?

### Para Principiantes
1. **Regresión Lineal** - Para entender los conceptos básicos
2. **Random Forest** - Buen rendimiento sin mucha configuración

### Para Rendimiento
1. **XGBoost** - Generalmente el mejor rendimiento
2. **Gradient Boosting** - Muy bueno, más fácil que XGBoost
3. **Random Forest** - Consistente y confiable

### Para Interpretabilidad
1. **Regresión Lineal** - Más fácil de interpretar
2. **Ridge/Lasso** - Regularización interpretable
3. **Random Forest** - Importancia de características

### Para Datasets Pequeños
1. **SVR** - Funciona bien con pocos datos
2. **Ridge/Lasso** - Regularización ayuda
3. **Regresión Lineal** - Simple y efectivo

### Para Datasets Grandes
1. **XGBoost** - Optimizado para velocidad
2. **Random Forest** - Paralelizable
3. **Gradient Boosting** - Buen balance

---

## 📊 Comparación Rápida

| Modelo | Velocidad | Rendimiento | Interpretabilidad | Configuración |
|--------|---------|-------------|----------------|---------------|
| Linear | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Random Forest | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| XGBoost | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| Gradient Boosting | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| SVR | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| Neural Network | ⭐⭐ | ⭐⭐⭐⭐ | ⭐ | ⭐⭐ |

---

## 🔧 Parámetros Principales

### Random Forest
- `n_estimators`: Número de árboles (más = mejor, pero más lento)
- `max_depth`: Profundidad máxima de árboles
- `min_samples_split`: Mínimo de muestras para dividir

### XGBoost
- `n_estimators`: Número de árboles
- `learning_rate`: Tasa de aprendizaje
- `max_depth`: Profundidad máxima

### SVR
- `C`: Regularización (mayor = menos regularización)
- `epsilon`: Margen de error permitido
- `kernel`: Tipo de kernel ('rbf', 'linear', 'poly')

### Neural Network
- `hidden_layer_sizes`: Tamaño de capas ocultas
- `max_iter`: Máximo de iteraciones
- `learning_rate`: Tasa de aprendizaje

---

## 💡 Recomendaciones

1. **Empieza con Random Forest** - Buen balance entre rendimiento y simplicidad
2. **Prueba XGBoost** - Si necesitas el mejor rendimiento
3. **Usa Linear/Ridge** - Si necesitas interpretabilidad
4. **Experimenta** - Cada problema es diferente

---

## 📚 Recursos

- [Scikit-learn - Modelos](https://scikit-learn.org/stable/supervised_learning.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Towards Data Science - Modelos](https://towardsdatascience.com/)

