# 📊 Explicación de Métricas de Evaluación

Este documento explica las métricas utilizadas para evaluar los modelos de Machine Learning en este proyecto.

---

## 1️⃣ RMSE (Root Mean Squared Error)

### ¿Qué es?
El **Error Cuadrático Medio en la Raíz** mide el error promedio que comete el modelo al hacer predicciones.

### Características
- **Unidades:** Se expresa en las mismas unidades que la variable objetivo (en este caso, dólares)
- **Rango:** De 0 a infinito (0 sería perfecto, pero imposible en la realidad)
- **Mejor es:** **Menor** ✅

### ¿Cómo se calcula?
```
RMSE = √(Σ(predicción - valor_real)² / n)
```

### Interpretación
- Si **RMSE = $5,000**, significa que en promedio el modelo se equivoca por $5,000
- **Penaliza más los errores grandes** porque eleva al cuadrado antes de promediar
- Útil cuando los errores grandes son más problemáticos que los pequeños

### Ejemplo
```
Precio Real:    $200,000
Precio Predicho: $195,000
Error:          $5,000

Si tenemos 10 predicciones con errores similares:
RMSE ≈ $5,000
```

### Ventajas
- ✅ Penaliza más los errores grandes
- ✅ Misma unidad que la variable objetivo (fácil de interpretar)
- ✅ Ampliamente usado en regresión

### Desventajas
- ❌ Puede ser sensible a outliers
- ❌ No es tan intuitivo como MAE

### 🔗 Recursos
- [Wikipedia - Root Mean Square Deviation](https://en.wikipedia.org/wiki/Root_mean_square_deviation)
- [Scikit-learn - Mean Squared Error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-error)
- [Towards Data Science - Understanding RMSE](https://towardsdatascience.com/understanding-regression-error-metrics-9af4346fd4ce)
- [Machine Learning Mastery - RMSE](https://machinelearningmastery.com/regression-metrics-for-machine-learning/#rmse)

---

## 2️⃣ R² (R-squared / Coeficiente de Determinación)

### ¿Qué es?
El **Coeficiente de Determinación** mide qué porcentaje de la variabilidad en los datos puede explicar el modelo.

### Características
- **Unidades:** Adimensional (porcentaje de 0% a 100%)
- **Rango:** De -∞ a 1.0
  - **1.0** = Perfecto (imposible en la realidad)
  - **0.0** = El modelo es tan bueno como predecir el promedio
  - **< 0** = El modelo es peor que predecir el promedio
- **Mejor es:** **Mayor** ✅

### ¿Cómo se calcula?
```
R² = 1 - (SS_residual / SS_total)

Donde:
- SS_residual = Suma de cuadrados de los errores
- SS_total = Suma de cuadrados de la variabilidad total
```

### Interpretación
- **R² = 0.95** → El modelo explica el **95%** de la variabilidad en los precios
- **R² = 0.75** → El modelo explica el **75%** de la variabilidad
- **R² = 0.50** → El modelo explica solo el **50%** (no muy bueno)
- **R² = 0.20** → El modelo explica solo el **20%** (malo)

### Ejemplo
```
Si los precios varían entre $100,000 y $300,000:
- R² = 0.90 → El modelo explica el 90% de por qué varían los precios
- El 10% restante se debe a factores que el modelo no captura
```

### Ventajas
- ✅ Fácil de interpretar (porcentaje)
- ✅ No depende de las unidades
- ✅ Permite comparar modelos en diferentes escalas
- ✅ Ampliamente usado y reconocido

### Desventajas
- ❌ Puede aumentar artificialmente al agregar más variables
- ❌ No indica si el modelo está bien calibrado

### 🔗 Recursos
- [Wikipedia - Coefficient of Determination](https://en.wikipedia.org/wiki/Coefficient_of_determination)
- [Scikit-learn - R² Score](https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score)
- [Statistics How To - R Squared](https://www.statisticshowto.com/probability-and-statistics/coefficient-of-determination-r-squared/)
- [Khan Academy - R-squared](https://www.khanacademy.org/math/ap-statistics/bivariate-data-ap/assessing-fit-least-squares-regression/a/r-squared-intuition)

---

## 3️⃣ MAE (Mean Absolute Error)

### ¿Qué es?
El **Error Absoluto Medio** mide el error promedio en valor absoluto (sin importar si es positivo o negativo).

### Características
- **Unidades:** Se expresa en las mismas unidades que la variable objetivo (dólares)
- **Rango:** De 0 a infinito (0 sería perfecto)
- **Mejor es:** **Menor** ✅

### ¿Cómo se calcula?
```
MAE = Σ|predicción - valor_real| / n
```

### Interpretación
- Si **MAE = $4,000**, significa que en promedio el modelo se equivoca por $4,000
- **No penaliza más los errores grandes** (todos los errores cuentan igual)
- Más robusto a outliers que RMSE

### Ejemplo
```
Precio Real:    $200,000
Precio Predicho: $195,000
Error Absoluto: |$5,000| = $5,000

Si tenemos 10 predicciones:
MAE = Promedio de todos los errores absolutos
```

### Ventajas
- ✅ Más fácil de interpretar que RMSE
- ✅ Más robusto a outliers
- ✅ Todos los errores tienen el mismo peso
- ✅ Misma unidad que la variable objetivo

### Desventajas
- ❌ No penaliza errores grandes (puede ser bueno o malo según el caso)
- ❌ Menos usado que RMSE en algunos contextos

### 🔗 Recursos
- [Wikipedia - Mean Absolute Error](https://en.wikipedia.org/wiki/Mean_absolute_error)
- [Scikit-learn - Mean Absolute Error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error)
- [Machine Learning Mastery - MAE](https://machinelearningmastery.com/regression-metrics-for-machine-learning/)
- [Towards Data Science - MAE vs RMSE](https://towardsdatascience.com/understanding-regression-error-metrics-9af4346fd4ce)

---

## 📊 Comparación de Métricas

| Métrica | Mejor es... | Unidades | Penaliza errores grandes | Robusto a outliers |
|---------|-------------|----------|---------------------------|-------------------|
| **RMSE** | Menor | Dólares | ✅ Sí (más) | ❌ No |
| **R²** | Mayor | 0-1 (%) | ❌ No | ❌ No |
| **MAE** | Menor | Dólares | ❌ No | ✅ Sí |

---

## 💡 ¿Cuándo usar cada una?

### Usa RMSE cuando:
- Los errores grandes son más problemáticos que los pequeños
- Quieres penalizar más las predicciones muy alejadas
- Es el estándar en tu campo/industria

### Usa R² cuando:
- Quieres saber qué porcentaje de variabilidad explica el modelo
- Necesitas comparar modelos en diferentes escalas
- Quieres una métrica fácil de comunicar (porcentaje)

### Usa MAE cuando:
- Todos los errores son igual de importantes
- Hay outliers en los datos
- Quieres una interpretación más directa del error promedio

---

## 🎯 En este Proyecto

Usamos las **tres métricas** porque:
1. **RMSE** nos dice el error promedio (penalizando errores grandes)
2. **R²** nos dice qué tan bien explica el modelo los datos (%)
3. **MAE** nos da una interpretación más directa del error

**El mejor modelo** es el que tiene:
- ✅ **Menor RMSE** (menos error)
- ✅ **Mayor R²** (explica más variabilidad)
- ✅ **Menor MAE** (menos error absoluto)

---

## 📚 Recursos Generales

- [Scikit-learn - Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Towards Data Science - Regression Metrics](https://towardsdatascience.com/understanding-regression-error-metrics-9af4346fd4ce)
- [Machine Learning Mastery - Metrics](https://machinelearningmastery.com/regression-metrics-for-machine-learning/)
- [Analytics Vidhya - Evaluation Metrics](https://www.analyticsvidhya.com/blog/2019/08/11-important-model-evaluation-error-metrics/)

---

## ❓ Preguntas Frecuentes

### ¿Por qué RMSE suele ser mayor que MAE?
Porque RMSE eleva al cuadrado los errores antes de promediar, lo que da más peso a los errores grandes.

### ¿Un R² de 0.80 es bueno?
Depende del contexto. En algunos campos es excelente, en otros puede ser insuficiente. Generalmente:
- **R² > 0.90**: Muy bueno
- **R² 0.70-0.90**: Bueno
- **R² 0.50-0.70**: Aceptable
- **R² < 0.50**: Necesita mejora

### ¿Puedo tener R² negativo?
Sí, significa que el modelo es peor que simplemente predecir el promedio de los datos. Esto indica un modelo muy malo.

### ¿Cuál es la diferencia entre RMSE y MAE?
- **RMSE**: Penaliza más los errores grandes (eleva al cuadrado)
- **MAE**: Todos los errores tienen el mismo peso (valor absoluto)

---

*Última actualización: 2024*

