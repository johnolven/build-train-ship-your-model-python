"""
Script 2: Entrenamiento de Modelo
Este script entrena múltiples modelos de regresión para predecir precios de casas.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from pathlib import Path
import json

# Importar XGBoost si está disponible
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️ XGBoost no está instalado. Instálalo con: pip install xgboost")

def entrenar_modelo(modelo_tipo='linear'):
    """
    Entrena un modelo de machine learning.
    
    Args:
        modelo_tipo: 'linear', 'random_forest', 'xgboost', 'svr', 'neural_network', 
                     'gradient_boosting', 'adaboost', 'ridge', 'lasso', 'elasticnet'
    """
    # Definir rutas
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    
    clean_file = data_dir / "datos_limpios.csv"
    
    print("=" * 50)
    print("PASO 1: CARGANDO DATOS LIMPIOS")
    print("=" * 50)
    
    # Cargar datos limpios
    df = pd.read_csv(clean_file)
    print(f"\nDatos cargados: {len(df)} filas, {len(df.columns)} columnas")
    
    print("\n" + "=" * 50)
    print("PASO 2: PREPARACIÓN DE DATOS")
    print("=" * 50)
    
    # Separar características (X) y variable objetivo (y)
    X = df.drop(columns=['precio'])
    y = df['precio']
    
    print(f"\nCaracterísticas (X): {X.columns.tolist()}")
    print(f"Variable objetivo (y): precio")
    print(f"\nForma de X: {X.shape}")
    print(f"Forma de y: {y.shape}")
    
    # Dividir en conjunto de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n✓ Datos divididos:")
    print(f"   Entrenamiento: {len(X_train)} muestras ({len(X_train)/len(X)*100:.1f}%)")
    print(f"   Prueba: {len(X_test)} muestras ({len(X_test)/len(X)*100:.1f}%)")
    
    print("\n" + "=" * 50)
    print(f"PASO 3: ENTRENANDO MODELO ({modelo_tipo.upper()})")
    print("=" * 50)
    
    # Seleccionar modelo
    if modelo_tipo == 'linear':
        modelo = LinearRegression()
        print("\nModelo: Regresión Lineal")
    elif modelo_tipo == 'random_forest':
        modelo = RandomForestRegressor(n_estimators=100, random_state=42)
        print("\nModelo: Random Forest Regressor")
    elif modelo_tipo == 'xgboost':
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost no está instalado. Instálalo con: pip install xgboost")
        modelo = xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
        print("\nModelo: XGBoost Regressor")
    elif modelo_tipo == 'svr':
        modelo = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
        print("\nModelo: Support Vector Regression (SVR)")
    elif modelo_tipo == 'neural_network':
        modelo = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        print("\nModelo: Neural Network (MLP)")
    elif modelo_tipo == 'gradient_boosting':
        modelo = GradientBoostingRegressor(n_estimators=100, random_state=42)
        print("\nModelo: Gradient Boosting Regressor")
    elif modelo_tipo == 'adaboost':
        modelo = AdaBoostRegressor(n_estimators=50, random_state=42)
        print("\nModelo: AdaBoost Regressor")
    elif modelo_tipo == 'ridge':
        modelo = Ridge(alpha=1.0)
        print("\nModelo: Ridge Regression")
    elif modelo_tipo == 'lasso':
        modelo = Lasso(alpha=1.0)
        print("\nModelo: Lasso Regression")
    elif modelo_tipo == 'elasticnet':
        modelo = ElasticNet(alpha=1.0, l1_ratio=0.5)
        print("\nModelo: ElasticNet Regression")
    else:
        modelos_disponibles = ['linear', 'random_forest', 'xgboost', 'svr', 'neural_network', 
                              'gradient_boosting', 'adaboost', 'ridge', 'lasso', 'elasticnet']
        raise ValueError(f"modelo_tipo debe ser uno de: {modelos_disponibles}")
    
    # Entrenar modelo
    print("\nEntrenando modelo...")
    modelo.fit(X_train, y_train)
    print("✓ Modelo entrenado")
    
    print("\n" + "=" * 50)
    print("PASO 4: EVALUACIÓN DEL MODELO")
    print("=" * 50)
    
    # Predicciones
    y_train_pred = modelo.predict(X_train)
    y_test_pred = modelo.predict(X_test)
    
    # Métricas de entrenamiento
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Métricas de prueba
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n--- MÉTRICAS DE ENTRENAMIENTO ---")
    print(f"RMSE: ${train_rmse:,.2f}")
    print(f"MAE:  ${train_mae:,.2f}")
    print(f"R²:   {train_r2:.4f}")
    
    print("\n--- MÉTRICAS DE PRUEBA ---")
    print(f"RMSE: ${test_rmse:,.2f}")
    print(f"MAE:  ${test_mae:,.2f}")
    print(f"R²:   {test_r2:.4f}")
    
    # Importancia de características (solo para Random Forest)
    if modelo_tipo == 'random_forest':
        print("\n--- IMPORTANCIA DE CARACTERÍSTICAS ---")
        importancias = pd.DataFrame({
            'caracteristica': X.columns,
            'importancia': modelo.feature_importances_
        }).sort_values('importancia', ascending=False)
        print(importancias.to_string(index=False))
    
    print("\n" + "=" * 50)
    print("PASO 5: GUARDANDO MODELO Y MÉTRICAS")
    print("=" * 50)
    
    # Guardar modelo (mapear nombres para archivos)
    nombre_archivo = {
        'linear': 'linear',
        'random_forest': 'random_forest',
        'xgboost': 'xgboost',
        'svr': 'svr',
        'neural_network': 'neural_network',
        'gradient_boosting': 'gradient_boosting',
        'adaboost': 'adaboost',
        'ridge': 'ridge',
        'lasso': 'lasso',
        'elasticnet': 'elasticnet'
    }
    
    modelo_file = models_dir / f"modelo_{nombre_archivo.get(modelo_tipo, modelo_tipo)}.pkl"
    joblib.dump(modelo, modelo_file)
    print(f"\n✓ Modelo guardado en: {modelo_file}")
    
    # Guardar métricas
    metricas = {
        'modelo_tipo': modelo_tipo,
        'entrenamiento': {
            'rmse': float(train_rmse),
            'mae': float(train_mae),
            'r2': float(train_r2)
        },
        'prueba': {
            'rmse': float(test_rmse),
            'mae': float(test_mae),
            'r2': float(test_r2)
        },
        'n_muestras_entrenamiento': int(len(X_train)),
        'n_muestras_prueba': int(len(X_test))
    }
    
    metricas_file = models_dir / f"metricas_{modelo_tipo}.json"
    with open(metricas_file, 'w') as f:
        json.dump(metricas, f, indent=2)
    print(f"✓ Métricas guardadas en: {metricas_file}")
    
    return modelo, metricas

def entrenar_todos_los_modelos():
    """Entrena todos los modelos disponibles"""
    modelos_a_entrenar = [
        ('linear', 'Regresión Lineal'),
        ('random_forest', 'Random Forest'),
        ('gradient_boosting', 'Gradient Boosting'),
        ('adaboost', 'AdaBoost'),
        ('ridge', 'Ridge Regression'),
        ('lasso', 'Lasso Regression'),
        ('elasticnet', 'ElasticNet'),
    ]
    
    # Agregar modelos opcionales si están disponibles
    if XGBOOST_AVAILABLE:
        modelos_a_entrenar.append(('xgboost', 'XGBoost'))
    
    modelos_a_entrenar.extend([
        ('svr', 'Support Vector Regression'),
        ('neural_network', 'Neural Network'),
    ])
    
    resultados = []
    
    for modelo_tipo, nombre in modelos_a_entrenar:
        try:
            print("\n" + "=" * 60)
            print(f"ENTRENAMIENTO DE {nombre.upper()}")
            print("=" * 60)
            modelo, metricas = entrenar_modelo(modelo_tipo)
            resultados.append((nombre, metricas))
        except Exception as e:
            print(f"❌ Error entrenando {nombre}: {e}")
            continue
    
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    
    # Mostrar resumen
    if resultados:
        print("\n" + "=" * 60)
        print("RESUMEN DE RESULTADOS")
        print("=" * 60)
        print(f"\n{'Modelo':<25} {'RMSE Prueba':<20} {'R² Prueba':<15}")
        print("-" * 60)
        for nombre, metricas in resultados:
            print(f"{nombre:<25} ${metricas['prueba']['rmse']:,.2f}{'':<10} {metricas['prueba']['r2']:.4f}")
        
        # Identificar mejor modelo
        mejor = min(resultados, key=lambda x: x[1]['prueba']['rmse'])
        print(f"\n🏆 Mejor modelo: {mejor[0]} (RMSE: ${mejor[1]['prueba']['rmse']:,.2f})")
    
    return resultados

if __name__ == "__main__":
    # Entrenar todos los modelos
    resultados = entrenar_todos_los_modelos()
    
    # O entrenar modelos específicos:
    # modelo_linear, metricas_linear = entrenar_modelo('linear')
    # modelo_rf, metricas_rf = entrenar_modelo('random_forest')
    # modelo_xgb, metricas_xgb = entrenar_modelo('xgboost')

