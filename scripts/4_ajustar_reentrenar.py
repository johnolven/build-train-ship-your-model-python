"""
Script 4: Ajuste y Reentrenamiento del Modelo
Este script ajusta hiperparámetros y reentrena el modelo para mejorar resultados.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import json
from pathlib import Path

def ajustar_y_reentrenar():
    """
    Ajusta hiperparámetros y reentrena el modelo para mejorar resultados.
    """
    # Definir rutas
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    
    clean_file = data_dir / "datos_limpios.csv"
    
    print("=" * 50)
    print("AJUSTE Y REENTRENAMIENTO DE MODELO")
    print("=" * 50)
    
    # Cargar datos
    print("\n1. Cargando datos...")
    df = pd.read_csv(clean_file)
    X = df.drop(columns=['precio'])
    y = df['precio']
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nDatos de entrenamiento: {len(X_train)} muestras")
    print(f"Datos de prueba: {len(X_test)} muestras")
    
    print("\n" + "=" * 50)
    print("PASO 1: MODELO BASE (SIN AJUSTE)")
    print("=" * 50)
    
    # Modelo base
    modelo_base = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_base.fit(X_train, y_train)
    y_pred_base = modelo_base.predict(X_test)
    
    rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_base))
    r2_base = r2_score(y_test, y_pred_base)
    mae_base = mean_absolute_error(y_test, y_pred_base)
    
    print(f"\nMétricas del modelo base:")
    print(f"RMSE: ${rmse_base:,.2f}")
    print(f"MAE:  ${mae_base:,.2f}")
    print(f"R²:   {r2_base:.4f}")
    
    print("\n" + "=" * 50)
    print("PASO 2: BÚSQUEDA DE HIPERPARÁMETROS")
    print("=" * 50)
    
    # Definir grid de hiperparámetros
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    print("\nGrid de hiperparámetros:")
    for param, values in param_grid.items():
        print(f"  {param}: {values}")
    
    print("\nBuscando mejores hiperparámetros (esto puede tardar unos minutos)...")
    
    # Grid Search con validación cruzada
    modelo_grid = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(
        modelo_grid,
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print("\n✓ Búsqueda completada")
    print(f"\nMejores hiperparámetros encontrados:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    
    print("\n" + "=" * 50)
    print("PASO 3: MODELO AJUSTADO")
    print("=" * 50)
    
    # Modelo con mejores hiperparámetros
    modelo_ajustado = grid_search.best_estimator_
    y_pred_ajustado = modelo_ajustado.predict(X_test)
    
    rmse_ajustado = np.sqrt(mean_squared_error(y_test, y_pred_ajustado))
    r2_ajustado = r2_score(y_test, y_pred_ajustado)
    mae_ajustado = mean_absolute_error(y_test, y_pred_ajustado)
    
    print(f"\nMétricas del modelo ajustado:")
    print(f"RMSE: ${rmse_ajustado:,.2f}")
    print(f"MAE:  ${mae_ajustado:,.2f}")
    print(f"R²:   {r2_ajustado:.4f}")
    
    print("\n" + "=" * 50)
    print("COMPARACIÓN DE RESULTADOS")
    print("=" * 50)
    
    print(f"\n{'Métrica':<15} {'Modelo Base':<20} {'Modelo Ajustado':<20} {'Mejora':<15}")
    print("-" * 70)
    
    mejora_rmse = ((rmse_base - rmse_ajustado) / rmse_base) * 100
    mejora_mae = ((mae_base - mae_ajustado) / mae_base) * 100
    mejora_r2 = ((r2_ajustado - r2_base) / abs(r2_base)) * 100
    
    print(f"{'RMSE':<15} ${rmse_base:,.2f}{'':<10} ${rmse_ajustado:,.2f}{'':<10} {mejora_rmse:+.2f}%")
    print(f"{'MAE':<15} ${mae_base:,.2f}{'':<10} ${mae_ajustado:,.2f}{'':<10} {mejora_mae:+.2f}%")
    print(f"{'R²':<15} {r2_base:.4f}{'':<15} {r2_ajustado:.4f}{'':<15} {mejora_r2:+.2f}%")
    
    print("\n" + "=" * 50)
    print("PASO 4: REENTRENAMIENTO CON TODOS LOS DATOS")
    print("=" * 50)
    
    # Reentrenar con todos los datos usando los mejores hiperparámetros
    print("\nReentrenando modelo con todos los datos disponibles...")
    modelo_final = RandomForestRegressor(**grid_search.best_params_, random_state=42)
    modelo_final.fit(X, y)
    print("✓ Modelo reentrenado")
    
    print("\n" + "=" * 50)
    print("PASO 5: IMPORTANCIA DE CARACTERÍSTICAS")
    print("=" * 50)
    
    importancias = pd.DataFrame({
        'caracteristica': X.columns,
        'importancia': modelo_final.feature_importances_
    }).sort_values('importancia', ascending=False)
    
    print("\nImportancia de características:")
    print(importancias.to_string(index=False))
    
    print("\n" + "=" * 50)
    print("PASO 6: GUARDANDO MODELO AJUSTADO")
    print("=" * 50)
    
    # Guardar modelo ajustado
    modelo_file = models_dir / "modelo_ajustado.pkl"
    joblib.dump(modelo_final, modelo_file)
    print(f"\n✓ Modelo ajustado guardado en: {modelo_file}")
    
    # Guardar métricas
    metricas = {
        'modelo_tipo': 'random_forest_ajustado',
        'hiperparametros': grid_search.best_params_,
        'modelo_base': {
            'rmse': float(rmse_base),
            'mae': float(mae_base),
            'r2': float(r2_base)
        },
        'modelo_ajustado': {
            'rmse': float(rmse_ajustado),
            'mae': float(mae_ajustado),
            'r2': float(r2_ajustado)
        },
        'mejora': {
            'rmse_%': float(mejora_rmse),
            'mae_%': float(mejora_mae),
            'r2_%': float(mejora_r2)
        },
        'importancia_caracteristicas': importancias.to_dict('records')
    }
    
    metricas_file = models_dir / "metricas_ajustado.json"
    with open(metricas_file, 'w') as f:
        json.dump(metricas, f, indent=2)
    print(f"✓ Métricas guardadas en: {metricas_file}")
    
    return modelo_final, metricas

if __name__ == "__main__":
    modelo_final, metricas = ajustar_y_reentrenar()
    
    print("\n" + "=" * 60)
    print("AJUSTE Y REENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print("\nEl modelo ajustado está listo para usar en producción.")

