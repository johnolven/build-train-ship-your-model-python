"""
Script 6: Feature Engineering
Crea nuevas características a partir de las existentes para mejorar el modelo.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def crear_features_derivadas(df):
    """
    Crea nuevas características derivadas de las existentes.
    
    Args:
        df: DataFrame con datos limpios
    
    Returns:
        DataFrame con características adicionales
    """
    df_fe = df.copy()
    
    print("=" * 50)
    print("CREANDO NUEVAS CARACTERÍSTICAS")
    print("=" * 50)
    
    # 1. Precio por metro cuadrado
    df_fe['precio_por_m2'] = df_fe['precio'] / df_fe['tamaño_m2']
    print("✓ precio_por_m2 = precio / tamaño_m2")
    
    # 2. Metros cuadrados por habitación
    df_fe['m2_por_habitacion'] = df_fe['tamaño_m2'] / df_fe['habitaciones']
    print("✓ m2_por_habitacion = tamaño_m2 / habitaciones")
    
    # 3. Relación baños/habitaciones
    df_fe['ratio_baños_habitaciones'] = df_fe['baños'] / df_fe['habitaciones']
    print("✓ ratio_baños_habitaciones = baños / habitaciones")
    
    # 4. Categorizar antigüedad
    def categorizar_antiguedad(antiguedad):
        if antiguedad <= 5:
            return 0  # Nueva
        elif antiguedad <= 15:
            return 1  # Media
        else:
            return 2  # Antigua
    
    df_fe['antiguedad_categoria'] = df_fe['antiguedad_años'].apply(categorizar_antiguedad)
    print("✓ antiguedad_categoria (0=Nueva, 1=Media, 2=Antigua)")
    
    # 5. Tamaño total (considerando todas las características)
    df_fe['tamaño_total'] = (
        df_fe['tamaño_m2'] + 
        df_fe['habitaciones'] * 10 +  # Estimación por habitación
        df_fe['baños'] * 5  # Estimación por baño
    )
    print("✓ tamaño_total = tamaño_m2 + habitaciones*10 + baños*5")
    
    # 6. Interacción: Ubicación x Garaje
    df_fe['ubicacion_x_garaje'] = df_fe['ubicacion'] * df_fe['garaje']
    print("✓ ubicacion_x_garaje = ubicacion * garaje")
    
    # 7. Interacción: Tamaño x Ubicación
    df_fe['tamaño_x_ubicacion'] = df_fe['tamaño_m2'] * df_fe['ubicacion']
    print("✓ tamaño_x_ubicacion = tamaño_m2 * ubicacion")
    
    # 8. Comodidades totales
    df_fe['comodidades'] = df_fe['garaje'] + df_fe['balcon']
    print("✓ comodidades = garaje + balcon")
    
    # 9. Densidad de habitaciones
    df_fe['densidad_habitaciones'] = df_fe['habitaciones'] / df_fe['tamaño_m2'] * 100
    print("✓ densidad_habitaciones = (habitaciones / tamaño_m2) * 100")
    
    # 10. Score de calidad (combinación de características)
    df_fe['score_calidad'] = (
        df_fe['habitaciones'] * 0.3 +
        df_fe['baños'] * 0.2 +
        df_fe['garaje'] * 0.2 +
        df_fe['balcon'] * 0.1 +
        (1 - df_fe['antiguedad_años'] / 30) * 0.2  # Menos antigüedad = mejor
    )
    print("✓ score_calidad (combinación ponderada)")
    
    print(f"\nCaracterísticas originales: {len(df.columns)}")
    print(f"Características nuevas: {len(df_fe.columns) - len(df.columns)}")
    print(f"Total características: {len(df_fe.columns)}")
    
    return df_fe

def comparar_modelos():
    """Compara modelo con y sin feature engineering"""
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    
    clean_file = data_dir / "datos_limpios.csv"
    
    print("\n" + "=" * 60)
    print("COMPARACIÓN: MODELO CON Y SIN FEATURE ENGINEERING")
    print("=" * 60)
    
    # Cargar datos
    df = pd.read_csv(clean_file)
    
    # Modelo SIN feature engineering
    print("\n" + "=" * 50)
    print("MODELO SIN FEATURE ENGINEERING")
    print("=" * 50)
    
    X_original = df.drop(columns=['precio'])
    y = df['precio']
    
    X_train_orig, X_test_orig, y_train, y_test = train_test_split(
        X_original, y, test_size=0.2, random_state=42
    )
    
    modelo_orig = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_orig.fit(X_train_orig, y_train)
    
    y_pred_orig = modelo_orig.predict(X_test_orig)
    rmse_orig = np.sqrt(mean_squared_error(y_test, y_pred_orig))
    r2_orig = r2_score(y_test, y_pred_orig)
    
    print(f"RMSE: ${rmse_orig:,.2f}")
    print(f"R²: {r2_orig:.4f}")
    
    # Modelo CON feature engineering
    print("\n" + "=" * 50)
    print("MODELO CON FEATURE ENGINEERING")
    print("=" * 50)
    
    df_fe = crear_features_derivadas(df)
    X_fe = df_fe.drop(columns=['precio'])
    y_fe = df_fe['precio']
    
    X_train_fe, X_test_fe, y_train_fe, y_test_fe = train_test_split(
        X_fe, y_fe, test_size=0.2, random_state=42
    )
    
    modelo_fe = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_fe.fit(X_train_fe, y_train_fe)
    
    y_pred_fe = modelo_fe.predict(X_test_fe)
    rmse_fe = np.sqrt(mean_squared_error(y_test_fe, y_pred_fe))
    r2_fe = r2_score(y_test_fe, y_pred_fe)
    
    print(f"RMSE: ${rmse_fe:,.2f}")
    print(f"R²: {r2_fe:.4f}")
    
    # Comparación
    print("\n" + "=" * 60)
    print("COMPARACIÓN DE RESULTADOS")
    print("=" * 60)
    
    mejora_rmse = ((rmse_orig - rmse_fe) / rmse_orig) * 100
    mejora_r2 = ((r2_fe - r2_orig) / abs(r2_orig)) * 100
    
    print(f"\n{'Métrica':<20} {'Sin FE':<20} {'Con FE':<20} {'Mejora':<15}")
    print("-" * 75)
    print(f"{'RMSE':<20} ${rmse_orig:,.2f}{'':<10} ${rmse_fe:,.2f}{'':<10} {mejora_rmse:+.2f}%")
    print(f"{'R²':<20} {r2_orig:.4f}{'':<15} {r2_fe:.4f}{'':<15} {mejora_r2:+.2f}%")
    
    # Importancia de características
    print("\n" + "=" * 60)
    print("IMPORTANCIA DE CARACTERÍSTICAS (Top 10)")
    print("=" * 60)
    
    importancias = pd.DataFrame({
        'caracteristica': X_fe.columns,
        'importancia': modelo_fe.feature_importances_
    }).sort_values('importancia', ascending=False)
    
    print(importancias.head(10).to_string(index=False))
    
    # Guardar modelo con FE
    if mejora_rmse > 0:  # Solo si mejoró
        modelo_file = models_dir / "modelo_fe_engineering.pkl"
        joblib.dump(modelo_fe, modelo_file)
        print(f"\n✓ Modelo con Feature Engineering guardado en: {modelo_file}")
        
        # Guardar lista de características
        features_file = models_dir / "features_engineering.txt"
        with open(features_file, 'w') as f:
            f.write("Características usadas en el modelo con Feature Engineering:\n")
            f.write("=" * 60 + "\n")
            for feat in X_fe.columns:
                f.write(f"- {feat}\n")
        print(f"✓ Lista de características guardada en: {features_file}")
    
    return modelo_fe, importancias

if __name__ == "__main__":
    modelo_fe, importancias = comparar_modelos()
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETADO")
    print("=" * 60)

