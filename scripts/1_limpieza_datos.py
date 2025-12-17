"""
Script 1: Limpieza de Datos
Este script carga el CSV raw, limpia los datos y guarda un CSV limpio.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def limpiar_datos():
    """
    Función principal para limpiar los datos del CSV raw.
    """
    # Definir rutas
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    raw_file = data_dir / "datos_raw.csv"
    clean_file = data_dir / "datos_limpios.csv"
    
    print("=" * 50)
    print("PASO 1: CARGANDO DATOS RAW")
    print("=" * 50)
    
    # Cargar datos
    df = pd.read_csv(raw_file)
    print(f"\nDatos cargados: {len(df)} filas, {len(df.columns)} columnas")
    print(f"\nPrimeras filas:")
    print(df.head())
    
    print("\n" + "=" * 50)
    print("PASO 2: EXPLORACIÓN INICIAL")
    print("=" * 50)
    
    # Información general
    print(f"\nInformación del DataFrame:")
    print(df.info())
    
    print(f"\nValores faltantes por columna:")
    print(df.isnull().sum())
    
    print(f"\nEstadísticas descriptivas:")
    print(df.describe())
    
    print("\n" + "=" * 50)
    print("PASO 3: LIMPIEZA DE DATOS")
    print("=" * 50)
    
    # 1. Eliminar filas con valores faltantes críticos
    print("\n1. Eliminando filas con valores faltantes críticos...")
    filas_antes = len(df)
    df = df.dropna(subset=['tamaño_m2', 'precio', 'habitaciones'])
    filas_despues = len(df)
    print(f"   Filas eliminadas: {filas_antes - filas_despues}")
    
    # 2. Rellenar valores faltantes en columnas numéricas
    print("\n2. Rellenando valores faltantes...")
    if df['baños'].isnull().sum() > 0:
        df['baños'] = df['baños'].fillna(df['baños'].median())
        print(f"   Baños: {df['baños'].isnull().sum()} valores rellenados con la mediana")
    
    if df['antiguedad_años'].isnull().sum() > 0:
        df['antiguedad_años'] = df['antiguedad_años'].fillna(df['antiguedad_años'].median())
        print(f"   Antigüedad: {df['antiguedad_años'].isnull().sum()} valores rellenados con la mediana")
    
    # 3. Convertir columnas categóricas a numéricas
    print("\n3. Convirtiendo variables categóricas a numéricas...")
    df['garaje'] = df['garaje'].map({'si': 1, 'no': 0})
    df['balcon'] = df['balcon'].map({'si': 1, 'no': 0})
    df['ubicacion'] = df['ubicacion'].map({'centro': 1, 'suburbio': 0})
    print("   ✓ Garaje: si=1, no=0")
    print("   ✓ Balcón: si=1, no=0")
    print("   ✓ Ubicación: centro=1, suburbio=0")
    
    # 4. Eliminar outliers en precio (valores extremos)
    print("\n4. Eliminando outliers en precio...")
    Q1 = df['precio'].quantile(0.25)
    Q3 = df['precio'].quantile(0.75)
    IQR = Q3 - Q1
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    filas_antes = len(df)
    df = df[(df['precio'] >= limite_inferior) & (df['precio'] <= limite_superior)]
    filas_despues = len(df)
    print(f"   Límites: ${limite_inferior:,.0f} - ${limite_superior:,.0f}")
    print(f"   Filas eliminadas: {filas_antes - filas_despues}")
    
    # 5. Eliminar columnas no necesarias para el modelo
    print("\n5. Eliminando columnas no necesarias...")
    df_limpio = df.drop(columns=['id'])
    print(f"   ✓ Columna 'id' eliminada")
    
    print("\n" + "=" * 50)
    print("PASO 4: DATOS LIMPIOS")
    print("=" * 50)
    
    print(f"\nDatos finales: {len(df_limpio)} filas, {len(df_limpio.columns)} columnas")
    print(f"\nValores faltantes restantes:")
    print(df_limpio.isnull().sum())
    
    print(f"\nPrimeras filas de datos limpios:")
    print(df_limpio.head())
    
    print(f"\nEstadísticas finales:")
    print(df_limpio.describe())
    
    # Guardar datos limpios
    print("\n" + "=" * 50)
    print("PASO 5: GUARDANDO DATOS LIMPIOS")
    print("=" * 50)
    
    df_limpio.to_csv(clean_file, index=False)
    print(f"\n✓ Datos limpios guardados en: {clean_file}")
    
    return df_limpio

if __name__ == "__main__":
    df_limpio = limpiar_datos()
    print("\n" + "=" * 50)
    print("LIMPIEZA COMPLETADA EXITOSAMENTE")
    print("=" * 50)

