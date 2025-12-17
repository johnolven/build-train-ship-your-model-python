"""
Script 5: Predicción con Modelo Entrenado
Este script permite hacer predicciones con el modelo entrenado.
"""

import pandas as pd
import joblib
from pathlib import Path

def hacer_prediccion(tamaño_m2, habitaciones, baños, antiguedad_años, 
                     ubicacion, garaje, balcon, modelo_tipo='ajustado'):
    """
    Hace una predicción de precio usando el modelo entrenado.
    
    Args:
        tamaño_m2: Tamaño en metros cuadrados
        habitaciones: Número de habitaciones
        baños: Número de baños
        antiguedad_años: Años de antigüedad
        ubicacion: 'centro' o 'suburbio'
        garaje: 'si' o 'no'
        balcon: 'si' o 'no'
        modelo_tipo: 'linear', 'random_forest', o 'ajustado'
    
    Returns:
        Precio predicho
    """
    # Definir rutas
    base_dir = Path(__file__).parent.parent
    models_dir = base_dir / "models"
    
    modelo_file = models_dir / f"modelo_{modelo_tipo}.pkl"
    
    if not modelo_file.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado: {modelo_file}\n"
            "Asegúrate de haber ejecutado primero los scripts de entrenamiento."
        )
    
    # Cargar modelo
    modelo = joblib.load(modelo_file)
    
    # Preparar datos
    ubicacion_num = 1 if ubicacion.lower() == 'centro' else 0
    garaje_num = 1 if garaje.lower() == 'si' else 0
    balcon_num = 1 if balcon.lower() == 'si' else 0
    
    datos = pd.DataFrame({
        'tamaño_m2': [tamaño_m2],
        'habitaciones': [habitaciones],
        'baños': [baños],
        'antiguedad_años': [antiguedad_años],
        'ubicacion': [ubicacion_num],
        'garaje': [garaje_num],
        'balcon': [balcon_num]
    })
    
    # Hacer predicción
    precio_predicho = modelo.predict(datos)[0]
    
    return precio_predicho

def ejemplo_predicciones():
    """Ejemplos de predicciones con diferentes propiedades."""
    print("=" * 70)
    print("EJEMPLOS DE PREDICCIONES")
    print("=" * 70)
    
    ejemplos = [
        {
            'nombre': 'Apartamento pequeño en centro',
            'tamaño_m2': 70,
            'habitaciones': 1,
            'baños': 1,
            'antiguedad_años': 3,
            'ubicacion': 'centro',
            'garaje': 'no',
            'balcon': 'si'
        },
        {
            'nombre': 'Casa mediana en suburbio',
            'tamaño_m2': 120,
            'habitaciones': 3,
            'baños': 2,
            'antiguedad_años': 10,
            'ubicacion': 'suburbio',
            'garaje': 'si',
            'balcon': 'si'
        },
        {
            'nombre': 'Casa grande en suburbio',
            'tamaño_m2': 180,
            'habitaciones': 5,
            'baños': 4,
            'antiguedad_años': 20,
            'ubicacion': 'suburbio',
            'garaje': 'si',
            'balcon': 'si'
        }
    ]
    
    try:
        for ejemplo in ejemplos:
            precio = hacer_prediccion(
                ejemplo['tamaño_m2'],
                ejemplo['habitaciones'],
                ejemplo['baños'],
                ejemplo['antiguedad_años'],
                ejemplo['ubicacion'],
                ejemplo['garaje'],
                ejemplo['balcon']
            )
            
            print(f"\n{ejemplo['nombre']}:")
            print(f"  Tamaño: {ejemplo['tamaño_m2']} m²")
            print(f"  Habitaciones: {ejemplo['habitaciones']}")
            print(f"  Baños: {ejemplo['baños']}")
            print(f"  Antigüedad: {ejemplo['antiguedad_años']} años")
            print(f"  Ubicación: {ejemplo['ubicacion']}")
            print(f"  Garaje: {ejemplo['garaje']}")
            print(f"  Balcón: {ejemplo['balcon']}")
            print(f"  → Precio Predicho: ${precio:,.2f}")
        
        print("\n" + "=" * 70)
        print("PREDICCIONES COMPLETADAS")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPor favor ejecuta primero:")
        print("  1. python scripts/1_limpieza_datos.py")
        print("  2. python scripts/2_entrenar_modelo.py")
        print("  3. python scripts/4_ajustar_reentrenar.py")

if __name__ == "__main__":
    ejemplo_predicciones()

