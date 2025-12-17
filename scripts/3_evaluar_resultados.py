"""
Script 3: Evaluación de Resultados
Este script carga el modelo entrenado y evalúa sus resultados con visualizaciones.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from pathlib import Path

def evaluar_resultados(modelo_tipo='linear'):
    """
    Evalúa los resultados del modelo entrenado.
    
    Args:
        modelo_tipo: 'linear' o 'random_forest'
    """
    # Definir rutas
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    
    clean_file = data_dir / "datos_limpios.csv"
    modelo_file = models_dir / f"modelo_{modelo_tipo}.pkl"
    metricas_file = models_dir / f"metricas_{modelo_tipo}.json"
    
    print("=" * 50)
    print(f"EVALUACIÓN DE RESULTADOS - {modelo_tipo.upper()}")
    print("=" * 50)
    
    # Cargar datos
    print("\n1. Cargando datos...")
    df = pd.read_csv(clean_file)
    X = df.drop(columns=['precio'])
    y = df['precio']
    
    # Cargar modelo
    print("2. Cargando modelo...")
    modelo = joblib.load(modelo_file)
    
    # Cargar métricas
    print("3. Cargando métricas...")
    with open(metricas_file, 'r') as f:
        metricas = json.load(f)
    
    # Hacer predicciones
    print("4. Generando predicciones...")
    y_pred = modelo.predict(X)
    
    print("\n" + "=" * 50)
    print("RESUMEN DE MÉTRICAS")
    print("=" * 50)
    
    print(f"\nModelo: {metricas['modelo_tipo']}")
    print(f"\n--- CONJUNTO DE PRUEBA ---")
    print(f"RMSE: ${metricas['prueba']['rmse']:,.2f}")
    print(f"MAE:  ${metricas['prueba']['mae']:,.2f}")
    print(f"R²:   {metricas['prueba']['r2']:.4f}")
    
    print("\n" + "=" * 50)
    print("ANÁLISIS DE ERRORES")
    print("=" * 50)
    
    # Calcular errores
    errores = y - y_pred
    errores_abs = np.abs(errores)
    errores_porcentuales = (errores_abs / y) * 100
    
    print(f"\nError promedio: ${np.mean(errores_abs):,.2f}")
    print(f"Error mediano: ${np.median(errores_abs):,.2f}")
    print(f"Error máximo: ${np.max(errores_abs):,.2f}")
    print(f"Error mínimo: ${np.min(errores_abs):,.2f}")
    print(f"\nError porcentual promedio: {np.mean(errores_porcentuales):.2f}%")
    
    # Crear visualizaciones
    print("\n" + "=" * 50)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 50)
    
    # Configurar estilo
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Crear figura con subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Evaluación del Modelo - {modelo_tipo.upper()}', fontsize=16, fontweight='bold')
    
    # 1. Predicciones vs Valores Reales
    ax1 = axes[0, 0]
    ax1.scatter(y, y_pred, alpha=0.6)
    ax1.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Predicción Perfecta')
    ax1.set_xlabel('Precio Real ($)')
    ax1.set_ylabel('Precio Predicho ($)')
    ax1.set_title('Predicciones vs Valores Reales')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Distribución de Errores
    ax2 = axes[0, 1]
    ax2.hist(errores, bins=30, edgecolor='black', alpha=0.7)
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Error = 0')
    ax2.set_xlabel('Error (Precio Real - Predicho)')
    ax2.set_ylabel('Frecuencia')
    ax2.set_title('Distribución de Errores')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Errores Absolutos
    ax3 = axes[1, 0]
    ax3.scatter(range(len(errores_abs)), sorted(errores_abs), alpha=0.6)
    ax3.set_xlabel('Muestra (ordenada)')
    ax3.set_ylabel('Error Absoluto ($)')
    ax3.set_title('Errores Absolutos por Muestra')
    ax3.grid(True, alpha=0.3)
    
    # 4. Comparación de Distribuciones
    ax4 = axes[1, 1]
    ax4.hist(y, bins=30, alpha=0.5, label='Precios Reales', edgecolor='black')
    ax4.hist(y_pred, bins=30, alpha=0.5, label='Precios Predichos', edgecolor='black')
    ax4.set_xlabel('Precio ($)')
    ax4.set_ylabel('Frecuencia')
    ax4.set_title('Distribución: Reales vs Predichos')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Guardar gráfico
    output_dir = base_dir / "models"
    output_dir.mkdir(exist_ok=True)
    grafico_file = output_dir / f"evaluacion_{modelo_tipo}.png"
    plt.savefig(grafico_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Gráfico guardado en: {grafico_file}")
    
    # Mostrar algunas predicciones de ejemplo
    print("\n" + "=" * 50)
    print("EJEMPLOS DE PREDICCIONES")
    print("=" * 50)
    
    df_ejemplos = pd.DataFrame({
        'Precio_Real': y.values[:10],
        'Precio_Predicho': y_pred[:10],
        'Error': errores[:10],
        'Error_%': errores_porcentuales[:10]
    })
    df_ejemplos['Precio_Real'] = df_ejemplos['Precio_Real'].apply(lambda x: f"${x:,.0f}")
    df_ejemplos['Precio_Predicho'] = df_ejemplos['Precio_Predicho'].apply(lambda x: f"${x:,.0f}")
    df_ejemplos['Error'] = df_ejemplos['Error'].apply(lambda x: f"${x:,.0f}")
    df_ejemplos['Error_%'] = df_ejemplos['Error_%'].apply(lambda x: f"{x:.2f}%")
    
    print("\nPrimeras 10 predicciones:")
    print(df_ejemplos.to_string(index=True))
    
    return metricas, errores

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("EVALUACIÓN DE MODELO DE REGRESIÓN LINEAL")
    print("=" * 60)
    metricas_linear, errores_linear = evaluar_resultados('linear')
    
    print("\n\n" + "=" * 60)
    print("EVALUACIÓN DE MODELO RANDOM FOREST")
    print("=" * 60)
    metricas_rf, errores_rf = evaluar_resultados('random_forest')
    
    print("\n" + "=" * 60)
    print("EVALUACIÓN COMPLETADA")
    print("=" * 60)

