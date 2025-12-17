"""
Script 7: Feature Engineering con Transformers
Este script muestra cómo usar transformers (DistilBERT) para extraer features de texto
y mejorar el modelo de predicción de precios.

EDUCATIVO: Explica cómo funcionan los transformers y su conexión con LLMs
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Intentar importar transformers
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
    print("✅ Transformers disponible")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers no está instalado.")
    print("   Instálalo con: pip install transformers torch")
    print("   Este script muestra cómo usar transformers para extraer features de texto")

def crear_descripciones_ejemplo(df):
    """
    Crea descripciones de texto para las propiedades basadas en sus características.
    En un caso real, estas descripciones vendrían del dataset.
    """
    descripciones = []
    
    for idx, row in df.iterrows():
        desc = f"Casa de {row['tamaño_m2']:.0f} metros cuadrados con {row['habitaciones']} habitaciones"
        
        if row['baños'] >= 2:
            desc += f" y {row['baños']:.0f} baños"
        else:
            desc += f" y {row['baños']:.0f} baño"
        
        if row['ubicacion'] == 1:
            desc += ". Ubicada en el centro de la ciudad"
        else:
            desc += ". Ubicada en zona residencial"
        
        if row['garaje'] == 1:
            desc += " con garaje"
        
        if row['balcon'] == 1:
            desc += " y balcón"
        
        if row['antiguedad_años'] <= 5:
            desc += ". Propiedad nueva"
        elif row['antiguedad_años'] <= 15:
            desc += ". Propiedad en buen estado"
        else:
            desc += ". Propiedad con algunos años"
        
        descripciones.append(desc)
    
    return descripciones

def extraer_features_transformer(textos, modelo_nombre='distilbert-base-uncased'):
    """
    Extrae features numéricas de textos usando un transformer.
    
    Args:
        textos: Lista de textos a procesar
        modelo_nombre: Nombre del modelo transformer a usar
    
    Returns:
        Array numpy con features extraídas
    """
    if not TRANSFORMERS_AVAILABLE:
        print("❌ Transformers no disponible. No se pueden extraer features.")
        return None
    
    print(f"\n📚 Usando modelo: {modelo_nombre}")
    print("   Este es un transformer pre-entrenado (similar a BERT)")
    print("   Los LLMs como ChatGPT usan arquitectura similar")
    
    # Cargar tokenizer y modelo
    print("\n1. Cargando tokenizer y modelo...")
    tokenizer = AutoTokenizer.from_pretrained(modelo_nombre)
    model = AutoModel.from_pretrained(modelo_nombre)
    model.eval()  # Modo evaluación (no entrenar)
    
    print("   ✓ Modelo cargado")
    print(f"   - Vocabulario: {len(tokenizer)} tokens")
    print(f"   - Parámetros: ~{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    # Procesar textos
    print("\n2. Procesando textos...")
    features_list = []
    
    # Procesar en batches para eficiencia
    batch_size = 8
    
    for i in range(0, len(textos), batch_size):
        batch_texts = textos[i:i+batch_size]
        
        # Tokenizar
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # Obtener embeddings
        with torch.no_grad():
            outputs = model(**encoded)
            # Usar el embedding del token [CLS] (clasificación)
            # o promediar todos los embeddings
            embeddings = outputs.last_hidden_state[:, 0, :].numpy()  # [CLS] token
        
        features_list.append(embeddings)
        
        if (i // batch_size + 1) % 5 == 0:
            print(f"   Procesados {min(i+batch_size, len(textos))}/{len(textos)} textos")
    
    # Combinar todos los features
    features = np.vstack(features_list)
    
    print(f"\n3. Features extraídos:")
    print(f"   - Forma: {features.shape}")
    print(f"   - Cada texto → {features.shape[1]} números (dimensiones del embedding)")
    print(f"   - Estos números capturan el significado semántico del texto")
    
    return features

def reducir_dimensiones(features, n_components=10):
    """
    Reduce la dimensionalidad de los features usando PCA.
    Los embeddings de transformers tienen muchas dimensiones (768 para DistilBERT).
    """
    from sklearn.decomposition import PCA
    
    print(f"\n4. Reduciendo dimensionalidad de {features.shape[1]} a {n_components}...")
    pca = PCA(n_components=n_components)
    features_reducidos = pca.fit_transform(features)
    
    print(f"   ✓ Features reducidos: {features_reducidos.shape}")
    print(f"   - Varianza explicada: {pca.explained_variance_ratio_.sum():.2%}")
    
    return features_reducidos

def comparar_modelos_con_y_sin_texto():
    """
    Compara modelos entrenados con y sin features de texto.
    """
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    
    clean_file = data_dir / "datos_limpios.csv"
    
    print("=" * 70)
    print("TRANSFORMERS Y LLMs - FEATURE ENGINEERING CON TEXTO")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("EXPLICACIÓN: ¿Qué son los Transformers?")
    print("=" * 70)
    print("""
    Los Transformers son la arquitectura base de los LLMs (Large Language Models):
    
    1. ChatGPT, GPT-4, Claude → Basados en Transformers
    2. Procesan texto en paralelo (no secuencial como RNN)
    3. Usan "Self-Attention" para entender relaciones entre palabras
    4. Pre-entrenados en grandes cantidades de texto
    
    En este script:
    - Usamos DistilBERT (versión ligera de BERT)
    - Extraemos embeddings (vectores numéricos) del texto
    - Los agregamos como features al modelo de regresión
    - Comparamos resultados con/sin texto
    """)
    
    # Cargar datos
    print("\n" + "=" * 70)
    print("PASO 1: CARGANDO Y PREPARANDO DATOS")
    print("=" * 70)
    
    df = pd.read_csv(clean_file)
    print(f"\nDatos cargados: {len(df)} filas")
    
    # Crear descripciones de ejemplo
    print("\nCreando descripciones de texto para las propiedades...")
    descripciones = crear_descripciones_ejemplo(df)
    print(f"✓ {len(descripciones)} descripciones creadas")
    print(f"\nEjemplo de descripción:")
    print(f"  '{descripciones[0]}'")
    
    # Preparar datos numéricos
    X_numerico = df.drop(columns=['precio'])
    y = df['precio']
    
    # Dividir datos
    X_train_num, X_test_num, y_train, y_test = train_test_split(
        X_numerico, y, test_size=0.2, random_state=42
    )
    
    # Dividir descripciones también
    descripciones_train = [descripciones[i] for i in X_train_num.index]
    descripciones_test = [descripciones[i] for i in X_test_num.index]
    
    # MODELO SIN TEXTO (baseline)
    print("\n" + "=" * 70)
    print("PASO 2: MODELO SIN TEXTO (BASELINE)")
    print("=" * 70)
    
    modelo_sin_texto = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_sin_texto.fit(X_train_num, y_train)
    
    y_pred_sin_texto = modelo_sin_texto.predict(X_test_num)
    rmse_sin_texto = np.sqrt(mean_squared_error(y_test, y_pred_sin_texto))
    r2_sin_texto = r2_score(y_test, y_pred_sin_texto)
    
    print(f"\nResultados sin texto:")
    print(f"  RMSE: ${rmse_sin_texto:,.2f}")
    print(f"  R²:   {r2_sin_texto:.4f}")
    
    # MODELO CON TEXTO (usando transformers)
    if TRANSFORMERS_AVAILABLE:
        print("\n" + "=" * 70)
        print("PASO 3: EXTRAYENDO FEATURES CON TRANSFORMER")
        print("=" * 70)
        
        # Extraer features de texto
        features_train = extraer_features_transformer(descripciones_train)
        features_test = extraer_features_transformer(descripciones_test)
        
        # Reducir dimensionalidad
        features_train_reducidos = reducir_dimensiones(features_train, n_components=10)
        features_test_reducidos = reducir_dimensiones(features_test, n_components=10)
        
        # Combinar features numéricos + texto
        X_train_combinado = np.hstack([X_train_num.values, features_train_reducidos])
        X_test_combinado = np.hstack([X_test_num.values, features_test_reducidos])
        
        print(f"\n5. Features combinados:")
        print(f"   - Numéricos: {X_train_num.shape[1]} features")
        print(f"   - Texto (transformer): {features_train_reducidos.shape[1]} features")
        print(f"   - Total: {X_train_combinado.shape[1]} features")
        
        print("\n" + "=" * 70)
        print("PASO 4: MODELO CON TEXTO (TRANSFORMER)")
        print("=" * 70)
        
        modelo_con_texto = RandomForestRegressor(n_estimators=100, random_state=42)
        modelo_con_texto.fit(X_train_combinado, y_train)
        
        y_pred_con_texto = modelo_con_texto.predict(X_test_combinado)
        rmse_con_texto = np.sqrt(mean_squared_error(y_test, y_pred_con_texto))
        r2_con_texto = r2_score(y_test, y_pred_con_texto)
        
        print(f"\nResultados con texto (transformer):")
        print(f"  RMSE: ${rmse_con_texto:,.2f}")
        print(f"  R²:   {r2_con_texto:.4f}")
        
        # Comparación
        print("\n" + "=" * 70)
        print("COMPARACIÓN DE RESULTADOS")
        print("=" * 70)
        
        mejora_rmse = ((rmse_sin_texto - rmse_con_texto) / rmse_sin_texto) * 100
        mejora_r2 = ((r2_con_texto - r2_sin_texto) / abs(r2_sin_texto)) * 100
        
        print(f"\n{'Métrica':<20} {'Sin Texto':<20} {'Con Texto':<20} {'Mejora':<15}")
        print("-" * 75)
        print(f"{'RMSE':<20} ${rmse_sin_texto:,.2f}{'':<10} ${rmse_con_texto:,.2f}{'':<10} {mejora_rmse:+.2f}%")
        print(f"{'R²':<20} {r2_sin_texto:.4f}{'':<15} {r2_con_texto:.4f}{'':<15} {mejora_r2:+.2f}%")
        
        if mejora_rmse > 0:
            print(f"\n✅ El modelo con transformer mejoró en {mejora_rmse:.2f}%")
            print("   Los features de texto ayudaron a predecir mejor los precios")
        else:
            print(f"\n⚠️ El modelo con transformer no mejoró significativamente")
            print("   Esto puede deberse a que el texto no agrega información nueva")
            print("   o que necesitamos más datos de texto")
        
        # Guardar modelo
        if mejora_rmse > 0:
            modelo_file = models_dir / "modelo_con_transformer.pkl"
            joblib.dump(modelo_con_texto, modelo_file)
            print(f"\n✓ Modelo con transformer guardado en: {modelo_file}")
    else:
        print("\n" + "=" * 70)
        print("TRANSFORMERS NO DISPONIBLE")
        print("=" * 70)
        print("\nPara usar transformers:")
        print("1. Instala: pip install transformers torch")
        print("2. El modelo descargará DistilBERT la primera vez (~250MB)")
        print("3. Ejecuta este script nuevamente")
        print("\nEste script es principalmente educativo para entender:")
        print("- Cómo funcionan los transformers")
        print("- Cómo se relacionan con LLMs")
        print("- Cómo extraer features de texto para ML")
    
    print("\n" + "=" * 70)
    print("CONCLUSIÓN EDUCATIVA")
    print("=" * 70)
    print("""
    Los Transformers:
    1. Procesan texto y extraen significado semántico
    2. Son la base de LLMs como ChatGPT
    3. Pueden mejorar modelos de ML agregando información de texto
    4. Los embeddings capturan relaciones entre palabras
    
    En este ejemplo:
    - Usamos DistilBERT para procesar descripciones
    - Extraímos embeddings (vectores numéricos)
    - Los agregamos como features al modelo
    - Esto muestra cómo los transformers pueden mejorar predicciones
    
    Los LLMs modernos (GPT, Claude) usan la misma arquitectura base,
    pero están entrenados en muchísimo más texto y con más parámetros.
    """)

if __name__ == "__main__":
    comparar_modelos_con_y_sin_texto()

