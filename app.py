"""
Aplicación Web Interactiva - Curso de Machine Learning
Interfaz visual para explorar, entrenar y usar modelos de ML
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

# Importar XGBoost si está disponible
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Configuración de la página
st.set_page_config(
    page_title="Curso ML - Predicción de Precios",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo personalizado
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="main-header">🏠 Curso de Machine Learning</h1>', unsafe_allow_html=True)
st.markdown("### Predicción de Precios de Propiedades - Interfaz Interactiva")

# Definir rutas
base_dir = Path(__file__).parent
data_dir = base_dir / "data"
models_dir = base_dir / "models"

# Sidebar - Navegación
st.sidebar.title("📚 Navegación")
pagina = st.sidebar.radio(
    "Selecciona una sección:",
    ["🏠 Inicio", "📊 Exploración de Datos", "🧹 Limpieza de Datos", 
     "🤖 Entrenar Modelos", "📈 Evaluación", "🔮 Hacer Predicciones"]
)

# ===========================================
# PÁGINA 1: INICIO
# ===========================================
if pagina == "🏠 Inicio":
    st.header("Bienvenido al Curso de Machine Learning")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📁 Datos", "50 propiedades", "Inmobiliarias")
    
    with col2:
        st.metric("🤖 Modelos", "2 tipos", "Lineal + Random Forest")
    
    with col3:
        st.metric("📊 Características", "7 variables", "Para predecir precio")
    
    st.markdown("---")
    
    st.markdown("""
    ### 🎯 ¿Qué puedes hacer aquí?
    
    Esta aplicación web te permite:
    
    1. **📊 Explorar los datos**: Visualiza las propiedades y sus características
    2. **🧹 Ver la limpieza**: Observa cómo se procesan los datos
    3. **🤖 Entrenar modelos**: Crea y entrena modelos de Machine Learning
    4. **📈 Evaluar resultados**: Compara modelos y ve métricas
    5. **🔮 Hacer predicciones**: Predice precios de nuevas propiedades
    
    ### 🚀 Flujo del Proyecto
    
    ```
    Datos Raw → Limpieza → Entrenamiento → Evaluación → Predicción
    ```
    
    ### 💡 Consejo
    
    Usa el menú lateral para navegar entre las diferentes secciones y experimenta
    con los controles interactivos para entender mejor cómo funciona el Machine Learning.
    """)

# ===========================================
# PÁGINA 2: EXPLORACIÓN DE DATOS
# ===========================================
elif pagina == "📊 Exploración de Datos":
    st.header("📊 Exploración de Datos")
    
    # Cargar datos
    try:
        raw_file = data_dir / "datos_raw.csv"
        df = pd.read_csv(raw_file)
        
        st.success(f"✅ Datos cargados: {len(df)} filas, {len(df.columns)} columnas")
        
        # Tabs para diferentes visualizaciones
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Datos", "📊 Estadísticas", "📈 Visualizaciones", "🔍 Análisis"])
        
        with tab1:
            st.subheader("Datos Raw")
            st.dataframe(df, use_container_width=True)
            
            st.subheader("Información del Dataset")
            st.text(f"""
            Filas: {len(df)}
            Columnas: {len(df.columns)}
            Valores faltantes: {df.isnull().sum().sum()}
            """)
        
        with tab2:
            st.subheader("Estadísticas Descriptivas")
            st.dataframe(df.describe(), use_container_width=True)
            
            st.subheader("Valores Faltantes")
            missing = df.isnull().sum()
            missing_df = pd.DataFrame({
                'Columna': missing.index,
                'Valores Faltantes': missing.values
            })
            st.dataframe(missing_df[missing_df['Valores Faltantes'] > 0], use_container_width=True)
        
        with tab3:
            st.subheader("Distribución de Precios")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df['precio'], bins=20, edgecolor='black', alpha=0.7, color='skyblue')
            ax.set_xlabel('Precio ($)')
            ax.set_ylabel('Frecuencia')
            ax.set_title('Distribución de Precios de Propiedades')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            st.subheader("Relación Tamaño vs Precio")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(df['tamaño_m2'], df['precio'], alpha=0.6, color='coral')
            ax.set_xlabel('Tamaño (m²)')
            ax.set_ylabel('Precio ($)')
            ax.set_title('Relación entre Tamaño y Precio')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Matriz de correlación
            st.subheader("Matriz de Correlación")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            corr_matrix = df[numeric_cols].corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
            plt.title('Matriz de Correlación')
            st.pyplot(fig)
        
        with tab4:
            st.subheader("Análisis por Ubicación")
            ubicacion_stats = df.groupby('ubicacion')['precio'].agg(['mean', 'count'])
            st.dataframe(ubicacion_stats, use_container_width=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            df.boxplot(column='precio', by='ubicacion', ax=ax)
            ax.set_title('Distribución de Precios por Ubicación')
            ax.set_xlabel('Ubicación')
            ax.set_ylabel('Precio ($)')
            st.pyplot(fig)
    
    except FileNotFoundError:
        st.error("❌ No se encontró el archivo de datos. Asegúrate de tener datos_raw.csv en la carpeta data/")

# ===========================================
# PÁGINA 3: LIMPIEZA DE DATOS
# ===========================================
elif pagina == "🧹 Limpieza de Datos":
    st.header("🧹 Limpieza de Datos")
    
    try:
        raw_file = data_dir / "datos_raw.csv"
        df = pd.read_csv(raw_file)
        
        st.info("Esta sección muestra el proceso de limpieza de datos paso a paso")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📥 Datos Originales")
            st.metric("Filas", len(df))
            st.metric("Valores Faltantes", df.isnull().sum().sum())
            st.dataframe(df.head(), use_container_width=True)
        
        # Proceso de limpieza
        df_limpio = df.copy()
        
        st.markdown("### 🔄 Proceso de Limpieza")
        
        # Paso 1
        st.markdown("#### 1️⃣ Eliminar valores faltantes críticos")
        filas_antes = len(df_limpio)
        df_limpio = df_limpio.dropna(subset=['tamaño_m2', 'precio', 'habitaciones'])
        filas_despues = len(df_limpio)
        st.success(f"Filas eliminadas: {filas_antes - filas_despues}")
        
        # Paso 2
        st.markdown("#### 2️⃣ Rellenar valores faltantes")
        if df_limpio['baños'].isnull().sum() > 0:
            df_limpio['baños'] = df_limpio['baños'].fillna(df_limpio['baños'].median())
        if df_limpio['antiguedad_años'].isnull().sum() > 0:
            df_limpio['antiguedad_años'] = df_limpio['antiguedad_años'].fillna(df_limpio['antiguedad_años'].median())
        st.success("Valores faltantes rellenados con la mediana")
        
        # Paso 3
        st.markdown("#### 3️⃣ Convertir variables categóricas")
        df_limpio['garaje'] = df_limpio['garaje'].map({'si': 1, 'no': 0})
        df_limpio['balcon'] = df_limpio['balcon'].map({'si': 1, 'no': 0})
        df_limpio['ubicacion'] = df_limpio['ubicacion'].map({'centro': 1, 'suburbio': 0})
        st.success("Variables categóricas convertidas a numéricas")
        
        # Paso 4
        st.markdown("#### 4️⃣ Eliminar outliers")
        Q1 = df_limpio['precio'].quantile(0.25)
        Q3 = df_limpio['precio'].quantile(0.75)
        IQR = Q3 - Q1
        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR
        filas_antes = len(df_limpio)
        df_limpio = df_limpio[(df_limpio['precio'] >= limite_inferior) & (df_limpio['precio'] <= limite_superior)]
        filas_despues = len(df_limpio)
        st.info(f"Límites: ${limite_inferior:,.0f} - ${limite_superior:,.0f}")
        st.success(f"Filas eliminadas por outliers: {filas_antes - filas_despues}")
        
        # Paso 5
        st.markdown("#### 5️⃣ Eliminar columnas no necesarias")
        df_limpio = df_limpio.drop(columns=['id'])
        st.success("Columna 'id' eliminada")
        
        with col2:
            st.subheader("✨ Datos Limpios")
            st.metric("Filas", len(df_limpio))
            st.metric("Valores Faltantes", df_limpio.isnull().sum().sum())
            st.dataframe(df_limpio.head(), use_container_width=True)
        
        # Comparación visual
        st.markdown("### 📊 Comparación Antes/Después")
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].hist(df['precio'], bins=20, edgecolor='black', alpha=0.7, color='red', label='Original')
        axes[0].set_title('Distribución Original')
        axes[0].set_xlabel('Precio ($)')
        axes[0].set_ylabel('Frecuencia')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].hist(df_limpio['precio'], bins=20, edgecolor='black', alpha=0.7, color='green', label='Limpio')
        axes[1].set_title('Distribución Después de Limpieza')
        axes[1].set_xlabel('Precio ($)')
        axes[1].set_ylabel('Frecuencia')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Guardar datos limpios
        if st.button("💾 Guardar Datos Limpios"):
            clean_file = data_dir / "datos_limpios.csv"
            df_limpio.to_csv(clean_file, index=False)
            st.success(f"✅ Datos guardados en {clean_file}")
    
    except FileNotFoundError:
        st.error("❌ No se encontró el archivo de datos")

# ===========================================
# PÁGINA 4: ENTRENAR MODELOS
# ===========================================
elif pagina == "🤖 Entrenar Modelos":
    st.header("🤖 Entrenar Modelos de Machine Learning")
    
    try:
        clean_file = data_dir / "datos_limpios.csv"
        df = pd.read_csv(clean_file)
        
        st.success(f"✅ Datos limpios cargados: {len(df)} filas")
        
        # Preparar datos
        X = df.drop(columns=['precio'])
        y = df['precio']
        
        # Dividir datos
        test_size = st.slider("Tamaño del conjunto de prueba (%)", 10, 40, 20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size/100, random_state=42
        )
        
        st.info(f"📊 Entrenamiento: {len(X_train)} muestras ({100-test_size}%) | Prueba: {len(X_test)} muestras ({test_size}%)")
        
        # Seleccionar modelo
        modelos_disponibles = [
            "Regresión Lineal",
            "Random Forest",
            "Gradient Boosting",
            "AdaBoost",
            "Ridge Regression",
            "Lasso Regression",
            "ElasticNet",
            "Support Vector Regression (SVR)",
            "Neural Network (MLP)"
        ]
        
        if XGBOOST_AVAILABLE:
            modelos_disponibles.insert(2, "XGBoost")  # Insertar después de Random Forest
        
        modelo_tipo = st.selectbox("Selecciona el modelo a entrenar:", modelos_disponibles)
        
        # Parámetros específicos por modelo
        col_params1, col_params2 = st.columns(2)
        
        with col_params1:
            if "Random Forest" in modelo_tipo or "Gradient Boosting" in modelo_tipo or "XGBoost" in modelo_tipo:
                n_estimators = st.slider("Número de árboles/estimadores", 10, 300, 100)
            if "Neural Network" in modelo_tipo:
                hidden_layers = st.slider("Neuronas en capa oculta", 10, 200, 100)
                max_iter = st.slider("Máximo de iteraciones", 100, 1000, 500)
        
        with col_params2:
            if "Ridge" in modelo_tipo or "Lasso" in modelo_tipo or "ElasticNet" in modelo_tipo:
                alpha = st.slider("Alpha (regularización)", 0.1, 10.0, 1.0, 0.1)
            if "ElasticNet" in modelo_tipo:
                l1_ratio = st.slider("L1 Ratio", 0.0, 1.0, 0.5, 0.1)
            if "SVR" in modelo_tipo:
                C = st.slider("C (regularización)", 0.1, 1000.0, 100.0, 10.0)
                epsilon = st.slider("Epsilon", 0.01, 1.0, 0.1, 0.01)
        
        if st.button("🚀 Entrenar Modelo"):
            with st.spinner("Entrenando modelo..."):
                # Crear modelo según selección
                if modelo_tipo == "Regresión Lineal":
                    modelo = LinearRegression()
                elif modelo_tipo == "Random Forest":
                    modelo = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
                elif modelo_tipo == "XGBoost":
                    if not XGBOOST_AVAILABLE:
                        st.error("XGBoost no está instalado. Instálalo con: pip install xgboost")
                        st.stop()
                    modelo = xgb.XGBRegressor(n_estimators=n_estimators, random_state=42, verbosity=0)
                elif modelo_tipo == "Gradient Boosting":
                    modelo = GradientBoostingRegressor(n_estimators=n_estimators, random_state=42)
                elif modelo_tipo == "AdaBoost":
                    modelo = AdaBoostRegressor(n_estimators=50, random_state=42)
                elif modelo_tipo == "Ridge Regression":
                    modelo = Ridge(alpha=alpha)
                elif modelo_tipo == "Lasso Regression":
                    modelo = Lasso(alpha=alpha)
                elif modelo_tipo == "ElasticNet":
                    modelo = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
                elif modelo_tipo == "Support Vector Regression (SVR)":
                    modelo = SVR(kernel='rbf', C=C, gamma='scale', epsilon=epsilon)
                elif modelo_tipo == "Neural Network (MLP)":
                    modelo = MLPRegressor(hidden_layer_sizes=(hidden_layers,), max_iter=max_iter, random_state=42)
                else:
                    st.error(f"Modelo {modelo_tipo} no reconocido")
                    st.stop()
                
                # Entrenar
                modelo.fit(X_train, y_train)
                
                # Predicciones
                y_train_pred = modelo.predict(X_train)
                y_test_pred = modelo.predict(X_test)
                
                # Métricas
                train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                train_mae = mean_absolute_error(y_train, y_train_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                
                st.success("✅ Modelo entrenado exitosamente!")
                
                # Mostrar métricas
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("RMSE Entrenamiento", f"${train_rmse:,.2f}")
                with col2:
                    st.metric("RMSE Prueba", f"${test_rmse:,.2f}")
                with col3:
                    st.metric("R² Entrenamiento", f"{train_r2:.4f}")
                with col4:
                    st.metric("R² Prueba", f"{test_r2:.4f}")
                
                # Visualización
                fig, axes = plt.subplots(1, 2, figsize=(15, 5))
                
                # Entrenamiento
                axes[0].scatter(y_train, y_train_pred, alpha=0.6)
                axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
                axes[0].set_xlabel('Precio Real ($)')
                axes[0].set_ylabel('Precio Predicho ($)')
                axes[0].set_title(f'{modelo_tipo} - Entrenamiento')
                axes[0].grid(True, alpha=0.3)
                
                # Prueba
                axes[1].scatter(y_test, y_test_pred, alpha=0.6)
                axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                axes[1].set_xlabel('Precio Real ($)')
                axes[1].set_ylabel('Precio Predicho ($)')
                axes[1].set_title(f'{modelo_tipo} - Prueba')
                axes[1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Importancia de características (para modelos que la soportan)
                modelos_con_importancia = ["Random Forest", "XGBoost", "Gradient Boosting", "AdaBoost"]
                if any(m in modelo_tipo for m in modelos_con_importancia):
                    if hasattr(modelo, 'feature_importances_'):
                        st.subheader("📊 Importancia de Características")
                        importancias = pd.DataFrame({
                            'Característica': X.columns,
                            'Importancia': modelo.feature_importances_
                        }).sort_values('Importancia', ascending=False)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.barplot(data=importancias, x='Importancia', y='Característica', ax=ax)
                        ax.set_title(f'Importancia de Características - {modelo_tipo}')
                        st.pyplot(fig)
                
                # Guardar modelo
                if st.button("💾 Guardar Modelo"):
                    modelo_file = models_dir / f"modelo_{modelo_tipo.lower().replace(' ', '_')}.pkl"
                    joblib.dump(modelo, modelo_file)
                    st.success(f"✅ Modelo guardado en {modelo_file}")
    
    except FileNotFoundError:
        st.error("❌ No se encontraron datos limpios. Ejecuta primero la limpieza de datos.")

# ===========================================
# PÁGINA 5: EVALUACIÓN Y COMPARACIÓN
# ===========================================
elif pagina == "📈 Evaluación":
    st.header("📈 Evaluación y Comparación de Modelos")
    st.markdown("### 🏆 Identifica el mejor modelo y reentrénalo para mejorar resultados")
    
    # Sección de explicación de métricas
    with st.expander("📚 ¿Qué significan estas métricas? (Click para expandir)", expanded=False):
        st.markdown("""
        ### 📊 Métricas de Evaluación de Modelos
        
        Para evaluar qué tan bueno es un modelo de Machine Learning, usamos diferentes métricas.
        Cada una mide algo diferente y nos ayuda a entender el rendimiento del modelo.
        
        ---
        
        #### 1️⃣ **RMSE (Root Mean Squared Error) - Error Cuadrático Medio en la Raíz**
        
        **¿Qué mide?**
        - El error promedio que comete el modelo al predecir
        - Se expresa en las mismas unidades que la variable objetivo (en este caso, dólares)
        
        **¿Cómo interpretarlo?**
        - **Menor es mejor** ✅
        - Si RMSE = $5,000, significa que en promedio el modelo se equivoca por $5,000
        - Penaliza más los errores grandes (porque eleva al cuadrado)
        
        **Ejemplo:**
        - Precio real: $200,000
        - Precio predicho: $195,000
        - Error: $5,000
        
        **Fórmula:** √(Σ(predicción - real)² / n)
        
        **🔗 Más información:**
        - [Wikipedia - Root Mean Square Deviation](https://en.wikipedia.org/wiki/Root_mean_square_deviation)
        - [Scikit-learn Documentation - RMSE](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-error)
        - [Towards Data Science - Understanding RMSE](https://towardsdatascience.com/understanding-regression-error-metrics-9af4346fd4ce)
        
        ---
        
        #### 2️⃣ **R² (R-squared / Coeficiente de Determinación)**
        
        **¿Qué mide?**
        - Qué porcentaje de la variabilidad en los precios puede explicar el modelo
        - Va de 0 a 1 (o 0% a 100%)
        
        **¿Cómo interpretarlo?**
        - **Mayor es mejor** ✅
        - **R² = 0.95** significa que el modelo explica el 95% de la variabilidad
        - **R² = 0.50** significa que el modelo explica solo el 50%
        - **R² = 1.0** sería perfecto (imposible en la realidad)
        - **R² < 0** significa que el modelo es peor que simplemente predecir el promedio
        
        **Ejemplo:**
        - R² = 0.92 → El modelo explica el 92% de por qué los precios varían
        - R² = 0.75 → El modelo explica el 75% de la variabilidad
        
        **Fórmula:** 1 - (SS_residual / SS_total)
        
        **🔗 Más información:**
        - [Wikipedia - Coefficient of Determination](https://en.wikipedia.org/wiki/Coefficient_of_determination)
        - [Scikit-learn Documentation - R² Score](https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score)
        - [Statistics How To - R Squared](https://www.statisticshowto.com/probability-and-statistics/coefficient-of-determination-r-squared/)
        
        ---
        
        #### 3️⃣ **MAE (Mean Absolute Error) - Error Absoluto Medio**
        
        **¿Qué mide?**
        - El error promedio en valor absoluto (sin importar si es positivo o negativo)
        - También se expresa en las mismas unidades (dólares)
        
        **¿Cómo interpretarlo?**
        - **Menor es mejor** ✅
        - Si MAE = $4,000, significa que en promedio el modelo se equivoca por $4,000
        - No penaliza tanto los errores grandes como RMSE
        - Es más fácil de interpretar que RMSE
        
        **Ejemplo:**
        - Precio real: $200,000
        - Precio predicho: $195,000
        - Error absoluto: |$5,000| = $5,000
        
        **Fórmula:** Σ|predicción - real| / n
        
        **🔗 Más información:**
        - [Wikipedia - Mean Absolute Error](https://en.wikipedia.org/wiki/Mean_absolute_error)
        - [Scikit-learn Documentation - MAE](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error)
        - [Machine Learning Mastery - MAE](https://machinelearningmastery.com/regression-metrics-for-machine-learning/)
        
        ---
        
        ### 🔄 Comparación de Métricas
        
        | Métrica | Mejor es... | Unidades | Penaliza errores grandes |
        |---------|-------------|----------|---------------------------|
        | **RMSE** | Menor | Dólares | ✅ Sí (más) |
        | **R²** | Mayor | 0-1 (porcentaje) | ❌ No |
        | **MAE** | Menor | Dólares | ❌ No |
        
        **💡 Consejo:** 
        - Usa **RMSE** si quieres penalizar más los errores grandes
        - Usa **MAE** si todos los errores son igual de importantes
        - Usa **R²** para entender qué porcentaje explica el modelo
        
        ---
        
        ### 📖 Recursos Adicionales
        
        - [Scikit-learn - Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
        - [Towards Data Science - Regression Metrics](https://towardsdatascience.com/understanding-regression-error-metrics-9af4346fd4ce)
        - [Machine Learning Mastery - Metrics](https://machinelearningmastery.com/regression-metrics-for-machine-learning/)
        """)
    
    # Cargar modelos si existen (buscar todos los modelos guardados)
    modelos_disponibles = {}
    modelos_nombres = {
        "modelo_linear.pkl": "Regresión Lineal",
        "modelo_random_forest.pkl": "Random Forest",
        "modelo_xgboost.pkl": "XGBoost",
        "modelo_gradient_boosting.pkl": "Gradient Boosting",
        "modelo_adaboost.pkl": "AdaBoost",
        "modelo_svr.pkl": "Support Vector Regression",
        "modelo_neural_network.pkl": "Neural Network",
        "modelo_ridge.pkl": "Ridge Regression",
        "modelo_lasso.pkl": "Lasso Regression",
        "modelo_elasticnet.pkl": "ElasticNet",
        "modelo_ajustado.pkl": "Random Forest Ajustado",
        "modelo_mejorado.pkl": "Modelo Mejorado",
        "modelo_optimizado_gridsearch.pkl": "Modelo Optimizado"
    }
    
    for archivo, nombre in modelos_nombres.items():
        modelo_file = models_dir / archivo
        if modelo_file.exists():
            modelos_disponibles[nombre] = modelo_file
    
    if not modelos_disponibles:
        st.warning("⚠️ No hay modelos entrenados. Ve a la sección 'Entrenar Modelos' primero.")
    else:
        try:
            clean_file = data_dir / "datos_limpios.csv"
            df = pd.read_csv(clean_file)
            X = df.drop(columns=['precio'])
            y = df['precio']
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            resultados = []
            
            for modelo_nombre, modelo_file in modelos_disponibles.items():
                modelo = joblib.load(modelo_file)
                
                y_train_pred = modelo.predict(X_train)
                y_test_pred = modelo.predict(X_test)
                
                train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
                train_mae = mean_absolute_error(y_train, y_train_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                
                resultados.append({
                    'Modelo': modelo_nombre,
                    'RMSE Entrenamiento': train_rmse,
                    'RMSE Prueba': test_rmse,
                    'MAE Prueba': test_mae,
                    'R² Entrenamiento': train_r2,
                    'R² Prueba': test_r2
                })
            
            # Identificar el mejor modelo (menor RMSE en prueba)
            mejor_modelo = min(resultados, key=lambda x: x['RMSE Prueba'])
            
            # Mostrar el mejor modelo destacado
            st.markdown("---")
            st.markdown("### 🏆 MEJOR MODELO")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Modelo", mejor_modelo['Modelo'], delta="🏆 Mejor")
            with col2:
                st.metric("RMSE Prueba", f"${mejor_modelo['RMSE Prueba']:,.2f}", 
                         delta=f"-${mejor_modelo['RMSE Prueba']:,.2f}")
            with col3:
                st.metric("R² Prueba", f"{mejor_modelo['R² Prueba']:.4f}", 
                         delta=f"+{mejor_modelo['R² Prueba']:.4f}")
            with col4:
                st.metric("MAE Prueba", f"${mejor_modelo['MAE Prueba']:,.2f}")
            
            # Tabla comparativa completa
            st.markdown("---")
            st.subheader("📊 Comparación Completa de Todos los Modelos")
            resultados_df = pd.DataFrame(resultados)
            
            # Resaltar el mejor modelo en la tabla
            def highlight_best(row):
                if row['Modelo'] == mejor_modelo['Modelo']:
                    return ['background-color: #90EE90'] * len(row)
                return [''] * len(row)
            
            st.dataframe(
                resultados_df.style.apply(highlight_best, axis=1),
                use_container_width=True
            )
            
            # Gráfico comparativo mejorado
            st.markdown("---")
            st.subheader("📈 Visualización Comparativa")
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            modelos_nombres = [r['Modelo'] for r in resultados]
            rmse_train = [r['RMSE Entrenamiento'] for r in resultados]
            rmse_test = [r['RMSE Prueba'] for r in resultados]
            r2_test = [r['R² Prueba'] for r in resultados]
            mae_test = [r['MAE Prueba'] for r in resultados]
            
            # Colores: verde para el mejor, otros colores para el resto
            colores = ['#90EE90' if m == mejor_modelo['Modelo'] else '#FFB6C1' for m in modelos_nombres]
            
            # RMSE Entrenamiento vs Prueba
            x_pos = np.arange(len(modelos_nombres))
            width = 0.35
            axes[0, 0].bar(x_pos - width/2, rmse_train, width, label='Entrenamiento', color='skyblue', alpha=0.7)
            axes[0, 0].bar(x_pos + width/2, rmse_test, width, label='Prueba', color='coral', alpha=0.7)
            axes[0, 0].set_ylabel('RMSE ($)')
            axes[0, 0].set_title('RMSE: Entrenamiento vs Prueba')
            axes[0, 0].set_xticks(x_pos)
            axes[0, 0].set_xticklabels(modelos_nombres, rotation=15, ha='right')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # R² Prueba
            axes[0, 1].bar(modelos_nombres, r2_test, color=colores, alpha=0.7)
            axes[0, 1].set_ylabel('R²')
            axes[0, 1].set_title('R² en Conjunto de Prueba (Mayor es Mejor)')
            axes[0, 1].set_ylim([0, 1])
            axes[0, 1].tick_params(axis='x', rotation=15)
            axes[0, 1].grid(True, alpha=0.3)
            
            # MAE Prueba
            axes[1, 0].bar(modelos_nombres, mae_test, color=colores, alpha=0.7)
            axes[1, 0].set_ylabel('MAE ($)')
            axes[1, 0].set_title('MAE en Conjunto de Prueba (Menor es Mejor)')
            axes[1, 0].tick_params(axis='x', rotation=15)
            axes[1, 0].grid(True, alpha=0.3)
            
            # RMSE Prueba (comparación directa)
            axes[1, 1].bar(modelos_nombres, rmse_test, color=colores, alpha=0.7)
            axes[1, 1].set_ylabel('RMSE ($)')
            axes[1, 1].set_title('RMSE en Conjunto de Prueba (Menor es Mejor) 🏆')
            axes[1, 1].tick_params(axis='x', rotation=15)
            axes[1, 1].grid(True, alpha=0.3)
            
            # Marcar el mejor en el gráfico
            mejor_idx = modelos_nombres.index(mejor_modelo['Modelo'])
            axes[1, 1].annotate('🏆 MEJOR', 
                               xy=(mejor_idx, mejor_modelo['RMSE Prueba']),
                               xytext=(mejor_idx, mejor_modelo['RMSE Prueba'] + max(rmse_test) * 0.1),
                               arrowprops=dict(arrowstyle='->', color='green', lw=2),
                               fontsize=12, color='green', weight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Visualización de predicciones del mejor modelo
            st.markdown("---")
            st.subheader(f"🔍 Predicciones del Mejor Modelo: {mejor_modelo['Modelo']}")
            
            mejor_modelo_obj = joblib.load(modelos_disponibles[mejor_modelo['Modelo']])
            y_test_pred_mejor = mejor_modelo_obj.predict(X_test)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Scatter plot
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(y_test, y_test_pred_mejor, alpha=0.6, color='green')
                ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                ax.set_xlabel('Precio Real ($)')
                ax.set_ylabel('Precio Predicho ($)')
                ax.set_title(f'Predicciones - {mejor_modelo["Modelo"]} 🏆')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
            
            with col2:
                # Distribución de errores
                errores = y_test - y_test_pred_mejor
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(errores, bins=20, edgecolor='black', alpha=0.7, color='lightgreen')
                ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
                ax.set_xlabel('Error (Precio Real - Predicho)')
                ax.set_ylabel('Frecuencia')
                ax.set_title('Distribución de Errores')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
            
            # REENTRENAMIENTO
            st.markdown("---")
            st.subheader("🔄 Reentrenar y Mejorar Modelos")
            st.info("💡 Puedes reentrenar el mejor modelo con diferentes parámetros o usar Grid Search para optimizarlo")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Opción 1: Reentrenar con Parámetros Personalizados")
                modelo_a_reentrenar = st.selectbox(
                    "Selecciona modelo a reentrenar:",
                    list(modelos_disponibles.keys())
                )
                
                if modelo_a_reentrenar == "Random Forest" or "Random Forest" in modelo_a_reentrenar:
                    n_estimators = st.slider("Número de árboles", 50, 300, 100)
                    max_depth = st.slider("Profundidad máxima", 5, 30, 20)
                    min_samples_split = st.slider("Min samples split", 2, 20, 5)
                    
                    if st.button("🚀 Reentrenar con Estos Parámetros"):
                        with st.spinner("Reentrenando modelo..."):
                            modelo_nuevo = RandomForestRegressor(
                                n_estimators=n_estimators,
                                max_depth=max_depth,
                                min_samples_split=min_samples_split,
                                random_state=42
                            )
                            modelo_nuevo.fit(X_train, y_train)
                            
                            y_test_pred_nuevo = modelo_nuevo.predict(X_test)
                            rmse_nuevo = np.sqrt(mean_squared_error(y_test, y_test_pred_nuevo))
                            r2_nuevo = r2_score(y_test, y_test_pred_nuevo)
                            
                            st.success("✅ Modelo reentrenado!")
                            
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.metric("RMSE Nuevo", f"${rmse_nuevo:,.2f}")
                            with col_b:
                                st.metric("R² Nuevo", f"{r2_nuevo:.4f}")
                            
                            # Comparar con el mejor anterior
                            mejora = ((mejor_modelo['RMSE Prueba'] - rmse_nuevo) / mejor_modelo['RMSE Prueba']) * 100
                            
                            if mejora > 0:
                                st.success(f"🎉 ¡Mejora del {mejora:.2f}% sobre el mejor modelo anterior!")
                                
                                if st.button("💾 Guardar Nuevo Modelo Mejorado"):
                                    nuevo_modelo_file = models_dir / "modelo_mejorado.pkl"
                                    joblib.dump(modelo_nuevo, nuevo_modelo_file)
                                    st.success(f"✅ Modelo guardado en {nuevo_modelo_file}")
                                    st.balloons()
                            else:
                                st.warning("El nuevo modelo no es mejor que el anterior. Intenta con otros parámetros.")
            
            with col2:
                st.markdown("#### Opción 2: Grid Search (Optimización Automática)")
                st.info("⚠️ Grid Search puede tardar varios minutos")
                
                if st.button("🔍 Ejecutar Grid Search"):
                    from sklearn.model_selection import GridSearchCV
                    
                    with st.spinner("Ejecutando Grid Search (esto puede tardar)..."):
                        param_grid = {
                            'n_estimators': [50, 100, 200],
                            'max_depth': [10, 20, None],
                            'min_samples_split': [2, 5, 10]
                        }
                        
                        modelo_base = RandomForestRegressor(random_state=42)
                        grid_search = GridSearchCV(
                            modelo_base,
                            param_grid,
                            cv=5,
                            scoring='neg_mean_squared_error',
                            n_jobs=-1,
                            verbose=1
                        )
                        
                        grid_search.fit(X_train, y_train)
                        
                        st.success("✅ Grid Search completado!")
                        
                        st.markdown("**Mejores hiperparámetros encontrados:**")
                        st.json(grid_search.best_params_)
                        
                        # Evaluar modelo optimizado
                        modelo_optimizado = grid_search.best_estimator_
                        y_test_pred_opt = modelo_optimizado.predict(X_test)
                        rmse_opt = np.sqrt(mean_squared_error(y_test, y_test_pred_opt))
                        r2_opt = r2_score(y_test, y_test_pred_opt)
                        
                        col_c, col_d = st.columns(2)
                        with col_c:
                            st.metric("RMSE Optimizado", f"${rmse_opt:,.2f}")
                        with col_d:
                            st.metric("R² Optimizado", f"{r2_opt:.4f}")
                        
                        # Comparar
                        mejora_opt = ((mejor_modelo['RMSE Prueba'] - rmse_opt) / mejor_modelo['RMSE Prueba']) * 100
                        
                        if mejora_opt > 0:
                            st.success(f"🎉 ¡Mejora del {mejora_opt:.2f}% sobre el mejor modelo anterior!")
                            
                            if st.button("💾 Guardar Modelo Optimizado"):
                                modelo_opt_file = models_dir / "modelo_optimizado_gridsearch.pkl"
                                joblib.dump(modelo_optimizado, modelo_opt_file)
                                st.success(f"✅ Modelo guardado en {modelo_opt_file}")
                                st.balloons()
                        else:
                            st.info("El modelo optimizado tiene un rendimiento similar al mejor actual.")
        
        except Exception as e:
            st.error(f"❌ Error: {e}")
            import traceback
            st.code(traceback.format_exc())

# ===========================================
# PÁGINA 6: HACER PREDICCIONES
# ===========================================
elif pagina == "🔮 Hacer Predicciones":
    st.header("🔮 Hacer Predicciones")
    
    # Cargar modelos disponibles (buscar todos los modelos guardados)
    modelos_disponibles = {}
    modelos_nombres = {
        "modelo_linear.pkl": "Regresión Lineal",
        "modelo_random_forest.pkl": "Random Forest",
        "modelo_xgboost.pkl": "XGBoost",
        "modelo_gradient_boosting.pkl": "Gradient Boosting",
        "modelo_adaboost.pkl": "AdaBoost",
        "modelo_svr.pkl": "Support Vector Regression",
        "modelo_neural_network.pkl": "Neural Network",
        "modelo_ridge.pkl": "Ridge Regression",
        "modelo_lasso.pkl": "Lasso Regression",
        "modelo_elasticnet.pkl": "ElasticNet",
        "modelo_ajustado.pkl": "Random Forest Ajustado",
        "modelo_mejorado.pkl": "Modelo Mejorado",
        "modelo_optimizado_gridsearch.pkl": "Modelo Optimizado"
    }
    
    for archivo, nombre in modelos_nombres.items():
        modelo_file = models_dir / archivo
        if modelo_file.exists():
            modelos_disponibles[nombre] = modelo_file
    
    if not modelos_disponibles:
        st.warning("⚠️ No hay modelos entrenados. Ve a la sección 'Entrenar Modelos' primero.")
    else:
        st.info("💡 Ajusta los valores de la propiedad usando los controles y observa cómo cambia el precio predicho")
        
        # Inputs interactivos
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🏠 Características de la Propiedad")
            
            tamaño_m2 = st.slider("Tamaño (m²)", 50, 250, 120)
            habitaciones = st.slider("Habitaciones", 1, 6, 3)
            baños = st.slider("Baños", 1, 5, 2)
            antiguedad_años = st.slider("Antigüedad (años)", 0, 30, 10)
            ubicacion = st.selectbox("Ubicación", ["Suburbio", "Centro"])
            garaje = st.selectbox("Garaje", ["Sí", "No"])
            balcon = st.selectbox("Balcón", ["Sí", "No"])
        
        with col2:
            st.subheader("📊 Predicciones")
            
            # Preparar datos
            ubicacion_num = 1 if ubicacion == "Centro" else 0
            garaje_num = 1 if garaje == "Sí" else 0
            balcon_num = 1 if balcon == "Sí" else 0
            
            nueva_propiedad = pd.DataFrame({
                'tamaño_m2': [tamaño_m2],
                'habitaciones': [habitaciones],
                'baños': [baños],
                'antiguedad_años': [antiguedad_años],
                'ubicacion': [ubicacion_num],
                'garaje': [garaje_num],
                'balcon': [balcon_num]
            })
            
            # Seleccionar modelo
            modelo_seleccionado = st.selectbox("Modelo a usar:", list(modelos_disponibles.keys()))
            
            # Hacer predicción
            modelo = joblib.load(modelos_disponibles[modelo_seleccionado])
            precio_predicho = modelo.predict(nueva_propiedad)[0]
            
            # Mostrar resultado
            st.markdown("### 💰 Precio Predicho")
            st.markdown(f"<h1 style='text-align: center; color: #1f77b4;'>${precio_predicho:,.2f}</h1>", 
                       unsafe_allow_html=True)
            
            # Comparar con todos los modelos
            st.markdown("### 📊 Comparación con Todos los Modelos")
            comparacion_predicciones = []
            
            for nombre, archivo in modelos_disponibles.items():
                modelo_temp = joblib.load(archivo)
                pred = modelo_temp.predict(nueva_propiedad)[0]
                comparacion_predicciones.append({
                    'Modelo': nombre,
                    'Precio Predicho': f"${pred:,.2f}"
                })
            
            st.dataframe(pd.DataFrame(comparacion_predicciones), use_container_width=True)
        
        # Visualización
        st.markdown("---")
        st.subheader("📈 Visualización de la Predicción")
        
        try:
            clean_file = data_dir / "datos_limpios.csv"
            df = pd.read_csv(clean_file)
            
            # Filtrar propiedades similares
            propiedades_similares = df[
                (df['tamaño_m2'] >= tamaño_m2 - 20) & 
                (df['tamaño_m2'] <= tamaño_m2 + 20) &
                (df['habitaciones'] == habitaciones)
            ]
            
            if len(propiedades_similares) > 0:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(propiedades_similares['tamaño_m2'], 
                          propiedades_similares['precio'], 
                          alpha=0.6, label='Propiedades Similares', s=100)
                ax.scatter(tamaño_m2, precio_predicho, 
                          color='red', s=200, marker='*', 
                          label=f'Predicción: ${precio_predicho:,.0f}', zorder=5)
                ax.set_xlabel('Tamaño (m²)')
                ax.set_ylabel('Precio ($)')
                ax.set_title('Predicción vs Propiedades Similares')
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
        except:
            pass

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Curso de Python - Machine Learning Completo | 
    <a href='https://github.com' target='_blank'>GitHub</a></p>
</div>
""", unsafe_allow_html=True)

