# 🌐 API REST - Guía de Uso

## 🚀 Iniciar la API

```bash
python api.py
```

La API estará disponible en: `http://localhost:8000`

## 📚 Documentación Interactiva

Una vez que la API esté corriendo, puedes acceder a:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🔌 Endpoints Disponibles

### 1. GET `/`
Información general de la API

```bash
curl http://localhost:8000/
```

### 2. GET `/health`
Verificar estado de la API

```bash
curl http://localhost:8000/health
```

### 3. GET `/models`
Listar modelos disponibles

```bash
curl http://localhost:8000/models
```

### 4. POST `/predict`
Hacer una predicción (usa el mejor modelo disponible)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "tamaño_m2": 120,
    "habitaciones": 3,
    "baños": 2,
    "antiguedad_años": 10,
    "ubicacion": "suburbio",
    "garaje": "si",
    "balcon": "si"
  }'
```

### 5. POST `/predict/{modelo}`
Hacer predicción con modelo específico

```bash
curl -X POST "http://localhost:8000/predict/random_forest" \
  -H "Content-Type: application/json" \
  -d '{
    "tamaño_m2": 120,
    "habitaciones": 3,
    "baños": 2,
    "antiguedad_años": 10,
    "ubicacion": "suburbio",
    "garaje": "si",
    "balcon": "si"
  }'
```

### 6. GET `/stats`
Obtener estadísticas de los modelos

```bash
curl http://localhost:8000/stats
```

## 🧪 Probar la API

Ejecuta el script de pruebas:

```bash
python test_api.py
```

## 💻 Ejemplo en Python

```python
import requests

# Hacer una predicción
propiedad = {
    "tamaño_m2": 120,
    "habitaciones": 3,
    "baños": 2,
    "antiguedad_años": 10,
    "ubicacion": "suburbio",
    "garaje": "si",
    "balcon": "si"
}

response = requests.post("http://localhost:8000/predict", json=propiedad)
resultado = response.json()

print(f"Precio predicho: ${resultado['precio_predicho']:,.2f}")
print(f"Modelo usado: {resultado['modelo_usado']}")
```

## 📱 Ejemplo en JavaScript

```javascript
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    tamaño_m2: 120,
    habitaciones: 3,
    baños: 2,
    antiguedad_años: 10,
    ubicacion: "suburbio",
    garaje: "si",
    balcon: "si"
  })
})
.then(response => response.json())
.then(data => {
  console.log('Precio predicho:', data.precio_predicho);
  console.log('Modelo usado:', data.modelo_usado);
});
```

## 🔧 Integración con Streamlit

Puedes integrar la API en tu app de Streamlit:

```python
import requests

def predecir_via_api(propiedad):
    response = requests.post("http://localhost:8000/predict", json=propiedad)
    return response.json()
```

## 🚀 Despliegue

Para desplegar la API en producción:

1. **Heroku**: Agrega `Procfile` con `web: uvicorn api:app --host 0.0.0.0 --port $PORT`
2. **Docker**: Crea un Dockerfile
3. **Cloud**: AWS, Google Cloud, Azure

## 📝 Notas

- Asegúrate de tener los modelos entrenados antes de usar la API
- La API carga los modelos al iniciar
- Para recargar modelos, reinicia la API

