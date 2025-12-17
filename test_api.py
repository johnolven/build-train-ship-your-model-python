"""
Script de prueba para la API REST
Ejemplos de cómo usar la API
"""

import requests
import json

# URL base de la API
BASE_URL = "http://localhost:8000"

def test_health():
    """Probar endpoint de health check"""
    print("🔍 Probando health check...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_list_models():
    """Listar modelos disponibles"""
    print("📋 Listando modelos disponibles...")
    response = requests.get(f"{BASE_URL}/models")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_predict():
    """Hacer una predicción"""
    print("🔮 Haciendo predicción...")
    
    propiedad = {
        "tamaño_m2": 120,
        "habitaciones": 3,
        "baños": 2,
        "antiguedad_años": 10,
        "ubicacion": "suburbio",
        "garaje": "si",
        "balcon": "si"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=propiedad)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_predict_specific_model():
    """Hacer predicción con modelo específico"""
    print("🎯 Haciendo predicción con modelo específico (random_forest)...")
    
    propiedad = {
        "tamaño_m2": 150,
        "habitaciones": 4,
        "baños": 3,
        "antiguedad_años": 5,
        "ubicacion": "centro",
        "garaje": "si",
        "balcon": "si"
    }
    
    response = requests.post(f"{BASE_URL}/predict/random_forest", json=propiedad)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_stats():
    """Obtener estadísticas"""
    print("📊 Obteniendo estadísticas...")
    response = requests.get(f"{BASE_URL}/stats")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

if __name__ == "__main__":
    print("=" * 60)
    print("PRUEBAS DE LA API REST")
    print("=" * 60)
    print()
    print("⚠️  Asegúrate de que la API esté corriendo:")
    print("   python api.py")
    print()
    
    try:
        test_health()
        test_list_models()
        test_predict()
        test_predict_specific_model()
        test_stats()
        
        print("=" * 60)
        print("✅ TODAS LAS PRUEBAS COMPLETADAS")
        print("=" * 60)
        print()
        print("💡 También puedes probar la API en el navegador:")
        print(f"   - Documentación: {BASE_URL}/docs")
        print(f"   - Health check: {BASE_URL}/health")
        print(f"   - Modelos: {BASE_URL}/models")
        
    except requests.exceptions.ConnectionError:
        print("❌ Error: No se pudo conectar a la API")
        print("   Asegúrate de que la API esté corriendo en http://localhost:8000")
        print("   Ejecuta: python api.py")

