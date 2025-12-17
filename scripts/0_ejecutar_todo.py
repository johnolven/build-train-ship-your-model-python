"""
Script Principal: Ejecuta todo el flujo completo del proyecto
Este script ejecuta todos los pasos en secuencia: limpieza, entrenamiento, evaluación y ajuste.
"""

import subprocess
import sys
from pathlib import Path

def ejecutar_script(script_path):
    """Ejecuta un script de Python y muestra su salida."""
    print("\n" + "=" * 70)
    print(f"EJECUTANDO: {script_path.name}")
    print("=" * 70 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False
        )
        print(f"\n✓ {script_path.name} completado exitosamente")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error al ejecutar {script_path.name}")
        return False
    except Exception as e:
        print(f"\n✗ Error inesperado: {e}")
        return False

def main():
    """Función principal que ejecuta todos los scripts en orden."""
    base_dir = Path(__file__).parent
    scripts_dir = base_dir
    
    scripts = [
        scripts_dir / "1_limpieza_datos.py",
        scripts_dir / "2_entrenar_modelo.py",
        scripts_dir / "3_evaluar_resultados.py",
        scripts_dir / "4_ajustar_reentrenar.py"
    ]
    
    print("\n" + "=" * 70)
    print("CURSO DE PYTHON - MACHINE LEARNING COMPLETO")
    print("Ejecutando flujo completo del proyecto")
    print("=" * 70)
    
    resultados = []
    
    for script in scripts:
        if not script.exists():
            print(f"\n⚠ Advertencia: {script.name} no encontrado, saltando...")
            resultados.append(False)
            continue
        
        exito = ejecutar_script(script)
        resultados.append(exito)
        
        if not exito:
            print(f"\n⚠ Error en {script.name}. ¿Deseas continuar con los siguientes scripts?")
            respuesta = input("Continuar? (s/n): ").lower()
            if respuesta != 's':
                print("\nEjecución interrumpida por el usuario.")
                break
    
    # Resumen final
    print("\n" + "=" * 70)
    print("RESUMEN DE EJECUCIÓN")
    print("=" * 70)
    
    nombres_scripts = [s.name for s in scripts]
    for i, (script, exito) in enumerate(zip(nombres_scripts, resultados)):
        estado = "✓ COMPLETADO" if exito else "✗ ERROR"
        print(f"{i+1}. {script}: {estado}")
    
    todos_exitosos = all(resultados)
    
    if todos_exitosos:
        print("\n" + "=" * 70)
        print("🎉 ¡TODOS LOS PASOS COMPLETADOS EXITOSAMENTE!")
        print("=" * 70)
        print("\nPuedes revisar los resultados en:")
        print("  - Datos limpios: data/datos_limpios.csv")
        print("  - Modelos: models/*.pkl")
        print("  - Métricas: models/metricas_*.json")
        print("  - Gráficos: models/evaluacion_*.png")
    else:
        print("\n" + "=" * 70)
        print("⚠ ALGUNOS PASOS TUVIERON ERRORES")
        print("=" * 70)
        print("\nRevisa los mensajes de error arriba para más detalles.")

if __name__ == "__main__":
    main()

