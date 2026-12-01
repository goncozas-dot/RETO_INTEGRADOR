"""Menú principal del proyecto integrador."""
from pathlib import Path
import cv2

from rostros import procesar_imagen, detectar_rostros
from camara import capturar
from camara_rostros import capturar_con_rostros
from movimiento import detectar
from registro_movimiento import registrar
from temperatura import entrenar_semilla
from monitor_virtual import ejecutar


def main():
    Path("evidencias").mkdir(exist_ok=True)
    while True:
        print("""
===== RETO INTEGRADOR SENATI =====
1. Procesar imagen
2. Detectar rostros en fotografia
3. Capturar video
4. Detectar rostros en vivo
5. Detectar movimiento
6. Registrar eventos y generar reporte
7. Entrenar y convertir modelo
8. Monitor inteligente virtual
0. Salir
""")
        opcion = input("Seleccione una opcion: ").strip()
        try:
            if opcion == "1":
                procesar_imagen()
            elif opcion == "2":
                detectar_rostros()
            elif opcion == "3":
                capturar()
            elif opcion == "4":
                capturar_con_rostros()
            elif opcion == "5":
                detectar()
            elif opcion == "6":
                registrar()
            elif opcion == "7":
                _, _, exactitud, tamanio = entrenar_semilla()
                print(f"Exactitud en evaluacion: {exactitud:.4%}")
                print(f"Modelo TFLite: modelo.tflite ({tamanio} bytes)")
            elif opcion == "8":
                ejecutar()
            elif opcion == "0":
                cv2.destroyAllWindows()
                print("Programa finalizado.")
                break
            else:
                print("Opcion no valida.")
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
