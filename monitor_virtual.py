"""Panel OpenCV con sensor virtual y inferencia TensorFlow Lite."""
import random
import cv2
import numpy as np
from temperatura import cargar_tflite, predecir


def ejecutar():
    try:
        interprete, entrada, salida = cargar_tflite()
    except Exception as exc:
        print(f"No se encontró modelo válido: {exc}")
        print("Ejecute la opción 7 del menú para entrenarlo.")
        return

    temperatura = 23.0
    humedad = 50
    modo_automatico = True
    while True:
        if modo_automatico:
            temperatura = max(10, min(40, temperatura + random.uniform(-0.25, 0.25)))
            humedad = int(max(20, min(90, humedad + random.randint(-1, 1))))
        clase, probabilidad = predecir(interprete, entrada, salida, temperatura)
        es_alerta = clase == 1
        panel = np.zeros((480, 760, 3), dtype=np.uint8)
        panel[:] = (57, 35, 165) if es_alerta else (66, 125, 32)
        cv2.putText(panel, "SENATI | SENSOR VIRTUAL", (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(panel, f"{temperatura:.1f} C", (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.9, (255, 255, 255), 4)
        estado = "ALERTA - LED ON" if es_alerta else "NORMAL - LED OFF"
        cv2.putText(panel, estado, (30, 205),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(panel, f"Probabilidad alerta: {probabilidad:.3f}", (30, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(panel, f"Humedad simulada: {humedad}%", (30, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        modo = "AUTOMATICO" if modo_automatico else "MANUAL"
        cv2.putText(panel, f"Modo: {modo}", (30, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(panel, "W/S temperatura  A modo  G evidencia  Q salir",
                    (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.rectangle(panel, (650, 120), (700, 170),
                      (0, 0, 255) if es_alerta else (100, 100, 100), -1)

        cv2.imshow("Monitor inteligente virtual", panel)
        tecla = cv2.waitKey(80) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("w"):
            temperatura = min(40, temperatura + 0.5)
            modo_automatico = False
        if tecla == ord("s"):
            temperatura = max(10, temperatura - 0.5)
            modo_automatico = False
        if tecla == ord("a"):
            modo_automatico = not modo_automatico
        if tecla == ord("g"):
            nombre = "evidencias/monitor_normal.jpg" if not es_alerta else "evidencias/monitor_alerta.jpg"
            cv2.imwrite(nombre, panel)
            print(f"Evidencia guardada: {nombre}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ejecutar()
