"""Registro temporal de cambios y reporte gráfico."""
import time
from pathlib import Path
import cv2
import pandas as pd
from bokeh.plotting import figure, output_file, save
from bokeh.models import ColumnDataSource


def cerrar_intervalo(eventos, inicio, fin=None):
    if inicio is not None:
        fin = time.time() if fin is None else fin
        eventos.append({
            "inicio": inicio,
            "fin": fin,
            "segundos": round(fin - inicio, 2),
        })
    return None


def registrar(ruta_video=None, duracion_demo=None):
    camara = cv2.VideoCapture(0 if ruta_video is None else ruta_video)
    eventos = []
    inicio = None
    fondo = None
    try:
        if not camara.isOpened():
            print("Cámara no disponible. Se genera un registro demostrativo.")
            ahora = time.time()
            eventos = [
                {"inicio": ahora + 1, "fin": ahora + 4.5, "segundos": 3.5},
                {"inicio": ahora + 7, "fin": ahora + 10.2, "segundos": 3.2},
                {"inicio": ahora + 13, "fin": ahora + 17.8, "segundos": 4.8},
            ]
        else:
            while True:
                ok, frame = camara.read()
                if not ok:
                    break
                suave = cv2.GaussianBlur(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0
                )
                if fondo is None:
                    fondo = suave.copy()
                    continue
                delta = cv2.absdiff(fondo, suave)
                _, mascara = cv2.threshold(delta, 30, 255, cv2.THRESH_BINARY)
                mascara = cv2.dilate(mascara, None, iterations=2)
                contornos, _ = cv2.findContours(
                    mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                hay_cambio = any(cv2.contourArea(c) >= 1500 for c in contornos)
                if hay_cambio and inicio is None:
                    inicio = time.time()
                elif not hay_cambio and inicio is not None:
                    inicio = cerrar_intervalo(eventos, inicio)

                cv2.imshow("Registro de movimiento - Q para salir", frame)
                cv2.imshow("Mascara", mascara)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Registro detenido por KeyboardInterrupt.")
    finally:
        inicio = cerrar_intervalo(eventos, inicio)
        camara.release()
        cv2.destroyAllWindows()
        exportar(eventos)


def exportar(eventos):
    tabla = pd.DataFrame(eventos, columns=["inicio", "fin", "segundos"])
    tabla.to_csv("movimiento.csv", index=False)
    if tabla.empty:
        print("No se registraron intervalos.")
        return tabla

    origen = tabla.copy()
    origen["eje"] = pd.to_datetime(origen["inicio"], unit="s")
    origen["fin_eje"] = pd.to_datetime(origen["fin"], unit="s")
    fuente = ColumnDataSource(origen)
    grafico = figure(
        title="Intervalos reales de movimiento",
        x_axis_type="datetime",
        width=900, height=360
    )
    grafico.hbar(y=list(range(len(origen))), left="eje", right="fin_eje",
                 height=0.5, source=fuente, color="#D92D39")
    grafico.yaxis.ticker = list(range(len(origen)))
    grafico.yaxis.axis_label = "Evento"
    grafico.xaxis.axis_label = "Tiempo"
    output_file("reporte_movimiento.html", mode="inline")
    save(grafico)
    print(f"Generados movimiento.csv y reporte_movimiento.html ({len(tabla)} eventos)")
    return tabla


if __name__ == "__main__":
    registrar()
