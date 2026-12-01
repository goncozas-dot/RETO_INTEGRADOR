"""Captura de video desde webcam o video local."""
import cv2


def capturar(ruta_video=None):
    camara = cv2.VideoCapture(0 if ruta_video is None else ruta_video)
    if not camara.isOpened():
        print("No se pudo abrir la cámara o el video.")
        return
    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                break
            cv2.imshow("Camara - presione Q para salir", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    capturar()
