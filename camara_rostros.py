"""Detección facial en vivo."""
import cv2


def capturar_con_rostros(ruta_video=None):
    camara = cv2.VideoCapture(0 if ruta_video is None else ruta_video)
    if not camara.isOpened():
        print("No se pudo abrir la cámara o el video.")
        return
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                break
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = detector.detectMultiScale(gris, 1.1, 5)
            for x, y, w, h in rostros:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(frame, f"Rostros: {len(rostros)}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Deteccion facial en vivo - Q para salir", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    capturar_con_rostros()
