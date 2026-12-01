"""Detección de movimiento por diferencia con un fondo inicial."""
import cv2


def detectar(ruta_video=None, min_area=1500):
    camara = cv2.VideoCapture(0 if ruta_video is None else ruta_video)
    if not camara.isOpened():
        print("No se pudo abrir la cámara o el video.")
        return
    fondo = None
    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                break
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            suave = cv2.GaussianBlur(gris, (21, 21), 0)
            if fondo is None:
                fondo = suave.copy()
                continue
            delta = cv2.absdiff(fondo, suave)
            _, mascara = cv2.threshold(delta, 30, 255, cv2.THRESH_BINARY)
            mascara = cv2.dilate(mascara, None, iterations=2)
            contornos, _ = cv2.findContours(
                mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contorno in contornos:
                if cv2.contourArea(contorno) < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contorno)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.imshow("Movimiento original", frame)
            cv2.imshow("Mascara binaria", mascara)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Captura detenida por el usuario.")
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detectar()
