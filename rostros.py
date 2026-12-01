"""Procesamiento de imagen y detección de rostros."""
from pathlib import Path
import cv2


def procesar_imagen(ruta="che.jpg"):
    ruta = Path(ruta)
    img = cv2.imread(str(ruta))
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta}")

    alto, ancho = img.shape[:2]
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    nuevo_alto = max(1, round(alto * 480 / ancho))
    reducida = cv2.resize(gris, (480, nuevo_alto))
    cv2.imwrite("foto_gris.jpg", reducida)
    cv2.imshow("Imagen original", img)
    cv2.imshow("Escala de grises - 480 px", reducida)
    print(
        "Las imagenes estan abiertas. Haz clic en una ventana y "
        "presiona una tecla para volver al menu."
    )
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"Dimensiones originales: {ancho} x {alto}")
    print("Archivo generado: foto_gris.jpg")
    return img, reducida


def detectar_rostros(ruta="foto.jpg"):
    img = cv2.imread(ruta)
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar {ruta}")
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    rostros = detector.detectMultiScale(gris, 1.1, 5)
    for x, y, w, h in rostros:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(
        img, f"Rostros: {len(rostros)}", (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
    )
    cv2.imwrite("evidencias/rostros_detectados.jpg", img)
    cv2.imshow("Rostros detectados", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"Rostros detectados en la fotografia: {len(rostros)}")


if __name__ == "__main__":
    procesar_imagen()
    detectar_rostros()
