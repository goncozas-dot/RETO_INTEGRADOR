"""Entrenamiento y conversión del modelo de alerta térmica."""
from pathlib import Path
import numpy as np
import tensorflow as tf


def entrenar_semilla(semilla=42):
    np.random.seed(semilla)
    tf.random.set_seed(semilla)
    x = np.random.uniform(10, 40, 1000).astype("float32")
    y = (x > 25).astype("float32")
    x_ent, x_eval = x[:800], x[800:]
    y_ent, y_eval = y[:800], y[800:]

    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    historia = modelo.fit(
        x_ent, y_ent, epochs=30, batch_size=32,
        validation_split=0.2, verbose=0
    )
    modelo.save("modelo.keras")

    converter = tf.lite.TFLiteConverter.from_keras_model(modelo)
    contenido = converter.convert()
    Path("modelo.tflite").write_bytes(contenido)

    perdida, exactitud = modelo.evaluate(x_eval, y_eval, verbose=0)
    return modelo, historia, exactitud, len(contenido)


def cargar_tflite(ruta="modelo.tflite"):
    interprete = tf.lite.Interpreter(model_path=ruta)
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    return interprete, entrada, salida


def predecir(interprete, entrada, salida, temperatura):
    interprete.set_tensor(entrada["index"], np.array([[temperatura]], dtype=np.float32))
    interprete.invoke()
    probabilidad = float(interprete.get_tensor(salida["index"])[0][0])
    clase = int(probabilidad >= 0.5)
    return clase, probabilidad


if __name__ == "__main__":
    _, _, exactitud, tamanio = entrenar_semilla()
    print(f"Exactitud del Keras sobre 200 datos: {exactitud:.4f}")
    print(f"Tamaño modelo TFLite: {tamanio} bytes")
