import sys
import tensorflow as tf
from contextlib import redirect_stdout

def save_model_summary(model, filename="model_Bordedas.txt"):
    with open(filename, "w") as f:
        with redirect_stdout(f):
            model.summary()

if __name__ == "__main__":
    # Carga tu modelo
    model_path = "./inceptionv3_c5_bordes.h5"
    model = tf.keras.models.load_model(model_path)

    # Guardar summary en archivo
    save_model_summary(model, "arquitectura_Bordeadas.txt")
    print("Summary guardado en 'arquitectura_Bordeadas.txt'")
