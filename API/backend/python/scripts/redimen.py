import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import glob
import sklearn as skl
from sklearn.model_selection import train_test_split
import cv2
import os

# %matplotlib inline
import glob
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

print(np.__version__)


carpetas = [
    'C:/Users/Usuario/Documents/tesis/ResNet50/Bordeadas/Baetidae', #'Baetidae':
    'C:/Users/Usuario/Documents/tesis/ResNet50/Bordeadas/Caenidae',#'Caenidae':
    'C:/Users/Usuario/Documents/tesis/ResNet50/Bordeadas/Heptageniidae',#'Heptageniidae':
    'C:/Users/Usuario/Documents/tesis/ResNet50/Bordeadas/Leptohyphidae',#'Leptohyphidae':
    'C:/Users/Usuario/Documents/tesis/ResNet50/Bordeadas/Leptophlebiidae' #:'Leptophlebiidae':
    ]

anchos = []
altos = []

for carpeta in carpetas:

    rutas = glob.glob(os.path.join(carpeta, '*.jpg'))

    for ruta in rutas:
        img = cv2.imread(ruta)
        #img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img is not None:
            altos.append(img.shape[0])
            anchos.append(img.shape[1])

avg_altura =224 #1111  #int(np.mean(altos))
avg_ancho =224 #1933 #int(np.mean(anchos))

print(f"Tamaño promedio: {avg_ancho}x{avg_altura}")

extensiones = ['*.jpg', '*.jpeg', '*.png']

for carpeta in carpetas:
    carpeta_redimen = os.path.join(carpeta,'299x299')
    print(carpeta_redimen)
    os.makedirs(carpeta_redimen, exist_ok=True)

    for ext in extensiones:
        rutas = glob.glob(os.path.join(carpeta, ext))

        for ruta in rutas:
            img = cv2.imread(ruta)
            if img is not None:
                img_resized = cv2.resize(img, (avg_ancho, avg_altura))
                #img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
                nombre_archivo = os.path.basename(ruta)
                ruta_guardado = os.path.join(carpeta_redimen, nombre_archivo)
                cv2.imwrite(ruta_guardado, img_resized)

def redimensionar_imagenes(img):
    pass