import cv2
import numpy as np
import os

# Parámetros
input_folder = "C:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptohyphidae/BDWEB/grey"        # Carpeta con imágenes originales
output_folder = "C:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptohyphidae/BDWEB/rectificados"   # Carpeta para guardar imágenes corregidas

# Crear carpeta de salida si no existe
os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if not file.lower().endswith(".jpg"):
        continue

    path = os.path.join(input_folder, file)
    img = cv2.imread(path)
    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Umbral binario inverso con Otsu
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Encontrar contornos
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        continue

    # Tomar el contorno más grande (objeto principal)
    cnt = max(contours, key=cv2.contourArea)

    # Rectángulo mínimo que encierra el objeto
    rect = cv2.minAreaRect(cnt)  # (centro, (ancho, alto), ángulo)
    (cx, cy), (w, h), angle = rect

    # Ajustar ángulo para que quede vertical
    if w < h:
        angle = angle + 90

    # Matriz de rotación alrededor del centro de la imagen
    M = cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), angle, 1.0)
    rotated = cv2.warpAffine(
        img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC
    )

    # Guardar imagen enderezada
    out_path = os.path.join(output_folder, file)
    cv2.imwrite(out_path, rotated)

print("Todas las imágenes fueron corregidas y guardadas en la carpeta:", output_folder)