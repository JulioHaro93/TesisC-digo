import cv2
import numpy as np
import os

input_folder = "C:/Users/Usuario/Documents/tesis/ResNet50/VAE/testbordes"
output_folder = "C:/Users/Usuario/Documents/tesis/ResNet50/VAE/testbordes"

os.makedirs(output_folder, exist_ok=True)

valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

for filename in os.listdir(input_folder):

    if not filename.lower().endswith(valid_ext):
        continue

    img_path = os.path.join(input_folder, filename)
    img = cv2.imread(img_path)

    if img is None:
        print(f"No se pudo leer {filename}")
        continue

    name, ext = os.path.splitext(filename)

    i = 1   # contador para _sf_i

    # ----- 1. Escala de grises -----
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ----- 2. Suavizado -----
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ----- 3. Borde del objeto -----
    edges = cv2.Canny(blur, 40, 120)

    # ----- 4. Morfología para cerrar -----
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_dil = cv2.dilate(edges, kernel, iterations=3)
    edges_close = cv2.morphologyEx(edges_dil, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ----- 5. Contorno más grande -----
    contours, _ = cv2.findContours(edges_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        print(f"No se encontraron contornos en {filename}")
        continue

    largest = max(contours, key=cv2.contourArea)

    # ----- 6. Máscara -----
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, -1)

    # ----- 7. Suavizado de bordes -----
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    # ----- 8. Fondo blanco -----
    # Convertir máscara a 3 canales
    mask_3c = cv2.merge([mask, mask, mask])

    # Fondo blanco
    white_bg = np.ones_like(img) * 255

    # Combinar objeto + fondo blanco
    result = img.copy()
    result = (img * (mask_3c / 255.0) + white_bg * (1 - (mask_3c / 255.0))).astype(np.uint8)

    # ----- 9. Guardar -----
    output_path = os.path.join(output_folder, f"{name}_sf_{i}{ext}")
    cv2.imwrite(output_path, result)

    print(f"Imagen sin fondo guardada: {output_path}")
