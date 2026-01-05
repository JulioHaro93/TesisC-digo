import cv2
import os

# Ruta de entrada y salida
input_folder = "C:/Users/Usuario/Documents/tesis/ResNet50/VAE/testbordes"
output_folder = "C:/Users/Usuario/Documents/tesis/ResNet50/VAE/testbordes"

# Crear carpeta de salida si no existe
os.makedirs(output_folder, exist_ok=True)

# Extensiones válidas
valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

for filename in os.listdir(input_folder):

    if not filename.lower().endswith(valid_ext):
        continue

    # Cargar imagen
    img_path = os.path.join(input_folder, filename)
    img = cv2.imread(img_path)

    if img is None:
        print(f"No se pudo leer {filename}")
        continue

    # Separar nombre y extensión
    name, ext = os.path.splitext(filename)

    # Reiniciar la variable auxiliar i
    i = 1

    # ----- Transformaciones -----

    # 1. Rotada 90°
    rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), rot90)
    i += 1

    # 2. Rotada 180°
    rot180 = cv2.rotate(img, cv2.ROTATE_180)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), rot180)
    i += 1

    # 3. Rotada 270°
    rot270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), rot270)
    i += 1

    # 4. Imagen espejo
    mirror = cv2.flip(img, 1)  # 1 = espejo horizontal
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), mirror)
    i += 1

    # 5. Espejo rotado 90°
    mirror90 = cv2.rotate(mirror, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), mirror90)
    i += 1

    # 6. Espejo rotado 180°
    mirror180 = cv2.rotate(mirror, cv2.ROTATE_180)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), mirror180)
    i += 1

    # 7. Espejo rotado 270°
    mirror270 = cv2.rotate(mirror, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(os.path.join(output_folder, f"{name}_{i}{ext}"), mirror270)
    i += 1

    # 8. Imagen original (por si quieres incluirla como parte del dataset aumentado)
    cv2.imwrite(os.path.join(output_folder, f"{name}_caen{i}{ext}"), img)

    print(f"Procesada: {filename} → 8 imágenes generadas.")
