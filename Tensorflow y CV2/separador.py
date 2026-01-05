import os
import random
import shutil

# ======================
# CONFIGURACIÓN FIJA
# ======================

ORIGEN = "C:/Users/Usuario/Documents/tesis/ResNet50/entrenamiento/Leptophlebiidae"          # Carpeta con imágenes
DEST_TRAIN = "C:/Users/Usuario/Documents/tesis/ResNet50/train/Leptophlebiidae"                  # 70%
DEST_VAL   = "C:/Users/Usuario/Documents/tesis/ResNet50/validacion/Leptophlebiidae"                    # 20%
DEST_TEST  = "C:/Users/Usuario/Documents/tesis/ResNet50/test/Leptophlebiidae"                   # 10%

# ======================
# FUNCIÓN PRINCIPAL
# ======================

def dividir_imagenes():
    # Crear carpetas destino si no existen
    os.makedirs(DEST_TRAIN, exist_ok=True)
    os.makedirs(DEST_VAL, exist_ok=True)
    os.makedirs(DEST_TEST, exist_ok=True)

    # Listar imágenes válidas
    imagenes = [
        f for f in os.listdir(ORIGEN)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
    ]

    random.shuffle(imagenes)  # Mezcla aleatoria

    n = len(imagenes)
    n_train = int(n * 0.7)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val  # Para completar el 100%

    train_imgs = imagenes[:n_train]
    val_imgs = imagenes[n_train:n_train + n_val]
    test_imgs = imagenes[n_train + n_val:]

    # Copiar imágenes
    for img in train_imgs:
        shutil.copy(os.path.join(ORIGEN, img), DEST_TRAIN)

    for img in val_imgs:
        shutil.copy(os.path.join(ORIGEN, img), DEST_VAL)

    for img in test_imgs:
        shutil.copy(os.path.join(ORIGEN, img), DEST_TEST)

    # Resumen
    print("✔ Separación completa.")
    print(f"Train: {len(train_imgs)} imágenes")
    print(f"Validación: {len(val_imgs)} imágenes")
    print(f"Test: {len(test_imgs)} imágenes")


# Ejecutar
dividir_imagenes()
