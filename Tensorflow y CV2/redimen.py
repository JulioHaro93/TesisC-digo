import glob
import cv2
import os
import glob
carpetas = [
    'Path_del_dataset/Baetidae',
    'Path_del_dataset/Caenidae',
    'Path_del_dataset/Heptageniidae',
    'Path_del_dataset/Leptohyphidae',
    'Path_del_dataset/Leptophlebiidae'
    ]

anchos = []
altos = []
for carpeta in carpetas:
    rutas = glob.glob(os.path.join(carpeta, '*.jpg'))
    for ruta in rutas:
        img = cv2.imread(ruta)
        if img is not None:
            altos.append(img.shape[0])
            anchos.append(img.shape[1])

avg_altura =224
avg_ancho =224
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
                nombre_archivo = os.path.basename(ruta)
                ruta_guardado = os.path.join(carpeta_redimen, nombre_archivo)
                cv2.imwrite(ruta_guardado, img_resized)