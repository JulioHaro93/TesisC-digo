import cv2
import numpy as np
import os
from pathlib import Path

INPUT_FOLDER = "C:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptophlebiidae/" 
OUTPUT_FOLDER = "C:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptophlebiidae/"
EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
CENTER = True
SAVE_AS_PNG = False
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
def pad_image_to_square(img, center=True, pad_value=None):
    h, w = img.shape[:2]
    if h == w:
        return img
    side = max(h, w)
    channels = 1 if img.ndim == 2 else img.shape[2]
    if pad_value is None:
        if channels == 1:
            pad_value = 255
        else:
            pad_value = [255] * channels
    delta_h = side - h
    delta_w = side - w
    if center:
        top = delta_h // 2
        bottom = delta_h - top
        left = delta_w // 2
        right = delta_w - left
    else:
        top = 0
        left = 0
        bottom = delta_h
        right = delta_w
    if channels == 1:
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=int(pad_value))
    else:
        val = tuple(int(v) for v in (pad_value if isinstance(pad_value, (list, tuple, np.ndarray)) else [pad_value]*channels))
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=val)
    return padded
def process_folder(input_folder, output_folder):
    p = Path(input_folder)
    for file in p.iterdir():
        if not file.is_file():
            continue
        if file.suffix.lower() not in EXTENSIONS:
            continue
        img = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARNING] no se pudo leer {file.name}, saltando.")
            continue
        padded = pad_image_to_square(img, center=CENTER)
        if SAVE_AS_PNG:
            out_ext = '.jpg'
        else:
            out_ext = file.suffix.lower()
        out_name = file.stem + '_square' + out_ext
        out_path = Path(output_folder) / out_name
        if out_ext in ('.jpg', '.jpeg') and padded.ndim == 3 and padded.shape[2] == 4:
            alpha = padded[:, :, 3].astype(np.float32) / 255.0
            bgr = padded[:, :, :3].astype(np.float32)
            bg = np.ones_like(bgr) * 255.0
            composited = (bgr * alpha[..., None]) + (bg * (1.0 - alpha[..., None]))
            composited = np.clip(composited, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_path), composited)
        else:
            cv2.imwrite(str(out_path), padded)
        print(f"Guardado: {out_path.name}  ({padded.shape[1]}x{padded.shape[0]})")
if __name__ == "__main__":
    process_folder(INPUT_FOLDER, OUTPUT_FOLDER)
    print("Proceso terminado. Revisa:", OUTPUT_FOLDER)
