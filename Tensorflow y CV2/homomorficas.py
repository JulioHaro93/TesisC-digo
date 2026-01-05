import os
import cv2
import numpy as np
from tqdm import tqdm

def homomorphic_filter_rgb(img_rgb, gammaL=0.6, gammaH=2.0, c=1.0, D0=40):
    """Aplica un filtro homomórfico a una imagen RGB."""
    img_ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(img_ycrcb)
    Y = Y.astype(np.float32) / 255.0

    # Logaritmo
    Y_log = np.log1p(Y)

    # FFT
    Y_fft = np.fft.fft2(Y_log)
    Y_fft_shift = np.fft.fftshift(Y_fft)

    # Filtro pasa-altos homomórfico
    rows, cols = Y.shape
    u = np.arange(rows)
    v = np.arange(cols)
    u, v = np.meshgrid(u - rows/2, v - cols/2, indexing='ij')
    D = np.sqrt(u**2 + v**2)
    H = (gammaH - gammaL) * (1 - np.exp(-c * (D**2 / (D0**2)))) + gammaL

    # Aplicar filtro
    Y_fft_filtered = H * Y_fft_shift

    # IFFT
    Y_ifft = np.fft.ifftshift(Y_fft_filtered)
    Y_filtered = np.real(np.fft.ifft2(Y_ifft))

    # Exponencial inversa
    Y_exp = np.expm1(Y_filtered)
    Y_exp = np.clip(Y_exp, 0, 1)

    # Reconstrucción
    Y_out = (Y_exp * 255).astype(np.uint8)
    img_ycrcb = cv2.merge((Y_out, Cr, Cb))
    img_out = cv2.cvtColor(img_ycrcb, cv2.COLOR_YCrCb2BGR)
    return img_out

def enhance_dataset(base_dir, overwrite=False):
    """
    Aplica el filtrado homomórfico a todas las imágenes del dataset,
    variando los parámetros para simular distintas condiciones de iluminación.
    
    Para oscurecer imágenes:
    parameter_sets = [
        (0.5, 1.8, 1.0, 30),
        (0.6, 2.0, 1.0, 40),
        (0.7, 2.2, 1.0, 50),
        (0.6, 2.0, 1.5, 60)
    ]
    """
    # para aclarar imágenes:
    parameter_sets = [
        (1.2, 2.2, 1.0, 30),
        (1.3, 2.5, 1.2, 40),
        (1.4, 2.8, 1.5, 50),
        (1.1, 1.8, 1.0, 25)
    ]

    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    for root, dirs, files in os.walk(base_dir):
        for fname in tqdm(files, desc=f"Procesando {os.path.basename(root)}", unit="img"):
            if fname.lower().endswith(valid_ext):
                path = os.path.join(root, fname)
                img = cv2.imread(path)
                if img is None:
                    continue

                for gammaL, gammaH, c, D0 in parameter_sets:
                    suffix = f"_hl{gammaL:.1f}_hh{gammaH:.1f}_d{int(D0)}"
                    out_path = os.path.join(root, os.path.splitext(fname)[0] + suffix + ".jpg")
                    
                    # Saltar si ya existe
                    if not overwrite and os.path.exists(out_path):
                        continue

                    try:
                        img_filtered = homomorphic_filter_rgb(img, gammaL, gammaH, c, D0)
                        cv2.imwrite(out_path, img_filtered)
                    except Exception as e:
                        print(f"Error procesando {fname}: {e}")


if __name__ == "__main__":
    base_dir = "C:/Users/Usuario/Documents/tesis/ResNet50/VAE/testbordes"
    enhance_dataset(base_dir)
