import cv2
import os
import glob
import matplotlib.pyplot as plt
import numpy as np

ruta = 'C:/Users/Usuario/Documents/tesis/cuadrados/Heptageniidae/6.jpg'  # Cambia esto a la ruta de tu carpeta
img = cv2.imread(ruta)

print(img.shape)
