#!/usr/bin/env python
# coding: utf-8

import os
import tensorflow as tf
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import cv2
import matplotlib.pyplot as plt

clases_names ={0: 'Baetidae',
               1: 'Caenidae',
               2: 'Heptageniidae',
               3: 'Leptophlebiidae',
               4: 'Leptohyphidae'}

def preprocesar_img(path):
    print("Shape de la imagen antes de preprocesar:", cv2.imread(path).shape)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32)
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=-1)
    img = img / 255.0
    return img

def grad_cam(model, img_array, class_index, conv_layer_name="conv5_block3_out"):

    conv_layer = model.get_layer(conv_layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8

    return heatmap
def overlay_heatmap(img_path, heatmap, alpha=0.4):
    # Cargar imagen original y convertir a escala de grises (3 canales)
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)  # Convertir gris a RGB (3 canales)
    
    # Redimensionar heatmap
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Normalizar heatmap
    heatmap = np.uint8(255 * heatmap)
    
    # Aplicar mapa de colores
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Superponer
    superimposed_img = cv2.addWeighted(heatmap_colored, alpha, img, 1 - alpha, 0)
    
    return superimposed_img

def grad_cam_main(img_path, model_path):
    model = tf.keras.models.load_model(model_path)
    
    # Asegurar que el modelo esté construido correctamente
    if not model.built:
        model.build(input_shape=(None, 224, 224, 3))
    
    # Probar con una entrada de las dimensiones correctas
    try:
        _ = model(np.zeros((1, 224, 224, 3), dtype=np.float32))
    except Exception as e:
        print("Advertencia:", e)
    
    img_array = preprocesar_img(img_path)
    
    # Verificar dimensiones
    print(f"Dimensiones de entrada al modelo: {img_array.shape}")
    
    preds = model.predict(img_array)
    print("Predicciones:", preds)
    class_index = np.argmax(preds[0])
    print(f"Clase predicha: {class_index}")

    heatmap = grad_cam(model, img_array, class_index)
    superimposed_img = overlay_heatmap(img_path, heatmap)

    # Crear carpeta segura para guardar la imagen generada
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "grad_cam_result.jpg")

    # Guardar resultado
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    img_original = cv2.imread(img_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    plt.imshow(img_original)
    plt.title('Imagen Original')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap='jet')
    plt.title('Heatmap')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(superimposed_img)
    plt.title(f'Grad-CAM (Familia: {clases_names[class_index]})')
    plt.suptitle(f'Predicción: {clases_names[class_index]} ({preds[0][class_index]:.4f})', fontsize=16)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print("Grad-CAM guardado en:", output_path)
    print("Clase predicha:", clases_names[class_index])
    print("Índice de clase:", class_index)

    # Devolver también la ruta del archivo para Flask
    return superimposed_img, class_index, preds[class_index], output_path


"""

def grad_cam_main(img_path, model_path):
    model = tf.keras.models.load_model(model_path)
    
    # Asegurar que el modelo esté construido correctamente
    if not model.built:
        model.build(input_shape=(None, 224, 224, 3))
    
    # Probar con una entrada de las dimensiones correctas
    try:
        _ = model(np.zeros(( 224, 224, 3), dtype=np.float32))
    except Exception as e:
        print("Advertencia:", e)
    
    img_array = preprocesar_img(img_path)
    
    # Verificar dimensiones
    print(f"Dimensiones de entrada al modelo: {img_array.shape}")
    
    preds = model.predict(img_array)
    print("Predicciones:", preds)
    class_index = np.argmax(preds[0])
    print(f"Clase predicha: {class_index}")

    heatmap = grad_cam(model, img_array, class_index)
    superimposed_img = overlay_heatmap(img_path, heatmap)

    # Mostrar resultado
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    img_original = cv2.imread(img_path)
    img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
    plt.imshow(img_original)
    plt.title('Imagen Original')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap='jet')
    plt.title('Heatmap')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed_img)
    plt.title(f'Grad-CAM (Familia: {clases_names[class_index]})')
    plt.suptitle(f'Predicción: Clase {clases_names[class_index]} con probabilidad {preds[0][class_index]:.4f}', fontsize=16)
    plt.axis('off')
    
    plt.tight_layout()
    #plt.show()
    plt.savefig("grad_cam_result.jpg")
    print("Grad-CAM generado correctamente.",preds[class_index])
    print("Clase predicha:", clases_names[class_index])
    print("Índice de clase:", class_index)
    return superimposed_img, class_index, preds[class_index]

"""