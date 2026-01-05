#!/usr/bin/env python
# coding: utf-8

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import glob
import sklearn as skl
from sklearn.model_selection import train_test_split
import cv2
import os
import random
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from datetime import datetime
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,  classification_report, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

from stopValAccuracy import StopValAccuracy

#### Para ResNet

from tensorflow.keras.applications.resnet import preprocess_input, ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

X = []
y = []


class StopValAccuracy(tf.keras.callbacks.Callback):
    def __init__(self, threshold=0.9):
        super().__init__()
        self.threshold = threshold
        self.stopped_early = False
        self.best_weights = None
        self.best_val_acc = 0.0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Buscar una métrica que empiece con "val_" y contenga "acc"
        val_acc_key = next((k for k in logs.keys() if "val_" in k and "acc" in k), None)

        if not val_acc_key:
            print(f"No se encontró val_accuracy en logs. Claves: {list(logs.keys())}")
            return

        val_acc = logs[val_acc_key]

        print(f"Epoch {epoch+1}: {val_acc_key} = {val_acc:.4f}")

        # Guardar los mejores pesos
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_weights = self.model.get_weights()

        # Detener si supera el umbral
        if val_acc >= self.threshold:
            print(f"Entrenamiento detenido: {val_acc_key} ({val_acc:.4f}) ≥ {self.threshold}")
            self.model.stop_training = True
            self.stopped_early = True

            # Restaurar los mejores pesos
            if self.best_weights is not None:
                print("Restaurando los mejores pesos del modelo.")
                self.model.set_weights(self.best_weights)

    def get_status(self):
        return self.stopped_early

def bdRecolector_5c():

    """"
    dbRecolerctor_5c sirve para poder mandar llamar los archivos dede las rutas en el sistema de archivos local
    la función toma del diccionario paths las etiquetas y los archivos, están separados por carpetas
    también genera un adecuado etiquetado iniciando de 0 a 1 cada vez que cambia de ruta de archivos
    @return X es el conjunto de datos etiquetados para el entrenamiento
    @return y es el conjunto de datos target

    """
    img_size = (224, 224)
    paths = {
    'Baetidae': 'C:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Baetidae/BDWEB/*.jpg', #'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Beatidae/redimenInc/*.jpg', #c:\Users\Julio\Documents\tesis\Tesis-BD\Ephemeroptera\Beatidae\recdirect
    'Caenidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Caenidae/BDWEB/*.jpg',
    'Heptageniidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Heptageniidae/BDWEB/*.jpg',
    'Leptohyphidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptohyphidae/BDWEB/*.jpg',
    'Leptophlebiidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptophlebiidae/BDWEB/*.jpg'
    }


    label_map = {}
    label_counter = 0
    max_per_class = 1000
    target_size = (299, 299)
    X, y =[],[]
    for label, path in paths.items():
        archivos = glob.glob(path)
        print(f"{label}: {len(archivos)} archivos encontrados")

        if len(archivos) > max_per_class:
            archivos = random.sample(archivos, max_per_class)

        if label not in label_map:
            label_map[label] = label_counter
            label_counter += 1

        for archivo in archivos:
            img = cv2.imread(archivo)  # Lee la imagen como Escala de Grises
            #print(img.shape)
            #img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)  # Convertir a escala de grises
            if img is None:
                print(f"No se pudo leer {archivo}")
                continue
            #img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convertir a escala de grises
            img = cv2.resize(img, target_size)
            X.append(img)
            y.append(label_map[label])
    X = np.array(X, dtype=np.uint8)
    y = np.array(y)

    return X, y

def bdrecolector_2by2(labelcillo):
    """
    La función bdrecolector_2by2 me genera un dataset de dos clases, la idea es que al recibir el labelcillo genere una base de datos para esa clase
    y que el resto de archivos 
    @param labelcillo: labelcillo es la clase en turno para la que se va a entrenar la red comparándola con el resto, ésta debe coincidir con cada
    uno de los índices de paths
    @return X es el conjunto de datos etiquetados para el entrenamiento
    @return y es el conjunto de datos target
    """
    paths = {
    'Baetidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Baetidae/recpadding/*.jpg', #c:\Users\Julio\Documents\tesis\Tesis-BD\Ephemeroptera\Beatidae\recdirect
    'Caenidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Caenidae/recpadding/*.jpg',
    'Heptageniidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Heptageniidae/recpadding/*.jpg',
    'Leptohyphidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptohyphidae/recpadding/*.jpg',
    'Leptophlebiidae':'c:/Users/Usuario/Documents/tesis/Tesis-BD/Ephemeroptera/Leptophlebiidae/recpadding/*.jpg'
    }

    X, y = [], []
    max_per_class = 500
    target_size = (224, 224)

    # 1. Recolectar imágenes de la clase objetivo
    if labelcillo not in paths:
        raise ValueError(f"'{labelcillo}' no es una etiqueta válida.")

    archivos_pos = glob.glob(paths[labelcillo])
    print(f"{labelcillo}: {len(archivos_pos)} archivos encontrados")

    if len(archivos_pos) > max_per_class:
        archivos_pos = random.sample(archivos_pos, max_per_class)

    for archivo in archivos_pos:
        img = cv2.imread(archivo)
        if img is None:
            print(f"⚠️ No se pudo leer {archivo}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        X.append(img)
        y.append(1)  # Etiqueta para labelcillo

    # 2. Recolectar imágenes del resto de clases
    otros_archivos = []
    for label, path in paths.items():
        if label == labelcillo:
            continue
        archivos = glob.glob(path)
        otros_archivos.extend(archivos)

    print(f"Otras clases: {len(otros_archivos)} archivos encontrados (sin {labelcillo})")
    if len(otros_archivos) > max_per_class:
        otros_archivos = random.sample(otros_archivos, max_per_class)

    for archivo in otros_archivos:
        img = cv2.imread(archivo)
        if img is None:
            print(f"⚠️ No se pudo leer {archivo}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        X.append(img)
        y.append(0)  # Etiqueta para otras clases

    X = np.array(X, dtype=np.uint8)
    y = np.array(y)

    print(f"Forma final de X: {X.shape}")
    print(f"Forma final de y: {y.shape}")
    print(f"Clase positiva: '{labelcillo}' (etiqueta = 1), otras = 0")
    return X, y


def model_basic(X, y, nombrecillo): 
    """
    Esta función es para poder entrenar una red neuronal ResNet desde cero hasta el número final de épocas, se agrega earlystopping
    y regresar a los mejores pesos
    @params X 

    """
    try:
        print(tf.config.list_physical_devices('GPU'))
        tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)
        print("Se está utilizando la gpu para el entrenamiento")
    except:
        print("No hay gpu disponible, se procede a correr en cpu")
    print("Corriendo entrenamiento de red neuronal desde 0 para la familia {} y el resto de familias".format(nombrecillo))
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=4,
        verbose=0,
        mode="auto",
        baseline=None,
        restore_best_weights=True,
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=53)
    base_model = tf.keras.applications.resnet.ResNet50(include_top=False, weights=None, input_shape=(224,224,3))
    base_model.summary()
    model = Sequential()
    regularizer = tf.keras.regularizers.l2(0.001)
    model.add(base_model)
    model.add(Flatten())
    model.add(tf.keras.layers.Dense(units=128, activation='relu'))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Dense(units=60, activation='relu', kernel_regularizer= regularizer))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(units = 1, activation='sigmoid'))
    #model.summary()
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    history = model.fit(X_train, y_train, epochs= 20, batch_size=32, callbacks =[callbacks])
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print("Test accuracy: {}".format(test_accuracy))
    print("Test loss: {}".format(test_loss))
    
    model_name = 'ResNet50_{}_0.h5'.format(nombrecillo)
    tf.keras.models.save_model(model, model_name)


    converter = tf.lite.TFLiteConverter.from_keras_model(model)


    tflite_model = converter.convert()
    with open("tf_model2.tflite_basic", "wb") as f:
        f.write(tflite_model)
    
    df = pd.DataFrame(history.history)

    folder_path = f"./history/{nombrecillo}"
    
    df.to_csv(f"{folder_path}/hist_{nombrecillo}_0.csv", index=False)


def model_preentrenado(X,y, namecito, iteration):
    epocas = iteration*20
    print("Corriendo el entrenamiento de las épocas {} a {} para la familia {}".format(epocas,(epocas*2), namecito))
    #name = namecito
    #name = name + datetime.now()

    model = tf.keras.models.load_model('./ResNet50_{}_{}.h5'.format(namecito, iteration-1))
    model.summary()
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=53)
    history = model.fit(X_train, y_train, epochs= 20, batch_size=32)

    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print("Test accuracy: {}".format(test_accuracy))
    print("Test loss: {}".format(test_loss))
    model_name = 'ResNet50_{}_{}.h5'.format(namecito, iteration)
    tf.keras.models.save_model(model, model_name)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    tflite_model = converter.convert()
    with open("tf_model2.tflite_{}".format(namecito), "wb") as f:
        f.write(tflite_model)
    
    folder_path = f"./history/{namecito}"
    os.makedirs(folder_path, exist_ok=True)
    df = pd.DataFrame(history.history)
    df.to_csv(f"{folder_path}/hist_{namecito}_{iteration}.csv", index=False)

"""
ResNet50_Sparce contiene la implementación desde 0 para reentrenar la red ResNet50, con la cuál es posible establecer parámetros para poder realizar el
entrenamiento de todas las clases a la vez, con el objetivo de poder evaluar el entrenamiento con el método de grad_cam


"""
def ResNet50_Sparce(X, y, iteration, clases):
    
    try:
        print(tf.config.list_physical_devices('GPU'))
        tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)
        print("Se está utilizando la gpu para el entrenamiento")
    except:
        print("No hay gpu disponible, se procede a correr en cpu")
    print("Corriendo entrenamiento de red neuronal desde 0 para el clasificador multiclase")
    print("familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))

    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=4,
        verbose=1,
        mode="auto",
        restore_best_weights=True,
    )

    # ==============================
    # ENTRENAMIENTO NUEVO
    # ==============================
    if iteration == 0:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=53)

        # Definimos input
        inputs = tf.keras.Input(shape=(224, 224, 3))

        # ResNet50 sin la parte densa
        base_model = tf.keras.applications.ResNet50(
            include_top=False,
            weights=None,  # Si quieres usar pesos de ImageNet pon "imagenet"
            input_tensor=inputs,
            input_shape=(224, 224, 3),
            pooling=None,
            classes=len(clases)
        )

        x = base_model.output
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(60, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
        x = tf.keras.layers.Dropout(0.5)(x)

        outputs = tf.keras.layers.Dense(len(clases), activation="softmax")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ResNet50_multiclase")

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(X_train, y_train, epochs=20, batch_size=32, callbacks=[callbacks], validation_split=0.2)

        test_loss, test_accuracy = model.evaluate(X_test, y_test)
        print(f"Test accuracy: {test_accuracy}")
        print(f"Test loss: {test_loss}")

        model_name = f'ResNet50_{iteration}_0.h5'
        model.save(model_name)

        # Exportar a TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("tf_model_5c_0.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar historia
        df = pd.DataFrame(history.history)
        folder_path = f"./history/5clases"
        os.makedirs(folder_path, exist_ok=True)
        df.to_csv(f"{folder_path}/hist_5c_0.csv", index=False)

    # ==============================
    # CONTINUAR CON ENTRENAMIENTO
    # ==============================
    elif int(iteration) >= 1:
        epocas = iteration * 20
        model = tf.keras.models.load_model(f'./ResNet50_{iteration-1}_0.h5')

        model.summary()
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=53)

        history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)

        test_loss, test_accuracy = model.evaluate(X_test, y_test)
        print(f"Test accuracy: {test_accuracy}")
        print(f"Test loss: {test_loss}")

        model_name = f'ResNet50_{iteration}_0.h5'
        model.save(model_name)

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open(f"tf_model2_{epocas}_{iteration}.tflite", "wb") as f:
            f.write(tflite_model)

        folder_path = f"./history/5clases"
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv(f"{folder_path}/hist_5c_{iteration}.csv", index=False)

    else:
        print("No hay opción disponible")


def testFunctions(X,y,clase):
    
    print("Probar basic_model ingrese 1")
    print("probar model_preentrenado ingrese 2")
    print("bdrecolector_2by2 ingrese 3")
    pregunta =input("desea probar algún modelo")
    pregunta= int(pregunta)
    if pregunta ==1:
        model_basic(X,y,clase)
    elif pregunta ==2:
        model_preentrenado(X,y, clase, iteration=1)
    elif pregunta ==3:
        bdrecolector_2by2(clase)
    else:
        print("No hay esa opción, por lo que se procede al entrenamiento general") 

#ResNet50_Sparce_kfold(X_train, y_train, X_test, y_test, fold=a, epochs=20, resume=True, block=i)
def ResNet50_Sparce_kfold(X_train, y_train,X_test, y_test, fold, iteration, clases):

    print(f"Entrenando Fold {fold}, Iteración {iteration} (bloque de 20 épocas)")
    print("Clases:", ", ".join(clases))
    
    epocas_por_bloque = 20
    n_clases = len(clases)

    model_name = f"ResNet50_fold{fold}_iter{iteration}.h5"
    history_name = f"hist_fold{fold}_iter{iteration}.csv"
    tflite_name = f"tf_model_fold{fold}_iter{iteration}.tflite"

    #X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=53)

    if iteration == 0:
        base_model = tf.keras.applications.ResNet50(include_top=False, weights=None, input_shape=(224, 224, 3))
        model = Sequential()
        model.add(base_model)
        model.add(tf.keras.layers.Flatten())
        model.add(tf.keras.layers.Dense(256, activation='relu'))
        model.add(tf.keras.layers.Dense(128, activation='relu'))
        model.add(tf.keras.layers.Dropout(0.3))
        model.add(tf.keras.layers.Dense(60, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001)))
        model.add(tf.keras.layers.Dropout(0.5))
        model.add(tf.keras.layers.Dense(n_clases, activation='softmax'))
        print("Se ha creado desde cero la red neuronal trayendo de applications.ResNet50 de tensorflow con keras")
        model.summary()
    else:
        if not os.path.exists(f"./ResNet50_fold{fold}_iter{iteration-1}.h5"):
            raise FileNotFoundError(f"No se encontró el modelo anterior para continuar: fold {fold}, iteración {iteration-1}")
        model = tf.keras.models.load_model(f"./ResNet50_fold{fold}_iter{iteration-1}.h5")
        print(f"se está entrenando el modelo preentrenado de: ./ResNet50_fold{fold}_iter{iteration-1}.h5")

    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['sparse_categorical_accuracy'])

    callbacks = tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=4,restore_best_weights=True)

    history = model.fit(X_train, y_train,epochs=epocas_por_bloque,batch_size=32,validation_split=0.2,callbacks=[callbacks])

    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"[Fold {fold}] Iteración {iteration} - Test accuracy: {test_accuracy:.4f}, Test loss: {test_loss:.4f}")

    model.save(model_name)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(tflite_name, "wb") as f:
        f.write(tflite_model)

    os.makedirs("./history/4clases", exist_ok=True)
    df = pd.DataFrame(history.history)
    df.to_csv(f"./history/4clases/{history_name}", index=False)

def convertidorATFlite(nombre):
    if not os.path.exists(f"./{nombre}"):
        raise FileNotFoundError(f"No se encontró el archivo {nombre}")
    model_base = tf.keras.load_model(f'./{nombre}')
    tflite_name = nombre
    converter = tf.lite.TFLiteConverter.from_keras_model(model_base)
    tflite_model = converter.convert()
    with open(tflite_name, "wb") as f:
        f.write(tflite_model)

def VAE_ResNet50(iteration, clases, learning_rate):
    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))
    
    imagesPath = r"C:/Users/Usuario/Documents/tesis/ResNet50/VAE/"
    
    # Callbacks
    stop_for_accuracy = StopValAccuracy(threshold=0.9)
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=5,
        verbose=1,
        mode="auto",
        restore_best_weights=True,
    )

    # ==============================
    # DATA Augmentation
    # ==============================

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        imagesPath,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",   # etiquetas como enteros
        subset="training",
        shuffle=True
    )

    val_generator = train_datagen.flow_from_directory(
        imagesPath,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="validation",
        shuffle=False
    )
    print("Clases encontradas:", train_generator.class_indices)
    print("Clases: ", train_generator.classes)

    # ==============================
    # ENTRENAMIENTO NUEVO
    # ==============================
    if iteration == 0:
        inputs = tf.keras.Input(shape=(224, 224, 3), name='input_1')
        base_model = tf.keras.applications.ResNet50(
            include_top=False,
            weights='imagenet',  # Si quieres usar pesos de ImageNet pon "imagenet"
            input_tensor=inputs,
            input_shape=(224, 224, 3),
            pooling=None,
            classes=len(clases),
            classifier_activation="softmax",
        )

        base_model.trainable = True

        x = base_model.output
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.6)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)

        # ==============================
        # BLOQUE VARIACIONAL
        # ==============================
        latent_dim = 32  # puedes ajustar según el tamaño de dataset

        z_mean = tf.keras.layers.Dense(latent_dim, name="z_mean")(x)
        z_log_var = tf.keras.layers.Dense(latent_dim, name="z_log_var")(x)

        def sampling(args):
            z_mean, z_log_var = args
            epsilon = tf.keras.backend.random_normal(shape=tf.shape(z_mean))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon

        z = tf.keras.layers.Lambda(sampling, name="z")([z_mean, z_log_var])

        # capa densa final desde la variable latente
        x = tf.keras.layers.Dense(64, activation="relu")(z)
        x = tf.keras.layers.Dropout(0.4)(x)
        outputs = tf.keras.layers.Dense(len(clases), activation="softmax")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ResNet50_Variacional")

        # ==============================
        # FUNCIÓN DE PÉRDIDA VARIACIONAL
        # ==============================
        def vae_loss(y_true, y_pred):
            recon_loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
            recon_loss = tf.reduce_mean(recon_loss)
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            return recon_loss + 0.001 * kl_loss  # regularización pequeña

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=vae_loss,
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )

        if stop_for_accuracy.stopped_early:
            print("Entrenamiento detenido temprano debido a la precisión de validación alcanzada.")

        # Guardar modelo
        model.save("VAEResNet50.h5")

        # Exportar a TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("tf_VAEResNet50.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar historia
        df = pd.DataFrame(history.history)
        folder_path = "./history/5clases/ResNet50/VAE"
        os.makedirs(folder_path, exist_ok=True)
        df.to_csv(f"{folder_path}/hist_5c_0.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05
        osc_max = 0.15
        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")
        print(f"Se detendrá por precisión alcanzada, stop = {stop_for_accuracy.stopped_early}" if stop_for_accuracy.stopped_early else "No se detuvo por precisión alcanzada")
        return lr_adjustment, stop_for_accuracy.stopped_early

    # ==============================
    # CONTINUAR ENTRENAMIENTO
    # ==============================
    elif int(iteration) >= 1:
        print("Cargando modelo preentrenado de la iteración {}".format(iteration-1))
        model = tf.keras.models.load_model("VAEResNet50.h5", custom_objects={"vae_loss": None})

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )

        if stop_for_accuracy.stopped_early:
            print("Entrenamiento detenido temprano debido a la precisión de validación alcanzada.")
        else:
            print("No se detuvo por precisión alcanzada")

        # Guardar modelo actualizado
        model.save("VAEResNet50.h5")

        # TFlite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("tf_VAEResNet50.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar datos históricos
        folder_path = "./history/5clases/ResNet50/VAE"
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv(f"{folder_path}/hist_5c_{iteration}.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05
        osc_max = 0.15
        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")
        return lr_adjustment, stop_for_accuracy.stopped_early
    else:
        print("No hay opción disponible")

def Inception_v3_Sparce(iteration, clases, learning_rate):
    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))
    
    imagesPath = r"C:/Users/Usuario/Documents/tesis/ResNet50/VAE/"
    
    # Callbacks
    stop_for_accuracy = StopValAccuracy(threshold=0.92)
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=5,
        verbose=1,
        mode="auto",
        restore_best_weights=True,
    )

    """
    Para tomar los archivos desde carpeta para no saturar la memoria Ram
    """

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=45,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip= False,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        imagesPath,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="training",
        shuffle=True
    )

    val_generator = train_datagen.flow_from_directory(
        imagesPath,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="validation",
        shuffle=False
    )
    print("Clases encontradas:", train_generator.class_indices)
    print("Clases: ", train_generator.classes)
    """
    Entrenar desde cero la red
    """
    if iteration == 0:
        inputs = tf.keras.Input(shape=(224, 224, 3), name='input_1')
        #base_model = tf.keras.applications.MobileNetV3Small(
        base_model = tf.keras.applications.InceptionV3(
            include_top=False,
            weights='imagenet',
            input_tensor=inputs,
            input_shape=(224, 224, 3),
            pooling=None,
            classes=len(clases),
            classifier_activation="softmax",
        )

        base_model.trainable = True

        #x = base_model(inputs, training=False)
        x = base_model.output
        #print(x)
        x= tf.keras.layers.Dropout(0.6)(x)
        #x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.6)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        outputs = tf.keras.layers.Dense(len(clases), activation="softmax")(x)
        """
        MobileNetSmall_hm Fue implementado para el dataset homomórfico
        Inception_hm_ext_v3 es para el dataset con imágenes sin fondo para evitar ruido

        """
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Inception_hm_ext_v3")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )
        if stop_for_accuracy.stopped_early:
            print("Entrenamiento detenido temprano debido a la precisión de validación alcanzada.")
        # Guardar modelo
        """
        
        MobileNet_hm.h5 primer versión de MobileNet_hm
        Inception_hm_ext_v3.h5 es para el dataset con imágenes sin fondo para evitar ruido
        
        """
        model.save("Inception_hm_ext_v3.h5")
        val_generator.reset()
        y_pred = model.predict(val_generator, verbose=1)
        y_pred = np.argmax(y_pred, axis=1)

        # Datos reales
        y_true = val_generator.classes

        # Matriz de confusión
        cm = confusion_matrix(y_true, y_pred)

        # Mostrar matriz
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=val_generator.class_indices.keys()
            )
        disp.plot(cmap="Blues", xticks_rotation=45)
        plt.title("Matriz de Confusión - Validación")
        plt.show()

        # Guardar matriz como imagen
        plt.savefig(f"./history/Inceptionhm_ext/confusion_matrix_{iteration}.png")
        plt.close()
        # Exportar a TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("Inception_hm_ext_v3.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar historia
        df = pd.DataFrame(history.history)
        folder_path = "./history/Inceptionhm_ext"
        os.makedirs(folder_path, exist_ok=True)
        df.to_csv(f"{folder_path}/hist_5c_0.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05  # Umbral mínimo para considerar aumento
        osc_max = 0.15  # Umbral máximo para considerar disminución
        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")
        print(f"Se detendrá por precisión alcanzada, stop = {stop_for_accuracy.stopped_early}" if stop_for_accuracy.stopped_early else "No se detuvo por precisión alcanzada")
        return lr_adjustment, stop_for_accuracy.stopped_early

    # ==============================
    # CONTINUAR ENTRENAMIENTO
    # ==============================
    elif int(iteration) >= 1:
        print("Cargando modelo preentrenado de la iteración {}".format(iteration-1))
        model = tf.keras.models.load_model("Inception_hm_ext_v3.h5")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )
        if stop_for_accuracy.stopped_early:
            print("Entrenamiento detenido temprano debido a la precisión de validación alcanzada.")
        else:
            print("No se detuvo por precisión alcanzada")
        # Guardar modelo actualizado
        model.save("MobileNet_hm.h5")

        #TFlite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("Inception_hm_ext_v3.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar datos históricos
        folder_path = "./history/Inceptionhm_ext"
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv(f"{folder_path}/hist_5c_{iteration}.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05  # Umbral mínimo para considerar aumento
        osc_max = 0.15  # Umbral máximo para considerar disminución


        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")

        return lr_adjustment, stop_for_accuracy.stopped_early
    else:
        print("No hay opción disponible")

def train_resnet50(data_dir, img_size=(224, 224), batch_size=32, epochs=20):


    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
        rotation_range=45,
        width_shift_range=0.25,         
        height_shift_range=0.25,        
        shear_range=0.25,               
        zoom_range=0.4,                 
        brightness_range=[0.5, 1.5],
        channel_shift_range=50.0,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='reflect'             # reflect suele ser mejor que 'nearest'
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='sparse',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='sparse',
        subset='validation'
    )

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=img_size + (3,))
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(train_generator.class_indices), activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Compilación
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["sparse_categorical_accuracy"])

    # Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    ]

    # Entrenamiento
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        steps_per_epoch=len(train_generator),
        validation_steps=len(val_generator),
        callbacks=callbacks
    )

    return model, history

def fine_tunning_inception_v3(model_path, data_path, clases, learning_rate, i, finetune_layer="conv5_block1"):
    print("Fine tunning de Inception v3 en la iteración {}".format(i))
    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))


    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=5,
        verbose=1,
        mode="auto",
        restore_best_weights=True,
    )

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_path,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="training",
        shuffle=True
    )

    val_generator = train_datagen.flow_from_directory(
        data_path,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="validation",
        shuffle=False
    )

    if(i == 0):
        print("PRimer proceso de fine tunning")
        model = tf.keras.models.load_model(model_path)
        print(model_path)
        model.trainable = False

        trainable = False
        for layer in model.layers:
            if finetune_layer in layer.name:
                trainable = True
            layer.trainable = trainable
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                    loss="sparse_categorical_crossentropy",
                    metrics=["sparse_categorical_accuracy"])
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks]
        )
        model.save("ResNet50_c5_finetuning1.h5")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("tf_ResNet50_c5_finetuning1.tflite", "wb") as f:
            f.write(tflite_model)
        folder_path = "./history/5clases/ResNet50/BN"
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv(f"{folder_path}/hist_5c_finetune_{i}.csv", index=False)
        
        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05  # Umbral mínimo para considerar aumento
        osc_max = 0.15  # Umbral máximo para considerar disminución
        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"


        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")

        return lr_adjustment
    elif int(i) >= 1:
        print("Cargando modelo preentrenado de la iteración {}".format(i-1))
        model = tf.keras.models.load_model("inceptionv3_c5_finetuning1.h5")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks]
        )

        # Guardar modelo actualizado
        model.save("ResNet50_c5_finetuning1.h5")

        #TFlite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("tf_iResNet50_c5_finetuning1.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar datos históricos
        folder_path = "./history/5clases/ResNet50/finetuning1"
        os.makedirs(folder_path, exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv(f"{folder_path}/hist_5c_finetune_{i}.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        osc_min = 0.05  # Umbral mínimo para considerar aumento
        osc_max = 0.15  # Umbral máximo para considerar disminución
        if oscillation < osc_min:
            lr_adjustment = "incrementar"
        elif oscillation > osc_max:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        print(f"Oscilación de val_accuracy: {oscillation:.4f} -> LR adjustment: {lr_adjustment}")
        max_epochs = 10
        real_epochs = len(history.epoch)
        if real_epochs < max_epochs:
            lr_adjustment = "disminuir"
        
        return lr_adjustment
    else:
        print("No hay opción disponible")


"""
Intento de VAE con ResNet50

No jaló el VAE
"""
def VAE_ResNet50_1(iteration, clases, learning_rate):
    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))

    imagesPath = r"C:/Users/Usuario/Documents/tesis/ResNet50/VAE/"
    
    stop_for_accuracy = StopValAccuracy(threshold=0.9)
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        imagesPath, target_size=(224, 224), batch_size=32,
        class_mode="sparse", subset="training", shuffle=True
    )
    val_generator = train_datagen.flow_from_directory(
        imagesPath, target_size=(224, 224), batch_size=32,
        class_mode="sparse", subset="validation", shuffle=False
    )

    # ENTRENAMIENTO NUEVO
    if iteration == 0:
        inputs = tf.keras.Input(shape=(224, 224, 3))
        base_model = tf.keras.applications.ResNet50(
            include_top=False, weights='imagenet', input_tensor=inputs
        )
        base_model.trainable = True

        x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
        x = tf.keras.layers.Dropout(0.6)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)

        latent_dim = 32
        z_mean = tf.keras.layers.Dense(latent_dim, name="z_mean")(x)
        z_log_var = tf.keras.layers.Dense(latent_dim, name="z_log_var")(x)

        def sampling(args):
            z_mean, z_log_var = args
            epsilon = tf.keras.backend.random_normal(shape=tf.shape(z_mean))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon

        z = tf.keras.layers.Lambda(sampling, name="z")([z_mean, z_log_var])
        h = tf.keras.layers.Dense(64, activation="relu")(z)
        h = tf.keras.layers.Dropout(0.4)(h)
        y_pred = tf.keras.layers.Dense(len(clases), activation="softmax")(h)

        # salida múltiple
        model = tf.keras.Model(inputs, [y_pred, z_mean, z_log_var], name="ResNet50_VAE")

        # pérdida VAE
        def vae_loss(y_true, outputs):
            y_pred, z_mean, z_log_var = outputs
            recon_loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
            )
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            return recon_loss + 0.001 * kl_loss

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=vae_loss,
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy()]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            callbacks=[callbacks, stop_for_accuracy]
        )

        model.save("VAEResNet50.h5")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        with open("tf_VAEResNet50.tflite", "wb") as f:
            f.write(converter.convert())

        df = pd.DataFrame(history.history)
        folder_path = "./history/5clases/ResNet50/VAE"
        os.makedirs(folder_path, exist_ok=True)
        df.to_csv(f"{folder_path}/hist_5c_0.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        osc = max(val_acc) - min(val_acc)
        lr_adj = "incrementar" if osc < 0.05 else "disminuir" if osc > 0.15 else "mantener"

        print(f"Oscilación de val_accuracy: {osc:.4f} -> LR adjustment: {lr_adj}")
        return lr_adj, stop_for_accuracy.stopped_early

    # CONTINUAR ENTRENAMIENTO
    else:
        model = tf.keras.models.load_model("VAEResNet50.h5", compile=False)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            callbacks=[callbacks, stop_for_accuracy]
        )

        model.save("VAEResNet50.h5")
        df = pd.DataFrame(history.history)
        folder_path = "./history/5clases/ResNet50/VAE"
        os.makedirs(folder_path, exist_ok=True)
        df.to_csv(f"{folder_path}/hist_5c_{iteration}.csv", index=False)

        val_acc = history.history['val_sparse_categorical_accuracy']
        osc = max(val_acc) - min(val_acc)
        lr_adj = "incrementar" if osc < 0.05 else "disminuir" if osc > 0.15 else "mantener"

        print(f"Oscilación de val_accuracy: {osc:.4f} -> LR adjustment: {lr_adj}")
        return lr_adj, stop_for_accuracy.stopped_early


def generate_confusion_and_roc(model, val_generator, clases, iteration):

    # Preparación
    val_generator.reset()
    y_pred_proba = model.predict(val_generator)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = val_generator.classes
    n_classes = len(clases)

    # =============================
    # 1. MATRIZ DE CONFUSIÓN
    # =============================
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"Matriz de Confusión — Épocas {iteration}")
    plt.tight_layout()
    plt.savefig(f"./history/Inceptionhm_ext/confusion_matrix_{iteration}.png")
    plt.show()
    plt.close()

    # =============================
    # 2. CURVAS ROC MULTICLASE
    # =============================
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr = {}
    tpr = {}
    roc_auc = {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average ROC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)

    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

    mean_tpr /= n_classes

    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    plt.figure(figsize=(8, 6))
    plt.plot(fpr["micro"], tpr["micro"],
             label=f"Micro-average (AUC = {roc_auc['micro']:.2f})", linewidth=2)
    plt.plot(fpr["macro"], tpr["macro"],
             label=f"Macro-average (AUC = {roc_auc['macro']:.2f})", linewidth=2)

    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f"{clases[i]} (AUC = {roc_auc[i]:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Curvas ROC Multiclase — Iteración {iteration}")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"./history/Inceptionhm_ext/roc_curve_{iteration}.png")
    plt.show()
    plt.close()

    # =============================
    # 3. REPORT DEL CLASIFICADOR
    # =============================
    report = classification_report(
        y_true,
        y_pred,
        target_names=clases,
        output_dict=True
    )

    print("\n\n=== Classification Report ===\n")
    print(classification_report(y_true, y_pred, target_names=clases))

    # Guardar report como CSV
    df_report = pd.DataFrame(report)
    df_report.to_csv(f"./history/Inceptionhm_ext/classification_report_{iteration}.csv")

    # =============================
    # 4. CURVA PRECISION–RECALL
    # =============================
    precision = dict()
    recall = dict()
    avg_precision = dict()

    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(
            y_true_bin[:, i], y_pred_proba[:, i]
        )
        avg_precision[i] = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])

    # Micro-average PR
    precision["micro"], recall["micro"], _ = precision_recall_curve(
        y_true_bin.ravel(), y_pred_proba.ravel()
    )
    avg_precision["micro"] = average_precision_score(y_true_bin, y_pred_proba, average="micro")

    # Graficar PR
    plt.figure(figsize=(8, 6))

    plt.plot(recall["micro"], precision["micro"],
             label=f"Micro-average (AP = {avg_precision['micro']:.2f})", linewidth=2)

    for i in range(n_classes):
        plt.plot(recall[i], precision[i],
                 label=f"{clases[i]} (AP = {avg_precision[i]:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Curvas Precision–Recall Multiclase — Iteración {iteration}")
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"./history/Inceptionhm_ext/precision_recall_{iteration}.png")
    plt.show()
    plt.close()



def multiClases(iteration, clases, learning_rate):
    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))
    
    imagesPathTrain = r"C:/Users/Usuario/Documents/tesis/ResNet50/train/"
    impagesPathVal = r"C:/Users/Usuario/Documents/tesis/ResNet50/validacion/"
    # Callbacks
    stop_for_accuracy = StopValAccuracy(threshold=0.99)
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=5,
        verbose=1,
        mode="auto",
        restore_best_weights=True,
    )

    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=45,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=False,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        imagesPathTrain,
        target_size=(224, 224),
        batch_size=12,
        class_mode="sparse",
        subset="training",
        shuffle=True
    )

    val_generator = train_datagen.flow_from_directory(
        impagesPathVal,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        subset="validation",
        shuffle=False
    )
    print("Clases encontradas:", train_generator.class_indices)

    # ======================
    # ENTRENAMIENTO DESDE CERO
    # ======================
    if iteration == 0:
        inputs = tf.keras.Input(shape=(224, 224, 3), name='input_1')

        #base_model = tf.keras.applications.InceptionV3(
        base_model = tf.keras.applications.MobileNet(
            include_top=False,
            weights='imagenet',
            input_tensor=inputs,
            input_shape=(224, 224, 3),
            pooling=None,
            classes=len(clases),
            classifier_activation="softmax",
        )

        base_model.trainable = True
        x = base_model.outputs[0]
        x = tf.keras.layers.Dropout(0.6)(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.6)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        outputs = tf.keras.layers.Dense(len(clases), activation="softmax")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="VGG16_Split")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )

        # Guardar modelo
        model.save("MobileNet_Split.h5")

        # Exportar TFLITE
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("MobileNet_Split.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar historia
        os.makedirs("./history/MobileNet_Split", exist_ok=True)
        df = pd.DataFrame(history.history)
        df.to_csv("./history/MobileNet_Split/hist_5c_0.csv", index=False)

        # ================================
        # MATRIZ DE CONFUSIÓN Y CURVA ROC
        # ================================
        generate_confusion_and_roc(model, val_generator, clases, iteration)

        # Evaluación de oscilación LR
        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        if oscillation < 0.05:
            lr_adjustment = "incrementar"
        elif oscillation > 0.15:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        return lr_adjustment, stop_for_accuracy.stopped_early

    # ======================
    # ENTRENAMIENTO CONTINUADO
    # ======================
    elif iteration >= 1:

        model = tf.keras.models.load_model("MobileNet_Split.h5")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["sparse_categorical_accuracy"]
        )

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=10,
            steps_per_epoch=len(train_generator),
            validation_steps=len(val_generator),
            callbacks=[callbacks, stop_for_accuracy]
        )

        # Guardar modelo
        model.save("MobileNet_Split.h5")

        # Guardar TFLITE
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open("MobileNet_Split.tflite", "wb") as f:
            f.write(tflite_model)

        # Guardar historia
        df = pd.DataFrame(history.history)
        df.to_csv(f"./history/MobileNet_Split/hist_5c_{iteration}.csv", index=False)

        # ================================
        # MATRIZ DE CONFUSIÓN Y CURVA ROC
        # ================================
        generate_confusion_and_roc(model, val_generator, clases, iteration)

        val_acc = history.history['val_sparse_categorical_accuracy']
        oscillation = max(val_acc) - min(val_acc)
        if oscillation < 0.05:
            lr_adjustment = "incrementar"
        elif oscillation > 0.15:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        return lr_adjustment, stop_for_accuracy.stopped_early

    else:
        print("No hay opción disponible")