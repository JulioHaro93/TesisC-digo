# vae_runner.py
import os
import tensorflow as tf
from tensorflow.keras import layers, Model
import pandas as pd
from stopValAccuracy import StopValAccuracy

DEFAULT_MODE = "subclass"  # "subclass" or "functional"
WEIGHTS_DIR = "./vae_weights"
os.makedirs(WEIGHTS_DIR, exist_ok=True)

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# -------------------------
# VAE as a subclassed Model (robusto para pérdida que usa z_mean/logvar)
# -------------------------
class VAEModel(tf.keras.Model):
    def __init__(self, encoder, decoder, kl_weight=0.001, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.kl_weight = kl_weight
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.acc_metric = tf.keras.metrics.SparseCategoricalAccuracy(name="sparse_categorical_accuracy")

    def compile(self, optimizer):
        super().compile()
        self.optimizer = optimizer

    @property
    def metrics(self):
        return [self.loss_tracker, self.acc_metric]

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            y_pred = self.decoder(z, training=True)
            # classification loss
            recon_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, y_pred))
            # KL
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            total_loss = recon_loss + self.kl_weight * kl_loss

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        self.loss_tracker.update_state(total_loss)
        self.acc_metric.update_state(y, y_pred)
        return {"loss": self.loss_tracker.result(), "sparse_categorical_accuracy": self.acc_metric.result()}

    def test_step(self, data):
        x, y = data
        z_mean, z_log_var, z = self.encoder(x, training=False)
        y_pred = self.decoder(z, training=False)
        recon_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, y_pred))
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        total_loss = recon_loss + self.kl_weight * kl_loss

        self.loss_tracker.update_state(total_loss)
        self.acc_metric.update_state(y, y_pred)
        return {"loss": self.loss_tracker.result(), "sparse_categorical_accuracy": self.acc_metric.result()}

# -------------------------
# Helpers: construir encoder & decoder
# -------------------------
def build_encoder(input_shape=(224,224,3), latent_dim=32, base_trainable=True):
    inputs = tf.keras.Input(shape=input_shape)
    base = tf.keras.applications.ResNet50(include_top=False, weights='imagenet', input_tensor=inputs)
    base.trainable = base_trainable
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.6)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])

    encoder = Model(inputs, [z_mean, z_log_var, z], name="encoder")
    return encoder, base  # devolver base por si quieres usarlo para clasificador final

def build_decoder(latent_dim=32, n_classes=5):
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = layers.Dense(64, activation="relu")(latent_inputs)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    decoder = Model(latent_inputs, outputs, name="decoder")
    return decoder

# -------------------------
# Función pública que mantiene tu interfaz
# -------------------------
def VAE_ResNet50_1(iteration, clases, learning_rate, mode=None):
    i=iteration
    """
    Mantiene la misma firma que usas desde tu loop.
    Retorna: (lr_adjustment_str, stopped_early_bool)
    """
    if mode is None:
        mode = DEFAULT_MODE

    print(tf.config.list_physical_devices('GPU'))
    print("Familias: {}, {}, {}, {} y {}".format(clases[0], clases[1], clases[2], clases[3], clases[4]))

    imagesPath = r"C:/Users/Usuario/Documents/tesis/ResNet50/VAE/"

    # Callbacks (deja el StopValAccuracy en tu scope)
    stop_for_accuracy = StopValAccuracy(threshold=0.95)
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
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
        imagesPath, target_size=(224,224), batch_size=32,
        class_mode="sparse", subset="training", shuffle=True
    )
    val_generator = train_datagen.flow_from_directory(
        imagesPath, target_size=(224,224), batch_size=32,
        class_mode="sparse", subset="validation", shuffle=False
    )

    # parámetros
    latent_dim = 32
    kl_weight = 0.001
    epochs = 10

    # RUTINA: iteration == 0 -> crear modelo, else -> cargar pesos si existen
    encoder, base_model = None, None
    decoder = None
    vae_model = None

    if mode == "functional":
        # Multi-output functional model (devuelve [y_pred, z_mean, z_log_var])
        inputs = tf.keras.Input(shape=(224,224,3))
        base = tf.keras.applications.ResNet50(include_top=False, weights='imagenet', input_tensor=inputs)
        base.trainable = True
        x = layers.GlobalAveragePooling2D()(base.output)
        x = layers.Dropout(0.6)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        z_mean = layers.Dense(latent_dim, name="z_mean")(x)
        z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
        z = Sampling()([z_mean, z_log_var])
        h = layers.Dense(64, activation="relu")(z)
        h = layers.Dropout(0.4)(h)
        y_pred = layers.Dense(len(clases), activation="softmax")(h)

        model = Model(inputs, [y_pred, z_mean, z_log_var], name="VAE_funcional")

        def vae_loss(y_true, outputs):
            y_pred, z_mean_o, z_log_var_o = outputs
            recon_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred))
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var_o - tf.square(z_mean_o) - tf.exp(z_log_var_o))
            return recon_loss + kl_weight * kl_loss

        # Si existen pesos previos (guardados como funcionals), cargarlos
        if iteration >= 1 and os.path.exists(os.path.join(WEIGHTS_DIR, "VAE_functional_weights.h5")):
            try:
                model.load_weights(os.path.join(WEIGHTS_DIR, "VAE_functional_weights.h5"))
                print("Pesos funcionales cargados.")
            except Exception as e:
                print("No se pudieron cargar pesos funcionales:", e)

        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                      loss=vae_loss,
                      metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="sparse_categorical_accuracy")])

        history = model.fit(train_generator, validation_data=val_generator, epochs=epochs,
                            steps_per_epoch=len(train_generator), validation_steps=len(val_generator),
                            callbacks=[callbacks, stop_for_accuracy])

        # guardar pesos funcionales para próxima iteración
        model.save_weights(os.path.join(WEIGHTS_DIR, "VAE_functional_weights.h5"))

        # crear y guardar copia funcional solo de clasificación para tflite
        # (reconstruimos un modelo inputs->y_pred usando las capas del functional)
        classif = Model(model.input, model.output[0], name="VAE_classifier_funcional")
        classif.save("VAEResNet50_classif.h5")
        # tflite conversion
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(classif)
            tflite_model = converter.convert()
            with open("tf_VAEResNet50.tflite", "wb") as f:
                f.write(tflite_model)
        except Exception as e:
            print("Warning: No se pudo convertir a TFLite (functional):", e)

        history_dict = history.history

        history_df = pd.DataFrame(history.history)

        # Crear carpeta de resultados si no existe
        csv_dir = os.path.join("VAE_Results", "historiales")
        os.makedirs(csv_dir, exist_ok=True)

        csv_path = os.path.join(csv_dir, f"history_iter_{i+1}.csv")
        history_df.to_csv(csv_path, index=False)

        print(f"Historial guardado en: {csv_path}")
        val_acc = history_dict.get('val_sparse_categorical_accuracy', history_dict.get('val_sparsecategoricalaccuracy', [0]))
        if val_acc:
            oscillation = max(val_acc) - min(val_acc)
        else:
            oscillation = 0.0

        if oscillation < 0.05:
            lr_adjustment = "incrementar"
        elif oscillation > 0.15:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        return lr_adjustment, stop_for_accuracy.stopped_early

    else:
        # mode == "subclass" (recomendado): construir encoder & decoder y VAEModel
        encoder, base_model = build_encoder(input_shape=(224,224,3), latent_dim=latent_dim, base_trainable=True)
        decoder = build_decoder(latent_dim=latent_dim, n_classes=len(clases))

        # cargar pesos anteriores si existen
        enc_w = os.path.join(WEIGHTS_DIR, "encoder_weights.h5")
        dec_w = os.path.join(WEIGHTS_DIR, "decoder_weights.h5")
        if iteration >= 1 and os.path.exists(enc_w) and os.path.exists(dec_w):
            try:
                encoder.load_weights(enc_w)
                decoder.load_weights(dec_w)
                print("Pesos encoder/decoder cargados desde iteración previa.")
            except Exception as e:
                print("No se pudieron cargar pesos previos:", e)

        vae_model = VAEModel(encoder, decoder, kl_weight=kl_weight, name="VAE_subclass")
        vae_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))

        history = vae_model.fit(train_generator, validation_data=val_generator, epochs=epochs,
                                steps_per_epoch=len(train_generator), validation_steps=len(val_generator),
                                callbacks=[callbacks, stop_for_accuracy])

        # guardar pesos encoder/decoder para la próxima iteración
        encoder.save_weights(enc_w)
        decoder.save_weights(dec_w)

        # construir modelo funcional de clasificación para guardar y convertir a TFLite
        # tomamos el base_model (ResNet50) y conectamos encoder->decoder pipeline para formar classifier
        # NOTA: encoder espera imagenes completas; encoder devuelve z_mean, z_log_var, z. Usamos z_mean at inference.
        img_input = encoder.input
        z_mean_inf, z_log_inf, z_inf = encoder(img_input, training=False)
        y_out = decoder(z_mean_inf, training=False)  # usar z_mean para determinismo
        classifier_func = Model(img_input, y_out, name="VAEResNet50_classif")
        classifier_func.save("VAEResNet50_classif.h5")

        history_df = pd.DataFrame(history.history)

        # Crear carpeta de resultados si no existe
        csv_dir = os.path.join("VAE_Results", "historiales")
        os.makedirs(csv_dir, exist_ok=True)

        csv_path = os.path.join(csv_dir, f"history_iter_{i+1}.csv")
        history_df.to_csv(csv_path, index=False)

        print(f"Historial guardado en: {csv_path}")


        # tflite conversion
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(classifier_func)
            tflite_model = converter.convert()
            with open("tf_VAEResNet50.tflite", "wb") as f:
                f.write(tflite_model)
        except Exception as e:
            print("Warning: No se pudo convertir a TFLite (subclass):", e)

        # historial y ajuste lr (compatibilidad con tu cálculo)
        history_dict = history.history
        val_acc = history_dict.get('val_sparse_categorical_accuracy', history_dict.get('sparse_categorical_accuracy', [0]))
        if isinstance(val_acc, list) and len(val_acc) > 0:
            oscillation = max(val_acc) - min(val_acc)
        else:
            oscillation = 0.0

        if oscillation < 0.05:
            lr_adjustment = "incrementar"
        elif oscillation > 0.15:
            lr_adjustment = "disminuir"
        else:
            lr_adjustment = "mantener"

        return lr_adjustment, stop_for_accuracy.stopped_early
