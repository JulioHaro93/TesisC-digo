import tensorflow as tf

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