import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import pandas as pd

def generate_confusion(model_path, test_dir, iteration):
    
    # 1. Cargar modelo
    model = load_model(model_path)
    
    # 2. Generador sólo para test
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",  # etiquetas numéricas
        shuffle=False
    )

    # 3. Predicción
    test_generator.reset()
    y_pred_proba = model.predict(test_generator)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_generator.classes
    
    # 4. Nombres de clases detectados desde carpetas
    class_names = list(test_generator.class_indices.keys())

    # 5. Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"Matriz de Confusión — {iteration}")
    plt.tight_layout()
    plt.savefig(f"./conf_matrix_{iteration}.png")
    plt.show()

    # 6. Classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n=== Classification Report ===\n")
    print(report)

    # Guardar Reporte como CSV
    df_report = pd.DataFrame(classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True))
    df_report.to_csv(f"./classification_report_{iteration}.csv")

    print("\nArchivos guardados:")
    print(f"- Imagen matriz: ./conf_matrix_{iteration}.png")
    print(f"- Reporte CSV:   ./classification_report_{iteration}.csv")
