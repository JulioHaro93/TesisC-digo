from resnet50 import multiClases,bdRecolector_5c, model_basic, model_preentrenado, bdrecolector_2by2, VAE_ResNet50, ResNet50_Sparce, testFunctions, ResNet50_Sparce_kfold, Inception_v3_Sparce, fine_tunning_inception_v3
from sklearn.model_selection import KFold
from grad_cam import grad_cam_main
from grapher import grapher, createCSV, lectorCSV
from VAERunner import VAE_ResNet50_1
from matriz_final import generate_confusion
from tensorflow.keras.models import load_model

clases = [ 'Heptageniidae', 'Leptohyphidae', 'Leptophlebiidae','Baetidae', 'Caenidae']

print("Para entrenar pares de clases, de 1 contra todos elija 1")
print("Para entrenar las 5 clases elija 2")
print("para probar un mapa de calor grad_cam sobre alguna image, presione 3")
print("Para hacer fine tunning presione 4")
print("Para detener presione cualquier otro número")

theChoosen = input()
final = False

while(final == False):
    numeroDeEpochs = input("Agregue el número de vueltas que quiere entrenar de cada 20 en 20 epochs el modelo ")
    if int(theChoosen) == 1:
        for clase in clases:
            print(clase)
            X,y= bdrecolector_2by2(clase)
            i=0
            while(i < int(numeroDeEpochs)):
                if(i ==0):
                    model_basic(X,y, clase)
                else:
                    model_preentrenado(X,y, clase, i)
                i+=1
        final = True
    elif int(theChoosen) == 2:
        print("Sólo esta red voy a implementarla con k-fold por la capacidad de cómputo del ordenador")
        #for clase in clases:
            #print(clase)
       # X,y= bdRecolector_5c()
        """
                    kf = KFold(n_splits=5, random_state= None, shuffle=False)
        for a, (train_index, test_index) in enumerate(kf.split(X)):
            X_train, y_train = X[train_index], y[train_index]
            X_test, y_test = X[test_index], y[test_index]
        """
        learning_rate = 0.00001 #Este fue el learning rate que mejor me funcionó con imágenes a color (de inicio)
        for i in range(int(numeroDeEpochs)):
            if i == 0:
                #continue
                
                ajuste, stop = multiClases(i,clases,learning_rate) #VAE_ResNet50_1( i, clases, learning_rate)
                if ajuste == 'incrementar':
                    print("Ajuste realizado")
                    learning_rate = learning_rate * 10
                elif ajuste == 'disminuir':
                    print("Ajuste realizado")
                    learning_rate = learning_rate * 0.1
                else:
                    continue
                if stop == True:
                    break
                print("Entrenamiento, Primera iteración")
                print(i)
            else:
                
                print(f"Reduciendo tasa de aprendizaje a {learning_rate}")
                print("Entrenamiento de la clase iteración:")
                print(i)
                ajuste, stop = multiClases(i,clases,learning_rate) #VAE_ResNet50_1(i, clases, learning_rate)
                if ajuste == 'incrementar':
                    print("Ajuste realizado")
                    learning_rate = learning_rate * 10
                elif ajuste == 'disminuir':
                    print("Ajuste realizado")
                    learning_rate = learning_rate * 0.1
                else:
                    continue
                if stop == True:
                    break
        final = True
    elif(int(theChoosen)==3):
        #C:\Users\Usuario\Documents\tesis\Tesis-BD\Ephemeroptera\Beatidae\recdirect
        #C:\Users\Usuario\Documents\tesis\ResNet50\Color\Baetidae
        baetidae = 'C:/Users/Usuario/Documents/tesis/ResNet50/Color/Baetidae/750_square.jpg'
        caenidae = 'C:/Users/Usuario/Documents/tesis/ResNet50/Color/Caenidae/600_square.jpg'
        heptageniidae = 'C:/Users/Usuario/Documents/tesis/ResNet50/Color/Heptageniidae/83_square.jpg'
        #C:\Users\Usuario\Documents\Testing para la Tesis\Results 17-06-2025\CNN-VAE_Curso
        leptohyphidae = 'C:/Users/Usuario/Documents/tesis/ResNet50/Color/Leptohyphidae/570_square.jpg'
        leptophlebiidae = 'C:/Users/Usuario/Documents/tesis/ResNet50/Color/Leptophlebiidae/550_square.jpg'
        #model_path = 'C:/Users/Usuario/Documents/Testing para la Tesis/Results 17-06-2025/CNN-VAE_Curso/Inception_hm.h5'
        model_path = 'C:/Users/Usuario/Documents/Testing para la Tesis/Results 17-06-2025/CNN-VAE_Curso/VGG16_Split.h5'
        grad_cam_main(img_path= leptophlebiidae, model_path=model_path)
        final=True
    elif(int(theChoosen)==4):
        model_path = 'C:/Users/Usuario/Documents/Testing para la Tesis/Results 17-06-2025/CNN-VAE_Curso/history/5clases/inception/finetuning1/inceptionv3_c5_finetuning1.h5'
        learning_rate = 0.00001
        data = r"C:/Users/Usuario/Documents/tesis/ResNet50/BN/"
        for i in range(int(numeroDeEpochs)):
            i = i+10
            ajuste =fine_tunning_inception_v3(model_path,data, clases, learning_rate, i, finetune_layer="conv5_block1")
            if ajuste == 'incrementar':
                print("Ajuste realizado")
                learning_rate = learning_rate * 10
            elif ajuste == 'disminuir':
                print("Ajuste realizado")
                learning_rate = learning_rate * 0.1
            else:
                continue
            i= i-10
            print(f"Nuevo learning rate {learning_rate}")
        final = True
    elif(int(theChoosen) == 5):
        model = r"C:/Users/Usuario/Documents/Testing para la Tesis/Results 17-06-2025/CNN-VAE_Curso/Inception_Split.h5"
        generate_confusion(model, clases, 'Total')
        pass
    else:
        break

graph = input("Para graficar resultados escriba si")

if graph== 'si' or graph =="SI":
    createCSV()
    df = lectorCSV()
    print(df.head())
    grapher(df)
