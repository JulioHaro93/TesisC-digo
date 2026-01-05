import cv2
import os

frame_count = 0
for i in range(0,3):

    video_path = "path_del_video/vid{}.mp4".format(i)

    place = "path_de_salida_de_las_imágenes"
    os.makedirs(place, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error al abrir el video.")
    else:
        print("Video abierto correctamente.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = os.path.join(place, f'ultimo{frame_count:04d}.jpg')
            cv2.imwrite(frame_path, frame)
            frame_count += 1
    
        cap.release()
        print(f"{frame_count} cuadros guardados en '{place}'")
    
    i+=1
    print("//////////////////////////RUTA///////////////////////////\n")
    print("####################################################")
    print("VIDEO{}".format(i))
    print("#####################################################")