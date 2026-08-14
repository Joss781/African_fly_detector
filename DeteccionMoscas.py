import cv2
import numpy as np
import os
from datetime import datetime
from ultralytics import YOLO

# 1. Configuración de rutas
ruta_modelo = r"C:\Users\jorge\Downloads\Moscas\entrenamiento_corregido\weights\best.pt"
ruta_reportes = r"G:\Mi unidad\moscas_reportes"
os.makedirs(ruta_reportes, exist_ok=True) # Crear carpeta si no existe

modelo = YOLO(ruta_modelo)

# Iniciamos captura de video (0 o 1 dependiendo de tu cámara)
cap = cv2.VideoCapture(1)

print("Iniciando detección. Presiona 'ESPACIO' para guardar reporte, 'q' para salir.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 2. Predicción
    resultados = modelo.predict(source=frame, conf=0.10, imgsz=1280, verbose=False)
    res = resultados[0]

    frame_procesado = frame.copy()
    overlay = frame.copy()

    if res.masks is not None:
        mascaras = res.masks.data.cpu().numpy()
        clases = res.boxes.cls.cpu().numpy()
        
        for i, mask in enumerate(mascaras):
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            color = [255, 0, 0] if clases[i] == 0 else [0, 255, 0]
            overlay[mask_resized > 0.5] = color
            
            M = cv2.moments(mask_resized.astype(np.uint8))
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                nombre_clase = modelo.names[int(clases[i])]
                conf = res.boxes.conf[i].item()
                cv2.putText(frame_procesado, f"{nombre_clase} {conf:.2f}", (cX - 20, cY), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    frame_final = cv2.addWeighted(overlay, 0.4, frame_procesado, 0.6, 0)

    # 3. Visualización
    cv2.imshow("Deteccion Tiempo Real", frame_final)

    # 4. Control de teclado
    tecla = cv2.waitKey(1) & 0xFF
    
    # Salir con 'q'
    if tecla == ord('q'):
        break
    
    # Guardar reporte con ESPACIO
    elif tecla == ord(' '):
        # Conteo
        clases = res.boxes.cls.cpu().numpy() if res.boxes is not None else []
        moscas_count = sum(1 for c in clases if c == 0)
        otros_count = sum(1 for c in clases if c == 1)
        
        # Nombres con fecha y hora
        ahora = datetime.now()
        timestamp = ahora.strftime("%d-%m-%Y_%H-%M-%S")
        fecha_texto = ahora.strftime("%d/%m/%Y %H:%M:%S")
        
        nombre_img = os.path.join(ruta_reportes, f"Captura_{timestamp}.jpg")
        nombre_txt = os.path.join(ruta_reportes, f"Reporte_{ahora.strftime('%d-%m-%Y')}.txt")
        
        # Guardar archivos
        cv2.imwrite(nombre_img, frame_final)
        with open(nombre_txt, "a") as f:
            f.write(f"--- REPORTE: {fecha_texto} ---\n")
            f.write(f"Numero de moscas: {moscas_count}\n")
            f.write(f"Otros insectos: {otros_count}\n")
            f.write("-" * 30 + "\n\n")
            
        print(f"Reporte guardado: {moscas_count} moscas, {otros_count} otros insectos.")

cap.release()
cv2.destroyAllWindows()