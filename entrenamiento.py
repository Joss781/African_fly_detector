from ultralytics import YOLO

if __name__ == '__main__':
    # Cargamos una arquitectura de segmentación (usamos -seg porque mencionaste polígonos)
    # Si tus etiquetas son bounding boxes (cuadros), cambia 'yolov8n-seg.pt' por 'yolov8n.pt'
    modelo = YOLO("yolov8n-seg.pt") 

    # Entrenar
    resultados = modelo.train(
        data=r"C:\Users\jorge\Downloads\Moscas\data.yaml",
        project=r"C:\Users\jorge\Downloads\Moscas",
        name="entrenamiento_corregido", # Todo se guardará aquí
        
        epochs=100,
        patience=20,            # Si en 20 épocas no mejora, detiene para evitar overfitting
        imgsz=640,              # Tamaño estándar, eficiente para cámaras
        batch=16,               # Ajusta a 8 si te da error de memoria
        device=0,               # Usa tu GPU
        workers=8,
        
        # Parámetros para forzar el aprendizaje de formas precisas
        box=7.5,                # Aumenta la importancia de las cajas
        cls=0.5,                # Importancia de la clase
        dfl=1.5,                # Importancia de la distribución focal
        
        # Aumentación ligera (ya que tus datos están bien etiquetados, no abuses de esto)
        degrees=10.0,
        fliplr=0.5
    )