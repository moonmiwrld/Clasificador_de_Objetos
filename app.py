# 3. Crear el archivo de la aplicación interactiva app.py
app_content = """import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import time

st.set_page_config(page_title="Detector de Documentos Inteligente", layout="centered")
st.title("📝 Detector Inteligente de Documentos y Objetos")
st.write("Sube una foto para analizarla en tiempo real con YOLOv8s optimizado.")

# Diccionario de traducción
TRADUCCION = {
    'person': 'Persona', 'backpack': 'Mochila', 'umbrella': 'Paraguas', 'handbag': 'Bolso', 
    'tie': 'Corbata', 'bottle': 'Botella', 'cup': 'Taza', 'chair': 'Silla', 
    'tv': 'Televisor', 'laptop': 'Laptop', 'mouse': 'Mouse', 'remote': 'Control remoto', 
    'keyboard': 'Teclado', 'cell phone': 'Celular', 'book': 'Libro / Documento', 'clock': 'Reloj'
}

@st.cache_resource
def cargar_modelo():
    return YOLO('yolov8s.pt')

try:
    model = cargar_modelo()
    st.success("¡Modelo YOLOv8s cargado correctamente!")
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")

archivo_subido = st.file_uploader("Selecciona una imagen...", type=["jpg", "jpeg", "png"])

if archivo_subido is not None:
    # Leer imagen de manera segura
    image = Image.open(archivo_subido)
    img_array = np.array(image)
    
    # Convertir a formato OpenCV BGR
    frame = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Ejecutar inferencia
    resultados = model(frame, conf=0.45)[0]
    
    # Dibujar resultados
    detecciones = []
    for box in resultados.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        clase_en = model.names[int(box.cls[0])]
        nombre = TRADUCCION.get(clase_en, clase_en)
        conf = float(box.conf[0])
        
        detecciones.append({
            'Objeto': nombre,
            'Confianza': f"{conf*100:.1f}%"
        })
        
        # Dibujar cuadro
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, f"{nombre} {conf*100:.0f}%", (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    # Mostrar imagen procesada
    img_mostrar = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    st.image(img_mostrar, caption="Resultado del Análisis", use_column_width=True)
    
    if detecciones:
        st.subheader("📊 Elementos Encontrados")
        st.dataframe(pd.DataFrame(detecciones))
    else:
        st.info("No se detectaron objetos con el nivel de confianza establecido.")
"""

with open('app.py', 'w') as f:
    f.write(app_content)
print("✅ Aplicación de Streamlit app.py generada con éxito.")
