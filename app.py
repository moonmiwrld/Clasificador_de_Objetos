import streamlit as st
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import time

st.set_page_config(page_title="Detector de Documentos Inteligente", layout="centered")
st.title("📝 Detector Inteligente de Documentos y Objetos")
st.write("Sube una foto para analizarla en tiempo real con YOLOv8s de manera 100% autónoma y exportar tus resultados.")

TRADUCCION = {
    'person': 'Persona', 'backpack': 'Mochila', 'umbrella': 'Paraguas', 'handbag': 'Bolso',
    'tie': 'Corbata', 'bottle': 'Botella', 'cup': 'Taza', 'chair': 'Silla',
    'tv': 'Televisor', 'laptop': 'Laptop', 'mouse': 'Mouse', 'remote': 'Control remoto',
    'keyboard': 'Teclado', 'cell phone': 'Celular', 'book': 'Libro / Documento', 'clock': 'Reloj'
}

if 'historial' not in st.session_state:
    st.session_state.historial = []

@st.cache_resource
def cargar_modelo():
    return YOLO('yolov8s.pt')

try:
    model = cargar_modelo()
    st.success("¡Modelo YOLOv8s cargado correctamente de forma interna!")
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")

archivo_subido = st.file_uploader("Selecciona una imagen...", type=["jpg", "jpeg", "png"])

if archivo_subido is not None:
    image = Image.open(archivo_subido).convert("RGB")
    ancho, alto = image.size
    dibujo = ImageDraw.Draw(image)
    try:
        fuente = ImageFont.load_default()
    except Exception:
        fuente = None

    resultados = model(image, conf=0.45)[0]
    detecciones_actuales = []
    if resultados.boxes is not None:
        for box in resultados.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            clase_en = model.names[int(box.cls[0])]
            nombre = TRADUCCION.get(clase_en, clase_en)
            conf = float(box.conf[0])

            detecciones_actuales.append({
                'Fecha/Hora': time.strftime("%Y-%m-%d %H:%M:%S"),
                'Objeto': nombre,
                'Confianza': f"{conf*100:.1f}%"
            })

            dibujo.rectangle([x1, y1, x2, y2], outline="#00FF00", width=4)
            texto_tag = f"{nombre} {conf*100:.0f}%"
            dibujo.rectangle([x1, max(0, y1 - 20), x1 + 150, y1], fill="#00FF00")
            dibujo.text((x1 + 5, max(0, y1 - 18)), texto_tag, fill="#000000", font=fuente)

    st.image(image, caption="Resultado del Análisis", use_container_width=True)

    if detecciones_actuales:
        st.subheader("📊 Elementos Detectados")
        df_actual = pd.DataFrame(detecciones_actuales)
        st.dataframe(df_actual)
        for det in detecciones_actuales:
            st.session_state.historial.append(det)
    else:
        st.info("No se detectaron objetos con el nivel de confianza establecido.")

if st.session_state.historial:
    st.subheader("📂 Historial de Detecciones Acumulado")
    df_historial = pd.DataFrame(st.session_state.historial)
    st.dataframe(df_historial)
    csv_data = df_historial.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Historial como CSV",
        data=csv_data,
        file_name="historial_detecciones.csv",
        mime="text/csv"
    )
