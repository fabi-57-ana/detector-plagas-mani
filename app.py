import os
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

# ==========================================
# 1. CONFIGURACIÓN DE LA PÁGINA (ESTÉTICA)
# ==========================================
st.set_page_config(
    page_title="Detector de Plagas en Maní",
    page_icon="🌱",
    layout="wide"  # Diseña la app usando todo el ancho de la pantalla
)

st.title("🌱 Clasificador Inteligente de Plagas en Hojas de Maní")
st.write("Carga una imagen o selecciona una de nuestras muestras para obtener un diagnóstico en tiempo real.")

# ==========================================
# 2. CARGAR EL MODELO ENTRENADO (.h5)
# ==========================================
# st.cache_resource evita que el modelo se vuelva a cargar con cada clic,
# haciendo que la aplicación responda al instante.
@st.cache_resource
def cargar_modelo():
    model_path = 'modelo_plagas_mani.h5'
    return tf.keras.models.load_model(model_path)

# Cargamos el cerebro de nuestra IA
with st.spinner("Cargando el cerebro de la IA..."):
    model = cargar_modelo()

# Definimos las clases exactamente en el mismo orden que las entrenamos
clases = ['ALTERNARIA LEAF SPOT', 'HEALTHY', 'LEAF SPOT (EARLY AND LATE)', 'ROSETTE', 'RUST']

# ==========================================
# 3. INTERFAZ: DISEÑO DE DOS COLUMNAS
# ==========================================
# Dividimos la pantalla en dos: Izquierda para seleccionar/subir fotos, Derecha para el resultado
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📸 Selección de Imagen")
    
    # Buscamos si hay imágenes dentro de la carpeta 'muestras'
    ruta_muestras = "muestras"
    imagenes_muestra = []
    if os.path.exists(ruta_muestras):
        imagenes_muestra = [f for f in os.listdir(ruta_muestras) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # Ofrecemos dos opciones al usuario: Carrusel/Selector o Subir archivo propio
    metodo_carga = st.radio("¿Cómo quieres cargar la imagen?", ["Galería de muestras", "Subir mi propia foto"])
    
    imagen_para_analizar = None
    
    if metodo_carga == "Galería de muestras" and len(imagenes_muestra) > 0:
        # Esto actúa como nuestro "carrusel" de selección rápida
        seleccion = st.selectbox("Elige una hoja de la galería:", imagenes_muestra)
        ruta_completa = os.path.join(ruta_muestras, seleccion)
        imagen_para_analizar = Image.open(ruta_completa)
        st.image(imagen_para_analizar, caption=f"Muestra seleccionada: {seleccion}", use_container_width=True)
    
    elif metodo_carga == "Galería de muestras" and len(imagenes_muestra) == 0:
        st.info("💡 Tip: Para usar la galería rápida, guarda imágenes dentro de una carpeta llamada 'muestras'.")
        # Forzar a usar el uploader si la carpeta está vacía
        subidor = st.file_uploader("Arrastra o selecciona una foto de tu dispositivo:", type=["jpg", "jpeg", "png"])
        if subidor is not None:
            imagen_para_analizar = Image.open(subidor)
            st.image(imagen_para_analizar, caption="Foto subida", use_container_width=True)
            
    else:
        # Subidor manual de archivos
        subidor = st.file_uploader("Arrastra o selecciona una foto de tu dispositivo:", type=["jpg", "jpeg", "png"])
        if subidor is not None:
            imagen_para_analizar = Image.open(subidor)
            st.image(imagen_para_analizar, caption="Foto subida", use_container_width=True)

# ==========================================
# 4. PROCESAMIENTO Y DIAGNÓSTICO
# ==========================================
with col2:
    st.header("📊 Diagnóstico del Modelo")
    
    if imagen_para_analizar is not None:
        # Mostramos un botón para iniciar el análisis
        if st.button("🔍 Iniciar Diagnóstico"):
            with st.spinner("La IA está analizando la hoja..."):
                # 1. Preprocesar la imagen (tal cual como en Colab)
                img_redimensionada = imagen_para_analizar.resize((224, 224))
                img_array = np.array(img_redimensionada)
                
                # Nos aseguramos de tener 3 canales (RGB) y no 4 (RGBA de algunas imágenes png)
                if img_array.shape[-1] == 4:
                    img_array = img_array[..., :3]
                
                img_array = np.expand_dims(img_array, axis=0) # Añadimos batch dimension
                
                # 2. Hacer la predicción
                predicciones = model.predict(img_array)
                idx_predicho = np.argmax(predicciones[0])
                plaga_predicha = clases[idx_predicho]
                confianza = predicciones[0][idx_predicho] * 100
                
                # 3. Mostrar el resultado de manera atractiva
                if plaga_predicha == "HEALTHY":
                    st.success(f"### 🎉 ESTADO: SANA\n**Nivel de Confianza:** {confianza:.2f}%")
                else:
                    st.error(f"### ⚠️ DETECTADO: {plaga_predicha}\n**Nivel de Confianza:** {confianza:.2f}%")
                
                st.write("---")
                st.write("**Detalle probabilístico de todas las plagas:**")
                
                # 4. Mostrar barra de progreso para cada plaga
                for idx, clase in enumerate(clases):
                    porcentaje = predicciones[0][idx]
                    st.write(f"**{clase}**")
                    st.progress(float(porcentaje))
                    st.write(f"Probabilidad: {porcentaje * 100:.2f}%")
    else:
        st.write("Esperando a que selecciones o subas una imagen en el panel izquierdo...")