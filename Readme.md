#   Clasificador Inteligente de Plagas en Hojas de Maní

Este proyecto consiste en el desarrollo, entrenamiento y despliegue de una aplicación web basada en Inteligencia Artificial capaz de diagnosticar de manera automática 5 estados de salud en el cultivo de maní con un **92.69% de precisión** (*Test Accuracy*). 

La solución utiliza **Aprendizaje por Transferencia (Transfer Learning)** con la red neuronal de Google **MobileNetV2** y está desplegada en una interfaz interactiva con **Streamlit**.

---

##   Tabla de Contenidos
1. [Características Principales](#-características-principales)
2. [Estructura del Proyecto](#-estructura-del-proyecto)
3. [El Dataset](#-el-dataset)
4. [Arquitectura del Modelo y Entrenamiento](#-arquitectura-del-modelo-y-entrenamiento)
5. [Rendimiento y Resultados](#-rendimiento-y-resultados)
6. [Instalación y Uso Local](#-instalación-y-uso-local)
7. [Tecnologías Utilizadas](#-tecnologías-utilizadas)

---

##   Características Principales
* **Diagnóstico en Tiempo Real:** Subí una foto propia o utilizá la galería de muestras integrada para obtener un resultado inmediato.
* **Modelo Liviano y Eficiente:** Optimizado para ejecutarse rápidamente en CPU utilizando MobileNetV2 (tamaño del modelo: ~9 MB).
* **Análisis Probabilístico:** No solo arroja un veredicto, sino que despliega las probabilidades estimadas para cada una de las 5 clases mediante barras de progreso interactivas.

---

##   Estructura del Proyecto

```text
├── muestras/               # Carpeta con imágenes de muestra para la galería rápida
├── venv/                   # Entorno virtual de Python (omitido en Git)
├── .gitignore              # Archivos y carpetas excluidos del repositorio
├── app.py                  # Código frontend y lógica de predicción con Streamlit
├── modelo_plagas_mani.h5   # El "cerebro" del modelo entrenado (pesos y arquitectura)
├── README.md               # Documentación del proyecto (este archivo)
└── requirements.txt        # Dependencias de Python necesarias para el servidor
```
El Dataset
El modelo fue entrenado utilizando un dataset especializado que consta de 1720 imágenes de hojas de maní distribuidas en 5 categorías:

Clase (Etiqueta Original),Diagnóstico en Español,Cantidad de Imágenes
HEALTHY,Sana,600
ALTERNARIA LEAF SPOT,Mancha por Alternaria,450
LEAF SPOT (EARLY/LATE),Manchas Foliares (Temprana/Tardía),450
RUST,Roya,120
ROSETTE,Roseta (Virus),100

Distribución del Dataset para Validación Científica
Para evitar el sobreajuste (overfitting) y garantizar un modelo robusto para el mundo real, barajamos y dividimos los datos de forma proporcional en tres grupos independientes:

Entrenamiento (70% - 1204 imágenes): Utilizado para ajustar los pesos del modelo.

Validación (15% - 256 imágenes): Utilizado para monitorear el progreso durante las épocas.

Prueba / Test (15% - 288 imágenes): Un conjunto de fotos "vírgenes" que el modelo jamás vio y que se usó exclusivamente para el examen final de rendimiento.

Arquitectura del Modelo y Entrenamiento
En lugar de diseñar una red neuronal convolucional (CNN) compleja desde cero, se implementó Aprendizaje por Transferencia:

Extractor de Características (Base): Se utilizó la arquitectura MobileNetV2 preentrenada con el dataset ImageNet (millones de imágenes cotidianas). Se congelaron sus capas base (2.2 millones de parámetros) para mantener intacto su conocimiento sobre detección de bordes, texturas, luces y formas geométricas básicas.

Cabeza de Clasificación: Se acopló una capa de Global Average Pooling, una capa de regularización Dropout (20%) para prevenir sobreajuste y una capa de salida Dense de 5 neuronas con función de activación Softmax para la distribución de probabilidades.

Optimización: El entrenamiento se realizó en Google Colab utilizando una GPU T4, optimizador Adam y la función de pérdida Sparse Categorical Crossentropy a lo largo de 10 épocas. El volumen de parámetros entrenables se redujo a solo 6,405.

Rendimiento y Resultados
Durante la evaluación científica estricta en el conjunto de pruebas independientes (Test set), el modelo arrojó métricas excelentes:

Precisión en el Examen Final (Test Accuracy): 92.69%

Pérdida en el Examen Final (Test Loss): 0.2113

Nota técnica: Una precisión superior al 92% en un conjunto de prueba totalmente aislado garantiza que el modelo tiene una excelente capacidad de generalización y está listo para ser utilizado en condiciones de campo reales.

Instalación y Uso Local
Si deseas clonar este repositorio y ejecutarlo en tu computadora, sigue estos pasos:

1. Clonar el repositorio

git clone [https://github.com/fabi-57-ana/detector-plagas-mani.git]

2. Configurar el Entorno Virtual

# Crear entorno virtual
python -m venv venv

# Activar entorno
# En Windows:
.\venv\Scripts\activate
# En Mac/Linux:
source venv/bin/activate

3. Instalar dependencias

pip install -r requirements.txt

4. Lanzar la aplicación

streamlit run app.py

Automáticamente se abrirá una pestaña en tu navegador en http://localhost:8501 mostrando la interfaz de diagnóstico.

Tecnologías Utilizadas
Python - Lenguaje principal de desarrollo.

TensorFlow & Keras - Diseño, entrenamiento y exportación de la red neuronal.

MobileNetV2 - Modelo base preentrenado de Google para visión por computadora eficiente.

Streamlit - Framework para la creación de la interfaz web interactiva.

Pillow (PIL) & NumPy - Preprocesamiento y manipulación matemática de imágenes.

Google Colab - Entorno en la nube y aceleración por GPU para la fase de entrenamiento.