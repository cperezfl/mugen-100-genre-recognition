# Clasificación de Géneros Musicales con Deep Learning (MUGEN-100) 🎵

## Descripción del Proyecto
Este proyecto implementa una solución completa de Deep Learning para la clasificación de géneros musicales, abarcando desde el preprocesamiento de audio hasta el despliegue de una aplicación web interactiva.

Utilizando una **Red Neuronal Convolucional (CNN)** construida en **PyTorch**, el modelo es capaz de distinguir patrones sonoros complejos transformando el audio en representaciones visuales (Espectrogramas/MFCCs).

## 📊 Dataset: MUGEN-100
Para este proyecto se utilizó el **MUGEN-100 (Massive Universal Genre Ensemble)**.
* **Fuente:** [Kaggle - MUGEN-100 Dataset](https://www.kaggle.com/datasets/bffdolls/mugen-100)
* **Descripción:** Un dataset robusto que incluye una amplia diversidad de géneros musicales, lo que presenta un desafío significativo para la clasificación automática debido a la complejidad y matices entre categorías.

## 🚀 Aplicación Web (Streamlit)
Además del modelado, se desarrolló una interfaz gráfica para probar el modelo en el mundo real.

![Streamlit Demo](images/streamlit_demo.png)
*(Interfaz de la aplicación donde el usuario puede subir un archivo .wav y ver la predicción)*

### Características de la App:
* Carga de archivos de audio (`.wav`).
* Visualización de la forma de onda del audio.
* **Inferencia en tiempo real:** El modelo procesa el audio y predice el género con su porcentaje de confianza.

## 📂 Estructura del Repositorio

1.  **`Music_Genre_Preprocessing.ipynb`**:
    * Limpieza del dataset MUGEN-100.
    * Extracción de características **MFCC**.
    * Normalización y Split (Train/Val/Test).

2.  **`mugen_training.ipynb`**:
    * Definición de la arquitectura CNN.
    * Entrenamiento con optimización Adam y CrossEntropy.
    * Evaluación de métricas (F1-Score, Accuracy).

3.  **`app.py`** (Streamlit):
    * Código fuente de la aplicación web para despliegue del modelo.

## 🛠️ Tecnologías
* **Python 3.8+**
* **PyTorch** (Core de Deep Learning)
* **Streamlit** (Interfaz Web)
* **Librosa** (Procesamiento de Audio)
* **NumPy / Pandas** (Data Science Stack)

## Ejecución Local
Para correr la aplicación de Streamlit localmente:

```bash
pip install -r requirements.txt
streamlit run app.py
