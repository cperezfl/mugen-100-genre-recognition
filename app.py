import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import resnet18
import numpy as np
import librosa
import matplotlib.pyplot as plt
import os

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="MUGEN Genre Classifier", page_icon="🎵", layout="centered")

# --- DEFINICIÓN DEL MODELO (Igual que en tu Notebook) ---
class AudioResNet18(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Pesos en None porque cargaremos los nuestros
        self.model = resnet18(weights=None)
        
        # Cambiar conv1 a 1 canal (espectrograma en BN)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Cambiar capa final
        self.model.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.model(x)

# --- CARGA DE RECURSOS (Cached para velocidad) ---
@st.cache_resource
def load_resources():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Cargar lista de géneros
    if not os.path.exists("genres.npy"):
        st.error("❌ No se encontró el archivo 'genres.npy'.")
        return None, None, None
    
    genres = np.load("genres.npy", allow_pickle=True)
    
    # 2. Inicializar modelo
    model = AudioResNet18(num_classes=len(genres))
    
    # 3. Cargar pesos
    if not os.path.exists("ResNet18_MUGEN_best.pth"):
        st.error("❌ No se encontró el archivo de pesos 'ResNet18_MUGEN_best.pth'.")
        return None, None, None
        
    state_dict = torch.load("ResNet18_MUGEN_best.pth", map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model, genres, device

# --- PREPROCESAMIENTO (Igual que en tu Notebook) ---
def wav_to_melspec(audio_path):
    # Cargar audio (máximo 15 segundos)
    y, sr = librosa.load(audio_path, sr=None, duration=15)

    # Generar Mel Espectrograma
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        fmax=8000
    )
    
    S_db = librosa.power_to_db(S, ref=np.max)

    # Padding o recorte a 216 frames
    target_width = 216
    if S_db.shape[1] < target_width:
        S_db = np.pad(S_db, ((0,0), (0, target_width - S_db.shape[1])))
    else:
        S_db = S_db[:, :target_width]

    return S_db.astype(np.float32)

# --- INTERFAZ GRÁFICA ---
st.title("🎵 Clasificador de Géneros Musicales (MUGEN)")
st.write("Sube un archivo de audio `.wav` para predecir su género utilizando una red neuronal ResNet18.")

# Cargar modelo y géneros
model, genres, device = load_resources()

if model is not None:
    # Widget de subida
    uploaded_file = st.file_uploader("Sube tu archivo WAV", type=["wav"])

    if uploaded_file is not None:
        # Mostrar reproductor de audio
        st.audio(uploaded_file, format='audio/wav')
        
        # Botón para predecir
        if st.button("🔍 Predecir Género"):
            with st.spinner("Procesando audio..."):
                try:
                    # Guardar temporalmente el archivo para librosa
                    with open("temp_input.wav", "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # 1. Preprocesar
                    spec = wav_to_melspec("temp_input.wav")
                    
                    # 2. Visualizar Espectrograma
                    fig, ax = plt.subplots(figsize=(10, 3))
                    img = ax.imshow(spec, aspect='auto', origin='lower', cmap='magma')
                    plt.colorbar(img, ax=ax, format='%+2.0f dB')
                    plt.title('Mel-Espectrograma de Entrada')
                    st.pyplot(fig)

                    # 3. Preparar tensor (Batch, Channel, Freq, Time) -> (1, 1, 128, 216)
                    spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

                    # 4. Inferencia
                    with torch.no_grad():
                        outputs = model(spec_tensor)
                        probs = torch.nn.functional.softmax(outputs[0], dim=0)

                    # 5. Obtener Top 5
                    top5_prob, top5_catid = torch.topk(probs, 5)
                    
                    # Convertir a numpy para mostrar
                    top5_prob = top5_prob.cpu().numpy()
                    top5_indices = top5_catid.cpu().numpy()

                    # 6. Mostrar resultados
                    st.subheader("🏆 Resultados")
                    
                    # Género ganador
                    winner_genre = genres[top5_indices[0]]
                    winner_prob = top5_prob[0] * 100
                    st.success(f"Género Predicho: **{winner_genre}** ({winner_prob:.2f}%)")

                    # Gráfico de barras del Top 5
                    st.write("Top 5 Probabilidades:")
                    
                    top_genres = [genres[i] for i in top5_indices]
                    
                    # Crear gráfico bonito con Matplotlib
                    fig_res, ax_res = plt.subplots()
                    y_pos = np.arange(len(top_genres))
                    ax_res.barh(y_pos, top5_prob, align='center', color='skyblue')
                    ax_res.set_yticks(y_pos)
                    ax_res.set_yticklabels(top_genres)
                    ax_res.invert_yaxis()  # El mayor arriba
                    ax_res.set_xlabel('Probabilidad')
                    ax_res.set_title('Confianza del Modelo')
                    st.pyplot(fig_res)

                    # Limpiar archivo temporal
                    os.remove("temp_input.wav")

                except Exception as e:
                    st.error(f"Ocurrió un error al procesar el audio: {e}")