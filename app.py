import gradio as gr
import librosa
import numpy as np
import joblib

# --- 1. Load trained Random Forest model ---
model = joblib.load("music_genre_rf_model.pkl")
genres = ["classical", "hiphop", "rock"]

# --- 2. Function to preprocess audio and predict ---
def predict_genre(file_path):
    y_audio, sr = librosa.load(file_path, duration=30)
    mfccs = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=20)
    mfccs_mean = np.mean(mfccs.T, axis=0)  # 20-dim feature vector
    mfccs_mean = mfccs_mean.reshape(1, -1)  # reshape for sklearn
    pred = model.predict(mfccs_mean)[0]
    pred_proba = model.predict_proba(mfccs_mean)[0]
    confidence = pred_proba[genres.index(pred)]
    return f"{pred} ({confidence*100:.2f}%)"

# --- 3. Gradio Interface ---
iface = gr.Interface(
    fn=predict_genre,
    inputs=gr.Audio(sources=["upload"], type="filepath"),
    outputs="text",
    title="Music Genre Classifier",
    description="Upload a WAV file and get the predicted music genre (classical, hiphop, rock)."
)

iface.launch()