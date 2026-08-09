# CodeAlpha_EmotionRecognition 🎙️😃😢😡

**CodeAlpha Machine Learning Internship — Task 2**
Speech Emotion Recognition using MFCC features + CNN-LSTM deep learning model.

---

## 📌 Objective
Recognize human emotions (happy, sad, angry, fearful, disgust, surprised, neutral, calm) from raw speech audio using deep learning and speech signal processing.

## 🧠 Approach
1. **Feature Extraction** — MFCC (Mel-Frequency Cepstral Coefficients), Chroma, and Mel-Spectrogram features are extracted from each audio clip using `librosa`.
2. **Model** — A hybrid **CNN + LSTM** neural network (Conv1D layers for local pattern extraction + LSTM layers for temporal dependencies).
3. **Evaluation** — Accuracy, classification report (Precision/Recall/F1), and a confusion matrix.

## 📂 Project Structure
```
CodeAlpha_EmotionRecognition/
├── data/                     # Put the RAVDESS dataset here (Actor_01 ... Actor_24)
├── models/                   # Trained model, scaler, label encoder, plots (created after training)
├── src/
│   ├── feature_extraction.py # MFCC/Chroma/Mel feature extraction + dataset loader
│   ├── train_model.py        # Trains the CNN-LSTM model
│   └── predict.py            # Predicts emotion for a single new audio file
├── app.py                    # Streamlit GUI for visual demo (waveform + prediction)
├── requirements.txt
└── README.md
```

## 📥 Dataset Setup
This project uses the **RAVDESS** dataset (recommended — free & well-labeled).

1. Download it from Zenodo: https://zenodo.org/record/1188976 (file: `Audio_Speech_Actors_01-24.zip`)
2. Extract it, and place the `Actor_01` ... `Actor_24` folders directly inside the `data/` folder:
   ```
   data/
   ├── Actor_01/
   │   ├── 03-01-01-01-01-01-01.wav
   │   └── ...
   ├── Actor_02/
   └── ...
   ```
   You can also use **TESS** or **EMO-DB** — just update `emotion_from_filename()` in
   `src/feature_extraction.py` to match that dataset's naming convention.

## ⚙️ Installation
```bash
python -m venv venv
source venv/bin/activate 
     # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Train the Model
```bash
cd src
python train_model.py --data_path ../data --epochs 60
```
This will:
- Extract features from every `.wav` file
- Train the CNN-LSTM model with early stopping
- Save `emotion_model.keras`, `scaler.pkl`, `label_encoder.pkl` in `models/`
- Save `training_history.png` and `confusion_matrix.png` in `models/`

## 🔮 Predict Emotion on a New Audio File
```bash
python predict.py --file path/to/your_audio.wav
```
Example output:
```
Predicted Emotion: HAPPY

Confidence per class:
  happy     : 87.42%
  surprised :  6.15%
  neutral   :  3.20%
  ...
```

## 🖥️ Visual Demo App (Streamlit GUI)
Instead of just terminal output, you get a proper visual interface — perfect for
your LinkedIn demo video:

```bash
streamlit run app.py
```

This opens a browser window where you can:
- Upload any `.wav` file
- See its waveform
- Get the predicted emotion (with emoji) and a confidence bar chart for every class

> ⚠️ Make sure you've trained the model first (`python src/train_model.py ...`) —
> the app loads `models/emotion_model.keras`, `models/scaler.pkl`, and
> `models/label_encoder.pkl`, which are only created after training.

## 📊 Results
After training on RAVDESS (8 emotion classes), this architecture typically achieves
**~65–75% test accuracy** — reasonable given RAVDESS's small size (~1,440 clips) and
number of classes. You can improve accuracy by:
- Using data augmentation (pitch shift, noise injection, time stretch)
- Adding more datasets (TESS, EMO-DB) to increase training data
- Reducing to fewer emotion classes (e.g., happy/sad/angry/neutral only)
- Trying a Bidirectional LSTM or adding an attention layer

## 🛠️ Tech Stack
- Python, NumPy, Pandas
- Librosa (audio processing)
- TensorFlow / Keras (CNN + LSTM)
- Scikit-learn (preprocessing, metrics)
- Matplotlib / Seaborn (visualization)

## 📝 Submission Checklist (per CodeAlpha instructions)
- [ ] Push this project to GitHub as **`CodeAlpha_EmotionRecognition`**
- [ ] Record a short video explaining the project and post it on LinkedIn, tagging **@CodeAlpha**
- [ ] Include the GitHub repo link in the LinkedIn post
- [ ] Submit the task via the CodeAlpha submission form (shared in WhatsApp group)

---
*Built for the CodeAlpha Machine Learning Internship — Task 2: Emotion Recognition from Speech.*
