import os
import librosa
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

def audio_to_melspec_png(wav_path, png_path, sr=16000, n_mels=128):
    """Convert audio file to mel-spectrogram and save as PNG."""
    y, _ = librosa.load(wav_path, sr=sr)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    S_db = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(1.28, 1.28), dpi=100)  # =128×128 px
    plt.axis('off')
    plt.imshow(S_db, cmap='magma', aspect='auto')
    plt.tight_layout(pad=0)
    plt.savefig(png_path, bbox_inches="tight", pad_inches=0)
    plt.close()

def predict_audio(model, wav_path, threshold=0.5):
    """Predict if audio is voicemail or human."""
    # Convert to temporary PNG
    temp_png = "_temp_spec.png"
    audio_to_melspec_png(wav_path, temp_png)
    
    # Load and preprocess the spectrogram
    img = load_img(temp_png, target_size=(128, 128))
    x = img_to_array(img) / 255.0
    
    # Make prediction
    pred = model.predict(x[np.newaxis, ...])[0][0]
    
    # Clean up
    if os.path.exists(temp_png):
        os.remove(temp_png)
    
    return "voicemail" if pred >= threshold else "human", float(pred)

def main():
    # Load the pre-trained model
    model_path = "cnn_voicemail_human.h5"
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        return
    
    try:
        model = load_model(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    while True:
        print("\n=== VoiceMail vs Human Classifier ===")
        print("1. Test an audio file")
        print("2. Exit")
        
        choice = input("Enter your choice (1-2): ").strip()
        
        if choice == '1':
            audio_path = input("Enter path to audio file: ").strip('"').strip()
            if not os.path.exists(audio_path):
                print(f"Error: File '{audio_path}' not found!")
                continue
                
            print("\nProcessing audio file...")
            try:
                result, confidence = predict_audio(model, audio_path)
                print(f"\nPrediction: {result.upper()}")
                print(f"Confidence: {confidence*100:.2f}%")
            except Exception as e:
                print(f"Error processing file: {e}")
                
        elif choice == '2':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
