# REQUIREMENTS ──────────────────────────────────────────────
# pip install librosa matplotlib tensorflow pillow numpy

import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from glob import glob

def train_model():
    """Train the voicemail/human classifier model."""
    # Create spectrograms from audio files
    for lbl in ["human", "voicemail"]:
        os.makedirs(f"spectrograms/{lbl}", exist_ok=True)
        for wav in glob(f"dataset/{lbl}/*.wav"):
            png = f"spectrograms/{lbl}/{os.path.basename(wav).replace('.wav', '.png')}"
            if not os.path.exists(png):
                # Convert audio to mel-spectrogram
                y, sr = librosa.load(wav, sr=16000)
                S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
                S_db = librosa.power_to_db(S, ref=np.max)

                # Save as image
                plt.figure(figsize=(1.28, 1.28), dpi=100)
                plt.axis('off')
                plt.imshow(S_db, cmap='magma', aspect='auto')
                plt.tight_layout(pad=0)
                plt.savefig(png, bbox_inches="tight", pad_inches=0)
                plt.close()

    # Data augmentation and loading
    datagen = ImageDataGenerator(
        rescale=1.0/255,
        validation_split=0.2,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    train_ds = datagen.flow_from_directory(
        "spectrograms",
        target_size=(128, 128),
        batch_size=16,
        class_mode="binary",
        subset="training"
    )

    val_ds = datagen.flow_from_directory(
        "spectrograms",
        target_size=(128, 128),
        batch_size=16,
        class_mode="binary",
        subset="validation"
    )

    # Define and compile the model
    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation="relu"),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation="relu"),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    
    # Train the model
    print("Starting model training...")
    history = model.fit(
        train_ds, 
        epochs=15, 
        validation_data=val_ds,
        callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
    )
    
    # Save the trained model
    model.save("cnn_voicemail_human.h5")
    print("\nModel training completed and saved as 'cnn_voicemail_human.h5'")
    
    return model

if __name__ == "__main__":
    train_model()
