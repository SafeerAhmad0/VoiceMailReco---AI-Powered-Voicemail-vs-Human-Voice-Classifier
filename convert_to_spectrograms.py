import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from pydub import AudioSegment
import tempfile

def convert_to_wav(audio_path):
    """Convert audio file to WAV format if it's not already"""
    if audio_path.lower().endswith('.wav'):
        return audio_path
        
    try:
        # Create a temporary file
        temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        temp_wav_path = temp_wav.name
        temp_wav.close()
        
        # Convert to WAV
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000)  # Set to 16kHz
        audio = audio.set_channels(1)        # Convert to mono
        audio.export(temp_wav_path, format='wav')
        return temp_wav_path
    except Exception as e:
        print(f"Error converting {audio_path} to WAV: {str(e)}")
        return None

def save_spectrogram(audio_path, out_path):
    # Convert to WAV if needed
    is_temp = not audio_path.lower().endswith('.wav')
    wav_path = convert_to_wav(audio_path) if is_temp else audio_path
    
    if not wav_path:
        return False
        
    try:
        y, sr = librosa.load(wav_path, sr=16000)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_DB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(2, 2))
        plt.axis('off')
        librosa.display.specshow(S_DB, sr=sr, cmap='magma')
        plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
    except Exception as e:
        print(f"Error creating spectrogram from {audio_path}: {str(e)}")
        return False
    finally:
        # Clean up temporary WAV file if we created one
        if is_temp and wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass

# Create necessary directories
os.makedirs('dataset/voicemail', exist_ok=True)
os.makedirs('dataset/human', exist_ok=True)
os.makedirs('spectrograms/voicemail', exist_ok=True)
os.makedirs('spectrograms/human', exist_ok=True)

print("Converting audio files to spectrograms...")
MAX_FILES_PER_CATEGORY = 1000  # Maximum number of files to process per category

for label in ['human', 'voicemail']:
    in_dir = f'dataset/{label}'
    out_dir = f'spectrograms/{label}'
    
    # Skip if no audio files are present
    if not os.path.exists(in_dir) or not os.listdir(in_dir):
        print(f"No files found in {in_dir}. Please add some audio files.")
        continue
    
    # Get list of audio files and limit to MAX_FILES_PER_CATEGORY
    audio_files = [f for f in os.listdir(in_dir) if f.lower().endswith(('.wav', '.mp3'))]
    audio_files = audio_files[:MAX_FILES_PER_CATEGORY]  # Take first 1000 files
    
    if not audio_files:
        print(f"No supported audio files found in {in_dir}.")
        continue
        
    print(f"\nProcessing {len(audio_files)} files from {in_dir}...")
    processed_count = 0
    
    for fname in audio_files:
        in_file = os.path.join(in_dir, fname)
        out_file = os.path.join(out_dir, os.path.splitext(fname)[0] + '.png')
        try:
            if save_spectrogram(in_file, out_file):
                processed_count += 1
                if processed_count % 100 == 0:  # Print progress every 100 files
                    print(f"Processed {processed_count}/{len(audio_files)} files...")
        except Exception as e:
            print(f"Error processing {in_file}: {str(e)}")
    
    print(f"Completed processing {processed_count} files from {in_dir}")

print("\nSpectrogram conversion complete!")
