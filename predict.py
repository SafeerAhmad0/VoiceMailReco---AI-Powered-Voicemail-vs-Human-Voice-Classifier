import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def save_spectrogram(audio_path, out_path):
    """Convert audio file to spectrogram"""
    try:
        y, sr = librosa.load(audio_path, sr=16000)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_DB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(2, 2))
        plt.axis('off')
        librosa.display.specshow(S_DB, sr=sr, cmap='magma')
        plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
    except Exception as e:
        print(f"Error processing {audio_path}: {str(e)}")
        return False

def predict_audio(file_path, model):
    """Predict if audio is voicemail or human"""
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return
        
    temp_img = "temp_spectrogram.png"
    
    # Create spectrogram
    if not save_spectrogram(file_path, temp_img):
        return
    
    try:
        # Load and preprocess the spectrogram
        img = load_img(temp_img, target_size=(128, 128))
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        
        # Make prediction
        pred = model.predict(x, verbose=0)[0][0]
        confidence = max(pred, 1 - pred)
        
        # Print results
        print("\n" + "="*50)
        print(f"File: {os.path.basename(file_path)}")
        print("-"*50)
        print(f"Prediction: {'VOICEMAIL' if pred > 0.5 else 'HUMAN'}")
        print(f"Confidence: {confidence*100:.2f}%")
        print(f"Raw Score: {pred:.4f}")
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
    finally:
        # Clean up temporary file
        if os.path.exists(temp_img):
            os.remove(temp_img)

def save_results_to_file(results, output_file='prediction_results.txt'):
    """Save prediction results to a text file with statistics"""
    if not results:
        return
        
    # Calculate statistics
    total_files = len(results)
    correct_predictions = sum(1 for r in results if r['correct'])
    avg_confidence = sum(r['confidence'] for r in results) / total_files            
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write(f"{'Filename':<50} | {'Prediction':<10}  {'Confidence':<10} | {'Correct'}\n")
        f.write('-' * 110 + '\n')
        
        # Write each result
        for result in results:
            correct_str = '✓' if result['correct'] else '✗'
            f.write(f"{result['filename']:<50} | {result['prediction']:<10}  {result['confidence']*100:>8.2f}% | {correct_str}\n")
        
        # Write statistics
        f.write('\n' + '=' * 50 + '\n')
        f.write(f"Total Files: {total_files}\n")
        f.write(f"Average Confidence: {avg_confidence*100:.2f}%\n")
        f.write('=' * 50 + '\n')
    
    print(f"\nResults saved to {output_file}")

def main():
    # Load the trained model
    model_path = 'model/cnn_model.h5'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first by running 'python train_cnn.py'")
        return
    
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)
    
    # Store all predictions
    all_results = []
    
    # Example usage
    while True:
        print("\nVoicemail vs Human Classifier")
        print("-"*30)
        print("1. Test a single audio file")
        print("2. Test all files in a directory")
        print("3. Save results and exit")
        print("4. Exit without saving")
        
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == '1':
            file_path = input("\nEnter path to audio file: ").strip('"')
            if os.path.exists(file_path):
                # Get actual label from directory structure if possible
                actual = 'unknown'
                if 'voicemail' in file_path.lower():
                    actual = 'voicemail'
                elif 'human' in file_path.lower():
                    actual = 'human'
                    
                prediction, confidence = predict_audio(file_path, model, verbose=True)
                all_results.append({
                    'filename': os.path.basename(file_path),
                    'prediction': prediction,
                    'actual': actual,
                    'confidence': confidence,
                    'correct': actual in ['unknown', prediction.lower()]
                })
            else:
                print("Error: File not found.")
                
        elif choice == '2':
            dir_path = input("\nEnter directory path containing audio files: ").strip('"')
            output_file = input("Enter output file name (default: prediction_results.txt): ").strip()
            output_file = output_file if output_file else 'prediction_results.txt'
            
            if os.path.isdir(dir_path):
                results = []
                for root, _, files in os.walk(dir_path):
                    for file in files:
                        if file.lower().endswith(('.wav', '.mp3')):
                            file_path = os.path.join(root, file)
                            # Determine actual label from directory name
                            actual = 'unknown'
                            if 'voicemail' in root.lower():
                                actual = 'voicemail'
                            elif 'human' in root.lower():
                                actual = 'human'
                                
                            try:
                                prediction, confidence = predict_audio(file_path, model, verbose=False)
                                results.append({
                                    'filename': os.path.relpath(file_path, dir_path),
                                    'prediction': prediction,
                                    'actual': actual,
                                    'confidence': confidence,
                                    'correct': actual in ['unknown', prediction.lower()]
                                })
                                print(f"Processed: {file} - {prediction} ({confidence*100:.1f}%)")
                            except Exception as e:
                                print(f"Error processing {file}: {str(e)}")
                
                all_results.extend(results)
                save_results_to_file(results, output_file)
            else:
                print("Error: Directory not found.")
                
        elif choice == '3':
            if all_results:
                output_file = input("\nEnter output file name (default: prediction_results.txt): ").strip()
                output_file = output_file if output_file else 'prediction_results.txt'
                save_results_to_file(all_results, output_file)
            else:
                print("No results to save.")
            print("Goodbye!")
            break
            
        elif choice == '4':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice. Please try again.")

def predict_audio(file_path, model, verbose=True):
    """Predict if audio is voicemail or human"""
    if not os.path.exists(file_path):
        if verbose:
            print(f"Error: File not found: {file_path}")
        return None, 0.0
        
    temp_img = "temp_spectrogram.png"
    
    # Create spectrogram
    if not save_spectrogram(file_path, temp_img):
        return None, 0.0
    
    try:
        # Load and preprocess the spectrogram
        img = load_img(temp_img, target_size=(128, 128))
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        
        # Make prediction
        pred = model.predict(x, verbose=0)[0][0]
        confidence = max(pred, 1 - pred)
        prediction = 'Voicemail' if pred > 0.5 else 'Human'
        
        if verbose:
            print("\n" + "="*50)
            print(f"File: {os.path.basename(file_path)}")
            print("-"*50)
            print(f"Prediction: {prediction}")
            print(f"Confidence: {confidence*100:.2f}%")
            print("="*50 + "\n")
        
        return prediction, confidence
        
    except Exception as e:
        if verbose:
            print(f"Error during prediction: {str(e)}")
        return None, 0.0
    finally:
        # Clean up temporary file
        if os.path.exists(temp_img):
            try:
                os.remove(temp_img)
            except:
                pass

if __name__ == "__main__":
    main()
