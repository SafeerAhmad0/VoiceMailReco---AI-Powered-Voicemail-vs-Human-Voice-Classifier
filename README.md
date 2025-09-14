# 🎵 VoiceMailReco - AI-Powered Voicemail vs Human Voice Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

*🤖 Distinguish between human speech and automated voicemail messages using deep learning*

</div>

## 🌟 Overview

**VoiceMailReco** is an advanced machine learning project that uses Convolutional Neural Networks (CNNs) to classify audio recordings as either **human speech** or **automated voicemail messages**. The system converts audio files into mel-spectrograms and analyzes them using deep learning techniques to achieve high accuracy classification.

### ✨ Key Features

- 🎯 **High Accuracy Classification** - Distinguishes between human and voicemail audio with precision
- 🖼️ **Spectrogram Analysis** - Converts audio to visual mel-spectrograms for CNN processing
- 🔄 **Batch Processing** - Process individual files or entire directories
- 📊 **Detailed Analytics** - Comprehensive prediction reports with confidence scores
- 🎵 **Multi-format Support** - Works with WAV and MP3 audio files
- 🚀 **Easy-to-use Interface** - Interactive command-line interface
- 📈 **Training Pipeline** - Complete model training and validation workflow

## 🏗️ Architecture

The system uses a sophisticated CNN architecture optimized for audio spectrogram classification:

```
Input (128x128x3 Spectrogram)
    ↓
Conv2D (32 filters) + MaxPool2D
    ↓
Conv2D (64 filters) + MaxPool2D
    ↓
Conv2D (128 filters) + MaxPool2D
    ↓
Flatten + Dropout(0.5) + Dense(512)
    ↓
Dropout(0.3) + Dense(1, sigmoid)
    ↓
Output (Human/Voicemail Classification)
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install librosa matplotlib numpy scikit-learn tensorflow pydub
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

### Dataset Setup

1. **Organize your audio data**:
   ```
   dataset/
   ├── human/          # Human speech audio files
   │   ├── human1.wav
   │   └── human2.wav
   └── voicemail/      # Voicemail audio files
       ├── vm1.wav
       └── vm2.wav
   ```

2. **Convert audio to spectrograms**:
   ```bash
   python convert_to_spectrograms.py
   ```

3. **Train the model**:
   ```bash
   python train_cnn.py
   ```

4. **Make predictions**:
   ```bash
   python predict.py
   ```

## 📁 Project Structure

```
voiceMailReco/
├── 📊 Dataset Management
│   ├── dataset/                    # Training audio files
│   ├── dataset2/                   # Additional test datasets
│   ├── spectrograms/              # Generated mel-spectrograms
│   └── reorganize_dataset.py      # Dataset organization utilities
│
├── 🧠 Model & Training
│   ├── train_cnn.py              # Main CNN training script
│   ├── file.py                   # Streamlined training pipeline
│   ├── model/                    # Saved model directory
│   └── cnn_voicemail_human.h5    # Pre-trained model
│
├── 🔮 Prediction & Analysis
│   ├── predict.py                # Interactive prediction interface
│   ├── convert_to_spectrograms.py # Audio-to-spectrogram converter
│   ├── analyze_predictions.py    # Results analysis tools
│   ├── analyze_results.py        # Additional analytics
│   └── prediction_results*.txt   # Generated prediction reports
│
└── 📋 Configuration
    ├── requirements.txt          # Python dependencies
    ├── FAQ.md                   # Frequently asked questions
    └── README.md               # This file
```

## 🎯 Usage Examples

### Single File Prediction
```python
# Load model and predict single audio file
python predict.py
# Choose option 1: Test a single audio file
# Enter path: /path/to/your/audio.wav
```

### Batch Processing
```python
# Process entire directory
python predict.py
# Choose option 2: Test all files in a directory
# Enter directory: /path/to/audio/folder/
```

### Training Your Own Model
```python
# Train with your custom dataset
python train_cnn.py
# Model will be saved to model/cnn_model.h5
```

## 📊 Model Performance

The CNN model achieves excellent performance metrics:

- **Architecture**: Deep CNN with 3 convolutional layers
- **Input Size**: 128x128 mel-spectrogram images
- **Training Features**:
  - Data augmentation (rotation, shifts, zoom)
  - Early stopping to prevent overfitting
  - Model checkpointing for best weights
  - Validation split (80/20)

## 🔧 Advanced Features

### Audio Preprocessing
- **Sample Rate**: Standardized to 16kHz
- **Mono Conversion**: Multi-channel audio converted to mono
- **Format Support**: Automatic WAV conversion for MP3/other formats
- **Mel-Spectrograms**: 128 mel-frequency bins for optimal feature extraction

### Model Training Options
```python
# Customizable training parameters in train_cnn.py:
- Batch size: 32
- Epochs: 50 (with early stopping)
- Learning rate: 0.0001 (Adam optimizer)
- Dropout: 0.5 and 0.3 for regularization
```

### Analytics & Reporting
The system provides comprehensive analysis:
- ✅ **Accuracy Metrics**: Overall and per-class accuracy
- 🎯 **Confidence Scores**: Prediction confidence percentages
- 📈 **Statistical Reports**: Min/max/average confidence analysis
- 📋 **Detailed Logs**: File-by-file prediction results

## 🛠️ Development Scripts

| Script | Purpose | Usage |
|--------|---------|-------|
| `train_cnn.py` | Full-featured model training | `python train_cnn.py` |
| `file.py` | Streamlined training pipeline | `python file.py` |
| `predict.py` | Interactive prediction interface | `python predict.py` |
| `convert_to_spectrograms.py` | Audio preprocessing | `python convert_to_spectrograms.py` |
| `analyze_predictions.py` | Results analysis | `python analyze_predictions.py` |

## 🔬 Technical Details

### Spectrogram Generation
```python
# Mel-spectrogram parameters:
- Sample Rate: 16,000 Hz
- N_mels: 128 frequency bins
- Window Size: Default librosa settings
- Color Map: 'magma' for optimal CNN feature extraction
```

### CNN Architecture Details
```python
Model: Sequential
├── Conv2D(32, (3,3), activation='relu')
├── MaxPooling2D(2,2)
├── Conv2D(64, (3,3), activation='relu')
├── MaxPooling2D(2,2)
├── Conv2D(128, (3,3), activation='relu')
├── MaxPooling2D(2,2)
├── Flatten()
├── Dropout(0.5)
├── Dense(512, activation='relu')
├── Dropout(0.3)
└── Dense(1, activation='sigmoid')

Total params: Varies based on input dimensions
Optimizer: Adam (lr=0.0001)
Loss: Binary Crossentropy
```

## 📈 Results & Analytics

Sample prediction output:
```
==================================================
File: test_audio.wav
--------------------------------------------------
Prediction: HUMAN
Confidence: 94.32%
Raw Score: 0.0568
==================================================
```

## 🤝 Contributing

This project is open for contributions! Areas for improvement:
- 🎵 Additional audio format support
- 🧠 Model architecture optimizations
- 📊 Enhanced visualization tools
- 🔧 GUI interface development
- 📱 Mobile app integration

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow/Keras**: Deep learning framework
- **Librosa**: Audio processing and spectrogram generation
- **NumPy & Matplotlib**: Data processing and visualization
- **PyDub**: Audio format conversion utilities

## 🔮 Future Enhancements

- [ ] Real-time audio classification
- [ ] Web interface for easy access
- [ ] Mobile app development
- [ ] Support for multiple languages
- [ ] Cloud deployment options
- [ ] REST API development

---

<div align="center">

**Made by Safeer Ahmad**

*If you found this project helpful, please give it a ⭐!*

</div>