# Gesture Recognition with Spiking Neural Networks

Dieses Projekt implementiert ein **Spiking Neural Network (SNN)** zur Erkennung von Handgesten basierend auf dem **IBM DVS Gesture Dataset**.

## Projektstruktur

```
NeurAI/
├── 01_dvs_gesture_dataset_analysis.ipynb   # Dataset-Analyse
├── 02_snn_gesture_recognition_training.ipynb # SNN Training
├── live_inference.py                        # Live-Inferenz Script
├── data/                                    # DVS Gesture Dataset
├── models/                                  # Trainierte Modelle
│   └── best_model.pth
├── results/                                 # Ergebnisse
│   ├── analysis/                            # Dataset-Visualisierungen
│   └── training/                            # Training-Ergebnisse
└── assets/                                  # Demo-Videos/GIFs
```

## Dataset

**IBM DVS Gesture Dataset** - aufgenommen mit einer DVS128 Event-Kamera:
- **1341 Samples** (1077 Training, 264 Test)
- **11 Gesten-Klassen**: Hand Clapping, Right/Left Hand Wave, Right/Left Arm Clockwise/Counter-Clockwise, Arm Roll, Air Drums, Air Guitar, Other
- **Sensor**: 128x128 Pixel, 2 Kanäle (ON/OFF Polarität)
- **Event-Rate**: ~57.000 Events/Sekunde (Durchschnitt)

## Modell

**Architektur**: Convolutional SNN mit Leaky Integrate-and-Fire (LIF) Neuronen

| Layer | Beschreibung |
|-------|--------------|
| Conv1 | 2 → 12 Kanäle, 5x5, MaxPool 2x2 |
| Conv2 | 12 → 32 Kanäle, 5x5, MaxPool 2x2 |
| FC | 800 → 11 (Output) |

**Hyperparameter**:
- Time Bins: 25
- Beta (Membrane Decay): 0.5
- Input-Auflösung: 32x32 (downsampled)
- Learning Rate: 0.002
- Batch Size: 64
- Epochen: 50

**Ergebnis**: ~89% Test Accuracy

## Installation

```bash
pip install tonic snntorch torch torchvision matplotlib numpy scikit-learn
```

## Verwendung

1. **Dataset-Analyse**: `01_dvs_gesture_dataset_analysis.ipynb` ausführen
2. **Training**: `02_snn_gesture_recognition_training.ipynb` ausführen
3. **Live-Inferenz**: `python live_inference.py` (benötigt DVS-Kamera)

## Bibliotheken

- **Tonic**: Event-Daten Preprocessing
- **snnTorch**: SNN-Implementierung mit PyTorch
- **PyTorch**: Deep Learning Framework

## Ergebnisse

Die Trainings-Ergebnisse befinden sich im `results/` Ordner:
- Confusion Matrix
- Training History
- Per-Class Accuracy
- Beispiel-Predictions
