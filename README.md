# Gesture Recognition with Spiking Neural Networks

Dieses Projekt implementiert ein **Spiking Neural Network (SNN)** zur Erkennung von Handgesten basierend auf dem **IBM DVS Gesture Dataset**.

## Ohne Kamera ausprobieren

Der folgende Lauf verwendet das [mitgelieferte Modell](models/best_model.pth) und 4.000 synthetische Events. Er läuft auf der CPU und braucht weder Kameratreiber noch den IBM-Datensatz. Starte im Projektordner mit Python 3.12.

Lege mit `python -m venv .venv` eine Umgebung an. Aktiviere sie in PowerShell mit `.\.venv\Scripts\Activate.ps1` oder unter Linux und macOS mit `source .venv/bin/activate`.

Unter Windows und Linux kannst du zuerst mit `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu` die CPU-Version von PyTorch installieren. Danach gelten auf allen drei Plattformen dieselben Befehle.

```bash
python -m pip install -r requirements-inference.txt
python live_inference.py --events examples/moving_bar.npz
```

```text
4000 events | 128x128 | cpu
Prediction: Left Arm CW (softmax: 28.67%)
```

Der [Generator](examples/make_recording.py) bewegt einen Balken von links nach rechts. An der Vorderkante schalten sich Pixel ein, an der Hinterkante aus. Das Netz ordnet jeder Eingabe eine seiner elf Klassen zu. `Left Arm CW` ist hier die Klasse mit dem höchsten Score. Der Balken hat kein Gestenlabel. Die Ausgabe zeigt, dass die Verarbeitung vom Event bis zur Vorhersage funktioniert. Zur Messung der Erkennungsgenauigkeit brauchst du beschriftete Gesten.

### Eigene Events

`--events` liest eine NPZ-Datei mit den ganzzahligen Sensormaßen `height` und `width` sowie einem eindimensionalen strukturierten NumPy-Array `events`. Die ganzzahligen Felder `x` und `y` sind nullbasierte Pixelkoordinaten, `p` ist die Polarität (0 oder 1) und `t` ein Zeitstempel in Mikrosekunden. Sortiere aufsteigend nach `t`. Gleiche Zeitstempel sind erlaubt.

```python
import numpy as np

# events stammt z. B. aus einem Metavision-EventsIterator.
np.savez_compressed("aufnahme.npz", events=events, height=height, width=width)
```

`python live_inference.py --events aufnahme.npz` klassifiziert einmal die letzten 1,5 Sekunden bis zum jüngsten Event. Wie im Kameramodus müssen mindestens 101 Events vorliegen. Bei mehr als 20.000 Events zieht das Skript eine gleichmäßig verteilte Stichprobe. Es bildet 25 Zeitabschnitte, zählt beide Polaritäten getrennt und verkleinert die Bilder für das Netz auf 32 × 32 Pixel.

## Live mit Prophesee-Kamera

1. Installiere das Metavision SDK samt Python-Bindings nach der Anleitung für [Windows](https://docs.prophesee.ai/stable/installation/windows.html) oder [Ubuntu](https://docs.prophesee.ai/stable/installation/linux.html). Prüfe auch das benötigte Kamera-Plugin.
2. Erstelle eine eigene Umgebung mit einer vom installierten SDK unterstützten Python-Version. Falls die Bindings als Systempakete installiert sind, verwende `python -m venv --system-site-packages .venv-camera`. Aktiviere die Umgebung. Die SDK-Pfade müssen für diesen Interpreter sichtbar sein.
3. Installiere die Kamerapakete und prüfe die Imports vor dem Start. OpenCV braucht für das Live-Fenster eine Version mit GUI. Installiere keine zusätzliche Headless-Variante in derselben Umgebung.

```bash
python -m pip install -r requirements-camera.txt
python -c "import cv2; from metavision_core.event_io import EventsIterator; print(cv2.__version__)"
python live_inference.py
```

Mit `q` beendest du die Anzeige. Falls der Import von `metavision_sdk_base_paths_internal` fehlschlägt, prüfe die Python-Version der SDK-Bindings. Unter Windows passt beispielsweise `cp39` zu Python 3.9. Für bestehende Installationen mit diesen Bindings kannst du eine separate Umgebung mit `py -3.9 -m venv .venv-camera` anlegen. Die Paketlisten berücksichtigen diese ältere Kombination. Für den Offline-Lauf genügt weiterhin Python 3.12.

## Analyse und Training

Installiere mit `python -m pip install -r requirements.txt` die Notebook-Abhängigkeiten und wähle diese Umgebung in Jupyter als Kernel. Die Notebooks laden den Datensatz bei Bedarf nach `data/`.

1. [Dataset-Analyse](01_dvs_gesture_dataset_analysis.ipynb) untersucht Eventraten, Klassenverteilung und Vorverarbeitung.
2. [Training](02_snn_gesture_recognition_training.ipynb) trainiert das SNN und speichert den besten Checkpoint unter `exports/training/best_model.pth`.

Eigene Trainingsläufe schreiben nach `exports/`. Die [gespeicherten Ergebnisse](results/) und das Standardmodell unter `models/` bleiben erhalten. Wähle einen eigenen Checkpoint ausdrücklich mit `--model` aus.

```bash
python live_inference.py --model exports/training/best_model.pth --events examples/moving_bar.npz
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

Das Trainingsnotebook meldet für den besten gespeicherten Stand **89,45 % Test Accuracy** auf dem DVS-Gesture-Testsplit. Das Notebook verwendet einen Rauschfilter von Tonic. Im Kameramodus und beim Offline-Beispiel wird der Eventstrom für die schnelle Verarbeitung ausgedünnt. Der Notebook-Wert lässt sich deshalb nicht direkt auf die Live-Erkennung übertragen.

## Tests

```bash
python -m unittest discover -s tests -v
```

[GitHub Actions](https://github.com/werzingerma/neuroai-snn-gesture-recognition/actions/workflows/inference.yml) führt die Tests und das Offline-Beispiel auf der CPU aus. Die Tests laden die Modellgewichte und vergleichen die Vorhersage des simulierten Kamerastreams mit dem Ergebnis der Datei. Kamera und Fenster werden im Test simuliert. Ein Hardwaretest erfordert eine angeschlossene Kamera.

## Ergebnisse

- [Analyse und Visualisierungen](results/analysis/)
- [Trainingsverlauf, Konfusionsmatrix und Beispielvorhersagen](results/training/)
- [Projektpräsentation](NeuroAI_presentation.pdf)
