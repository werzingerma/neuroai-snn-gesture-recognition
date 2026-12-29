#!/usr/bin/env python3
"""Recognize gestures from a live Prophesee camera or one saved event window."""

import argparse
import pickle
import sys
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import snntorch as snn
import torch
import torch.nn.functional as F
from snntorch import surrogate, utils
from torch import nn

if np.__version__.startswith("1."):
    from numpy.core.multiarray import scalar
else:
    from numpy._core.multiarray import scalar

DEFAULT_MODEL = Path(__file__).resolve().parent / "models/best_model.pth"

# Configuration
CONFIG = {
    'n_time_bins': 25,
    'beta': 0.5,
    'num_classes': 11,
    'downsample_size': 32,
    'model_input_size': 128,    # DVS128 training resolution
    'buffer_duration_us': 1_500_000,  # 1.5 seconds of events
    'min_events': 101,
    'prediction_interval': 0.5,  # Predict every 0.5 seconds
    'display_size': 600,  # Display window size
}

GESTURE_NAMES = {
    0: "Hand Clapping", 1: "Right Hand Wave", 2: "Left Hand Wave",
    3: "Right Arm CW", 4: "Right Arm CCW", 5: "Left Arm CW",
    6: "Left Arm CCW", 7: "Arm Roll", 8: "Air Drums",
    9: "Air Guitar", 10: "Other"
}

# Colors (BGR for OpenCV)
COLOR_ON = (0, 255, 0)      # Green for ON events
COLOR_OFF = (0, 0, 255)     # Red for OFF events
COLOR_TEXT = (255, 255, 255)  # White
COLOR_BAR_BG = (50, 50, 50)   # Dark gray
COLOR_BAR_FG = (0, 200, 0)    # Green


def build_model(device):
    """Build the SNN model (same architecture as training)."""
    spike_grad = surrogate.fast_sigmoid(slope=25)
    beta = CONFIG['beta']

    net = nn.Sequential(
        # Conv Layer 1
        nn.Conv2d(2, 12, 5),
        nn.MaxPool2d(2),
        snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),

        # Conv Layer 2
        nn.Conv2d(12, 32, 5),
        nn.MaxPool2d(2),
        snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),

        # Output Layer
        nn.Flatten(),
        nn.Linear(32 * 5 * 5, CONFIG['num_classes']),
        snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True, output=True)
    ).to(device)

    return net


def forward_pass(net, data):
    """Forward pass through the SNN."""
    spk_rec = []
    utils.reset(net)

    for step in range(data.size(0)):
        spk_out, _ = net(data[step])
        spk_rec.append(spk_out)

    return torch.stack(spk_rec)


def events_to_frame(events, camera_height, camera_width, n_time_bins=25, target_size=128):
    """
    Convert events to frame tensor matching training format (vectorized).
    """
    if len(events) == 0:
        return torch.zeros((n_time_bins, 2, target_size, target_size), dtype=torch.float32)

    # Extract and scale coordinates (vectorized)
    x = (events['x'].astype(np.float32) * (target_size / camera_width)).astype(np.int32)
    y = (events['y'].astype(np.float32) * (target_size / camera_height)).astype(np.int32)
    p = np.clip(events['p'].astype(np.int32), 0, 1)
    t = events['t'].astype(np.float64)

    # Clip coordinates
    np.clip(x, 0, target_size - 1, out=x)
    np.clip(y, 0, target_size - 1, out=y)

    # Normalize timestamps to time bins
    t_min, t_max = t.min(), t.max()
    if t_max > t_min:
        t_bins = ((t - t_min) * ((n_time_bins - 1) / (t_max - t_min))).astype(np.int32)
    else:
        t_bins = np.zeros(len(t), dtype=np.int32)
    np.clip(t_bins, 0, n_time_bins - 1, out=t_bins)

    # Create frame tensor using np.add.at for fast accumulation
    frames = np.zeros((n_time_bins, 2, target_size, target_size), dtype=np.float32)
    np.add.at(frames, (t_bins, p, y, x), 1)

    return torch.from_numpy(frames)


def events_to_display_frame(events, camera_height, camera_width, display_size):
    """
    Convert recent events to a display image (vectorized for speed).
    """
    frame = np.zeros((display_size, display_size, 3), dtype=np.uint8)

    if len(events) == 0:
        return frame

    # Subsample if too many events for display
    events = subsample_events(events, max_events=50000)

    # Scale coordinates (vectorized)
    x = (events['x'].astype(np.float32) * (display_size / camera_width)).astype(np.int32)
    y = (events['y'].astype(np.float32) * (display_size / camera_height)).astype(np.int32)
    p = events['p']

    # Clip to valid range
    np.clip(x, 0, display_size - 1, out=x)
    np.clip(y, 0, display_size - 1, out=y)

    # Separate ON and OFF events
    on_mask = p == 1
    off_mask = ~on_mask

    # Draw ON events (green) - vectorized
    frame[y[on_mask], x[on_mask]] = COLOR_ON

    # Draw OFF events (red) - vectorized
    frame[y[off_mask], x[off_mask]] = COLOR_OFF

    return frame


def subsample_events(events, max_events=20000):
    """
    Keep at most max_events, sampling uniformly across the whole window.
    """
    if len(events) <= max_events:
        return events

    indices = np.linspace(0, len(events) - 1, max_events, dtype=np.int64)
    return events[indices]


def predict_gesture(net, frames, device):
    """Run prediction on frame tensor."""
    net.eval()

    # Downsample from 128x128 to 32x32
    frames = F.interpolate(
        frames.unsqueeze(1).float(),
        size=(2, CONFIG['downsample_size'], CONFIG['downsample_size'])
    )
    frames = frames.to(device)

    with torch.no_grad():
        spk_rec = forward_pass(net, frames)
        spike_count = spk_rec.sum(dim=0).squeeze()

        # Get prediction and confidence
        probs = F.softmax(spike_count, dim=0)
        confidence, pred = torch.max(probs, 0)

        return pred.item(), confidence.item(), probs.cpu().numpy()


def draw_ui(frame, gesture_id, confidence, probs, event_count, fps):
    """
    Draw the UI overlay on the frame.
    """
    import cv2

    display_size = frame.shape[0]

    # Semi-transparent overlay for text background
    overlay = frame.copy()

    # Top bar background
    cv2.rectangle(overlay, (0, 0), (display_size, 80), (30, 30, 30), -1)

    # Bottom bar background for class probabilities
    cv2.rectangle(overlay, (0, display_size - 180), (display_size, display_size), (30, 30, 30), -1)

    # Blend overlay
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "SNN Gesture Recognition", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_TEXT, 2)

    # Stats
    cv2.putText(frame, f"Events: {event_count:,}  FPS: {fps:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Current prediction (large)
    gesture_name = GESTURE_NAMES[gesture_id]
    cv2.putText(frame, f"{gesture_name}", (display_size // 2 - 100, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # Confidence bar
    bar_width = 200
    bar_height = 20
    bar_x = display_size - bar_width - 20
    bar_y = 30

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), COLOR_BAR_BG, -1)
    filled_width = int(bar_width * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), COLOR_BAR_FG, -1)
    cv2.putText(frame, f"{confidence*100:.0f}%", (bar_x + bar_width + 5, bar_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

    # Class probabilities (bottom)
    y_start = display_size - 170
    bar_max_width = display_size - 140

    for i, (name, prob) in enumerate(zip(GESTURE_NAMES.values(), probs)):
        y = y_start + i * 15

        # Class name
        short_name = name[:12]
        cv2.putText(frame, short_name, (10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        # Probability bar
        bar_x = 100
        bar_width = int(bar_max_width * prob)

        # Highlight predicted class
        if i == gesture_id:
            color = (0, 255, 255)  # Yellow for prediction
            cv2.rectangle(frame, (bar_x, y), (bar_x + bar_width, y + 12), color, -1)
        else:
            color = (100, 100, 100)
            cv2.rectangle(frame, (bar_x, y), (bar_x + bar_width, y + 12), color, -1)

        # Percentage
        cv2.putText(frame, f"{prob*100:.0f}%", (bar_x + bar_max_width + 5, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # Instructions
    cv2.putText(frame, "Press 'q' to quit", (display_size - 130, display_size - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    return frame


def load_model(path, device):
    # The notebook stored test_acc as a NumPy float64, using NumPy 1.x or 2.x.
    allowed = [
        (scalar, "numpy.core.multiarray.scalar"),
        (scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Expected a notebook checkpoint containing model_state_dict.")
    net = build_model(device)
    net.load_state_dict(checkpoint["model_state_dict"])
    return net.eval()


def recent_window(events):
    return events[events["t"] >= int(events["t"].max()) - CONFIG["buffer_duration_us"]]


def classify_window(net, events, height, width, device):
    frames = events_to_frame(
        subsample_events(events),
        height,
        width,
        n_time_bins=CONFIG["n_time_bins"],
        target_size=CONFIG["model_input_size"],
    )
    return predict_gesture(net, frames, device)


def load_events(path):
    """Read one chronological event stream and the original sensor dimensions."""
    recording = np.load(path, allow_pickle=False)
    if not isinstance(recording, np.lib.npyio.NpzFile):
        raise TypeError("Expected an NPZ archive.")
    with recording as data:
        events = data["events"]
        height, width = data["height"].item(), data["width"].item()
    if any(type(n) is not int or n <= 0 for n in (height, width)):
        raise ValueError("Sensor height and width must be positive integers.")
    if events.ndim != 1 or not {"x", "y", "t", "p"}.issubset(events.dtype.names or ()):
        raise ValueError("Expected a 1D event array with fields x, y, t, p.")
    for field in ("x", "y", "t", "p"):
        kinds = "iub" if field == "p" else "iu"
        if events[field].ndim != 1 or events[field].dtype.kind not in kinds:
            raise ValueError(f"Expected integer values for {field}.")
    if (
        np.any(events["x"] < 0)
        or np.any(events["x"] >= width)
        or np.any(events["y"] < 0)
        or np.any(events["y"] >= height)
    ):
        raise ValueError("Event coordinates outside sensor bounds.")
    if not np.isin(events["p"], (0, 1)).all():
        raise ValueError("Expected polarity 0 or 1.")
    if np.any(events["t"][1:] < events["t"][:-1]):
        raise ValueError("Events must be ordered by timestamp.")
    if not events.size:
        raise ValueError("Empty event recording.")
    window = recent_window(events)
    if len(window) < CONFIG["min_events"]:
        raise ValueError(
            f"Need at least {CONFIG['min_events']} events in the last "
            f"{CONFIG['buffer_duration_us'] / 1e6:g} seconds."
        )
    return window, height, width


def run_live(net, device):
    try:
        import cv2
        from metavision_core.event_io import EventsIterator
    except (ImportError, OSError) as exc:
        print(
            f"Camera mode requires OpenCV and matching Metavision SDK bindings "
            f"for Python {sys.version_info.major}.{sys.version_info.minor} ({exc}). "
            "See README.md or use --events examples/moving_bar.npz.",
            file=sys.stderr,
        )
        return 1

    # Connect to camera
    print("\nConnecting to Prophesee camera...")
    try:
        mv_iterator = EventsIterator(input_path="", delta_t=33000)  # ~30fps chunks
        camera_height, camera_width = mv_iterator.get_size()
        print(f"Camera connected: {camera_width}x{camera_height}")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error connecting to camera: {exc}", file=sys.stderr)
        return 1

    # Create window
    window_name = "SNN Gesture Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, CONFIG['display_size'], CONFIG['display_size'])

    print("\n" + "-" * 60)
    print("Starting live inference... (Press 'q' to stop)")
    print("-" * 60 + "\n")

    # Event buffer
    event_buffer = []
    display_events = []
    last_prediction_time = time.time()
    last_fps_time = time.time()
    frame_count = 0
    fps = 0.0

    # Initial prediction values
    current_gesture = 10  # "Other"
    current_confidence = 0.0
    current_probs = np.zeros(CONFIG['num_classes'])
    current_probs[10] = 1.0

    try:
        for events in mv_iterator:
            if events.size > 0:
                event_buffer.append(events)
                display_events.append(events)

            current_time = time.time()

            # Calculate FPS
            frame_count += 1
            if current_time - last_fps_time >= 1.0:
                fps = frame_count / (current_time - last_fps_time)
                frame_count = 0
                last_fps_time = current_time

            # Keep only the most recent display chunks.
            if len(display_events) > 3:
                display_events = display_events[-3:]  # Keep last 3 chunks only

            # Make prediction at regular intervals
            if current_time - last_prediction_time >= CONFIG['prediction_interval']:
                if event_buffer:
                    all_events = np.concatenate(event_buffer)

                    recent_events = recent_window(all_events)
                    if len(recent_events) >= CONFIG["min_events"]:
                        current_gesture, current_confidence, current_probs = classify_window(
                            net, recent_events, camera_height, camera_width, device
                        )
                    event_buffer = [recent_events]

                last_prediction_time = current_time

            # Create display frame
            if display_events:
                disp_events = np.concatenate(display_events) if len(display_events) > 1 else display_events[0]
                frame = events_to_display_frame(
                    disp_events,
                    camera_height,
                    camera_width,
                    CONFIG['display_size']
                )
                event_count = len(disp_events)
            else:
                frame = np.zeros((CONFIG['display_size'], CONFIG['display_size'], 3), dtype=np.uint8)
                event_count = 0

            # Draw UI
            frame = draw_ui(frame, current_gesture, current_confidence,
                           current_probs, event_count, fps)

            # Show frame
            cv2.imshow(window_name, frame)

            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    print("\n" + "-" * 60)
    print("Stopped.")
    print("-" * 60)

    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Notebook checkpoint (default: models/best_model.pth)",
    )
    parser.add_argument(
        "--events",
        type=Path,
        help="Predict once on CPU from an NPZ file, without a camera",
    )
    args = parser.parse_args(argv)
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if args.events is not None:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    try:
        net = load_model(args.model, device)
    except (
        OSError,
        RuntimeError,
        KeyError,
        ValueError,
        pickle.UnpicklingError,
        EOFError,
    ) as exc:
        parser.error(f"Cannot load model {args.model}: {exc}")
    if args.events is None:
        return run_live(net, device)
    try:
        events, height, width = load_events(args.events)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as exc:
        parser.error(f"Cannot read events from {args.events}: {exc}")
    prediction, score, _ = classify_window(net, events, height, width, device)
    print(f"{len(events)} events | {width}x{height} | {device}")
    print(f"Prediction: {GESTURE_NAMES[prediction]} (softmax: {score:.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
