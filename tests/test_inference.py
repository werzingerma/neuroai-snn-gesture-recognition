"""Exercise the actual checkpoint without a camera, dataset or GUI."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import live_inference as app
from examples.make_recording import moving_bar

SAMPLE = Path(__file__).resolve().parents[1] / "examples/moving_bar.npz"


class RecordingTests(unittest.TestCase):
    def test_example_matches_generator(self):
        events, height, width = app.load_events(SAMPLE)
        self.assertEqual((height, width), (128, 128))
        np.testing.assert_array_equal(events, moving_bar())

    def test_reject_bad_inputs(self):
        events = moving_bar()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.npz"
            for bad, message in [
                (events[:0], "Empty"),
                (events[:100], "at least 101"),
                (events[::-1], "ordered"),
                (np.zeros(120), "fields"),
            ]:
                with self.subTest(message=message):
                    np.savez(path, events=bad, height=128, width=128)
                    with self.assertRaisesRegex(ValueError, message):
                        app.load_events(path)
            for field, value, message in [("p", 2, "polarity"), ("x", 128, "bounds")]:
                with self.subTest(field=field):
                    bad = events.copy()
                    bad[field][0] = value
                    np.savez(path, events=bad, height=128, width=128)
                    with self.assertRaisesRegex(ValueError, message):
                        app.load_events(path)

    def test_window_keeps_boundary_and_drops_older_events(self):
        events = moving_bar()[:3]
        events["t"] = [0, 1, 1_500_001]
        np.testing.assert_array_equal(app.recent_window(events), events[1:])

    def test_subsampling_preserves_both_ends(self):
        result = app.subsample_events(np.arange(20_001))
        self.assertEqual(len(result), 20_000)
        self.assertEqual((result[0], result[-1]), (0, 20_000))

    def test_frame_bins_axes_polarity_and_accumulation(self):
        events = moving_bar()[:3]
        events[:] = [(0, 0, 0, 1), (0, 0, 0, 1), (63, 31, 100, 0)]
        frame = app.events_to_frame(events, 32, 64, n_time_bins=3, target_size=8)
        self.assertEqual(tuple(frame.shape), (3, 2, 8, 8))
        self.assertEqual(frame[0, 1, 0, 0].item(), 2)
        self.assertEqual(frame[-1, 0, 7, 7].item(), 1)
        self.assertEqual(frame.sum().item(), 3)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = torch.device("cpu")
        cls.net = app.load_model(app.DEFAULT_MODEL, cls.device)

    def test_checkpoint_output_and_reset(self):
        inputs = app.load_events(SAMPLE)
        label, score, probs = app.classify_window(self.net, *inputs, self.device)
        self.assertEqual(probs.shape, (11,))
        self.assertTrue(np.isfinite(probs).all())
        self.assertAlmostEqual(probs.sum().item(), 1.0, places=5)
        self.assertEqual(label, probs.argmax())
        self.assertGreater(score, 1 / 11)
        again = app.classify_window(self.net, *inputs, self.device)
        np.testing.assert_array_equal(probs, again[2])

    def test_missing_camera_dependencies(self):
        errors = io.StringIO()
        with patch.dict(sys.modules, {"cv2": None}), redirect_stderr(errors):
            self.assertEqual(app.run_live(self.net, self.device), 1)
        self.assertIn("--events", errors.getvalue())

    def test_live_loop_classifies_the_same_window_and_closes(self):
        events, height, width = app.load_events(SAMPLE)
        cv2, sdk = MagicMock(), MagicMock()
        camera = sdk.EventsIterator.return_value
        camera.get_size.return_value = (height, width)
        camera.__iter__.return_value = iter([events])
        cv2.waitKey.return_value = ord("q")
        with (
            patch.dict(sys.modules, {"cv2": cv2, "metavision_core.event_io": sdk}),
            patch.object(app, "time") as clock,
            patch.object(app, "draw_ui") as draw,
            redirect_stdout(io.StringIO()),
        ):
            clock.time.side_effect = [0, 0, 0.6]
            self.assertEqual(app.run_live(self.net, self.device), 0)
        expected = app.classify_window(self.net, events, height, width, self.device)
        np.testing.assert_array_equal(draw.call_args.args[3], expected[2])
        cv2.destroyAllWindows.assert_called_once()

    def test_missing_model_is_a_cli_error(self):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            app.main(["--model", "absent.pth", "--events", str(SAMPLE)])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Model not found", errors.getvalue())
