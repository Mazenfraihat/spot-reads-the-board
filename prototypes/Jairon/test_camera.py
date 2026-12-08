"""Camera lifecycle regressions without opening a physical camera or GUI."""

from contextlib import ExitStack
import unittest
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np

import live_camera as live


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.capture = MagicMock()
        self.capture.isOpened.return_value = True
        self.capture.read.return_value = (True, self.frame)
        self.stack.enter_context(patch.object(live.cv2, "VideoCapture", return_value=self.capture))
        self.stack.enter_context(patch.object(live.cv2, "namedWindow"))
        self.show = self.stack.enter_context(patch.object(live.cv2, "imshow"))
        self.key = self.stack.enter_context(patch.object(live.cv2, "waitKey", return_value=ord("q")))
        self.visible = self.stack.enter_context(patch.object(live.cv2, "getWindowProperty", return_value=1))
        self.cleanup = self.stack.enter_context(patch.object(live.cv2, "destroyAllWindows"))
        self.annotate = self.stack.enter_context(patch.object(live, "annotate", return_value=(self.frame, "NO WHITEBOARD DETECTED")))
        self.stack.enter_context(patch("builtins.print"))

    def assert_released(self):
        self.capture.release.assert_called_once()
        self.cleanup.assert_called_once()

    def test_camera_can_warm_up_before_first_valid_frame(self):
        self.capture.read.side_effect = [(False, None), (True, None),
                                         (True, np.array([])), (True, self.frame)]
        self.key.side_effect = [-1, -1, -1, ord("q")]
        live.run_camera()
        self.assertEqual(self.capture.read.call_count, 4)
        self.annotate.assert_called_once()
        self.assertEqual([c.args[0] for c in self.key.call_args_list], [50, 50, 50, 1])
        self.assert_released()

    def test_each_recovered_feed_resets_the_outage_timeout(self):
        self.capture.read.side_effect = [(False, None), (True, self.frame),
                                         (False, None), (True, self.frame)]
        self.key.side_effect = [-1, -1, -1, ord("q")]
        with patch.object(live.time, "monotonic", side_effect=[0, 100]):
            live.run_camera(frame_timeout=5)
        self.assertEqual(self.annotate.call_count, 2)
        self.assert_released()

    def test_persistent_failure_times_out_and_releases_camera(self):
        self.capture.read.return_value = (False, None)
        self.key.return_value = -1
        with patch.object(live.time, "monotonic", side_effect=[0, 2, 5]):
            with self.assertRaisesRegex(RuntimeError, "no frames for 5 seconds"):
                live.run_camera(frame_timeout=5)
        self.annotate.assert_not_called()
        self.assert_released()

    def test_quit_works_while_waiting_for_frames(self):
        self.capture.read.return_value = (False, None)
        live.run_camera()
        self.assertEqual(self.capture.read.call_count, 1)
        self.assert_released()

    def test_unknown_visibility_does_not_close_preview(self):
        self.visible.side_effect = [-1, 0, live.cv2.error("unsupported")]
        self.key.side_effect = [-1, -1, -1, ord("q")]
        live.run_camera()
        self.assertEqual(self.capture.read.call_count, 4)
        self.assert_released()

    def test_close_after_window_is_visible_exits(self):
        self.visible.side_effect = [1, 0]
        self.key.return_value = -1
        live.run_camera()
        self.assertEqual(self.capture.read.call_count, 2)
        self.assert_released()

    def test_open_failure_releases_camera(self):
        self.capture.isOpened.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Cannot open camera"):
            live.run_camera()
        self.assert_released()

    def test_snapshot_saves_raw_input_not_the_overlay(self):
        overlay = np.full_like(self.frame, 255)
        self.annotate.return_value = (overlay, "NO WHITEBOARD DETECTED")
        self.key.side_effect = [ord("s"), ord("q")]
        with patch.object(live, "save_frame", return_value="sample.png") as save:
            live.run_camera()
        self.assertIs(save.call_args.args[0], self.frame)
        self.assert_released()

    def test_snapshot_file_round_trips_without_pixel_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            image = np.full((40, 60, 3), (80, 130, 210), np.uint8)
            path = live.save_frame(image, directory)
            np.testing.assert_array_equal(live.cv2.imread(str(path)), image)

    def test_extract_key_prints_ocr_and_recovers_from_ocr_failure(self):
        self.annotate.return_value = (self.frame, "WHITEBOARD DETECTED")
        self.key.side_effect = [ord("e"), ord("q")]
        with patch.object(live, "extract_writing", return_value="board_output"), \
                patch.object(live, "transcribe_extraction", side_effect=RuntimeError("OCR failed")) as ocr:
            live.run_camera()
        ocr.assert_called_once_with("board_output")
        self.assertEqual(self.capture.read.call_count, 2)
        self.assert_released()


if __name__ == "__main__":
    unittest.main()
