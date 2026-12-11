import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import live_camera as live


class ExtractionTests(unittest.TestCase):
    def test_numbered_folders_continue_without_overwriting(self):
        with tempfile.TemporaryDirectory() as folder:
            first = live.next_board_directory(folder)
            self.assertEqual(first.name, "board 1")
            (first / "recognized_text.txt").write_text("existing notes")
            self.assertEqual(live.next_board_directory(folder).name, "board 2")
            (Path(folder) / "board 8").mkdir()
            self.assertEqual(live.next_board_directory(folder).name, "board 9")
            self.assertEqual((first / "recognized_text.txt").read_text(), "existing notes")

    def test_no_board_saves_nothing(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(live, "find_board", return_value=(None, None, False)):
            self.assertIsNone(live.extract_writing(np.zeros((480, 640, 3), np.uint8), directory=folder))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_full_resolution_writing_outputs(self):
        frame = np.full((960, 1280, 3), 240, np.uint8)
        cv2.putText(frame, "Board notes", (240, 380), 0, 2, (20, 20, 20), 5)
        corners = np.float32([[80, 80], [560, 80], [560, 400], [80, 400]])
        with tempfile.TemporaryDirectory() as folder, patch.object(live, "find_board", return_value=(corners, None, True)):
            destination = live.extract_writing(frame, directory=folder)
            self.assertEqual({p.name for p in destination.iterdir()},
                             {"step_1_detected_whiteboard.png", "step_2_flattened_board.png",
                              "step_3_normalized_lighting.png", "step_4_extracted_writing.png",
                              "step_5_writing_regions.png"})
            detected = cv2.imread(str(destination / "step_1_detected_whiteboard.png"))
            self.assertEqual(detected.shape, frame.shape)
            board = cv2.imread(str(destination / "step_2_flattened_board.png"))
            self.assertEqual(board.shape[:2], (640, 960))
            writing = cv2.imread(str(destination / "step_4_extracted_writing.png"), 0)
            self.assertEqual(set(np.unique(writing)), {0, 255})
            self.assertGreater(np.mean(writing == 255), .8)


if __name__ == "__main__":
    unittest.main()
