"""Run from this folder: python3 -m unittest -v test_detection.py."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

import jairon


class DetectionTests(unittest.TestCase):
    def assert_detection(self, image, expected):
        corners, _, confident = jairon.find_board(image)
        self.assertEqual(confident, expected)
        self.assertEqual(corners is not None, expected)

    def test_black_monitor_is_rejected(self):
        image = np.full((480, 640, 3), 210, np.uint8)
        cv2.rectangle(image, (85, 95), (555, 375), (20, 20, 20), -1)
        cv2.rectangle(image, (98, 108), (542, 362), (8, 8, 8), -1)
        self.assert_detection(image, False)

    def test_door_with_dark_window_is_rejected(self):
        image = np.full((480, 640, 3), 210, np.uint8)
        cv2.rectangle(image, (170, 20), (470, 460), (100, 125, 145), -1)
        cv2.rectangle(image, (210, 70), (430, 300), (25, 30, 35), -1)
        cv2.circle(image, (435, 350), 8, (190, 190, 190), -1)
        self.assert_detection(image, False)

    def test_plain_wall_is_rejected(self):
        self.assert_detection(np.full((480, 640, 3), 210, np.uint8), False)

    def test_blank_and_written_boards_are_accepted(self):
        image = np.full((480, 640, 3), 130, np.uint8)
        cv2.rectangle(image, (80, 90), (560, 390), (40, 40, 40), -1)
        cv2.rectangle(image, (87, 97), (553, 383), (230, 230, 230), -1)
        self.assert_detection(image, True)
        cv2.putText(image, "Whiteboard notes", (140, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)
        self.assert_detection(image, True)

    def test_weak_winner_does_not_become_a_detection(self):
        image = np.full((480, 640, 3), 210, np.uint8)
        quad = np.array([[80, 90], [560, 90], [560, 390], [80, 390]], np.float32)
        weak = (0.05, quad, [1.0] * 4, 0.05, 1.0)
        with patch.object(jairon, "rank_quads", return_value=([weak], image[:, :, 0])), \
                patch.object(jairon, "mazen_pick", return_value=quad) as fallback:
            self.assert_detection(image, False)
            fallback.assert_not_called()

    def test_missing_side_is_not_hidden_by_mean_support(self):
        image = np.full((480, 640, 3), 210, np.uint8)
        quad = np.array([[80, 90], [560, 90], [560, 390], [80, 390]], np.float32)
        incomplete = (0.4, quad, [1.0, 1.0, 1.0, 0.0], 0.8, 1.0)
        with patch.object(jairon, "rank_quads", return_value=([incomplete], image[:, :, 0])):
            self.assert_detection(image, False)

    def test_frame_contrast_when_wall_and_board_have_same_color(self):
        image = np.full((480, 640, 3), 200, np.uint8)
        cv2.rectangle(image, (80, 90), (560, 390), (40, 40, 40), 3)
        quad = np.array([[80, 90], [560, 90], [560, 390], [80, 390]], np.float32)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Looking past the frame sees the same color on both sides. The frame
        # itself must still count as evidence of a physical boundary.
        self.assertGreater(min(jairon.side_contrast(quad, lab)), 0.05)

    def test_smaller_view_returns_corners_in_original_coordinates(self):
        image = np.full((480, 640, 3), 210, np.uint8)
        quad = np.array([[60, 60], [420, 60], [420, 300], [60, 300]], np.float32)

        def candidates(frame, sensitive=False):
            edges = np.zeros(frame.shape[:2], np.uint8)
            if frame.shape[1] == 640:
                return [], edges
            return [(0.6, quad, [1.0] * 4, 0.8, 1.0)], edges

        with patch.object(jairon, "rank_quads", side_effect=candidates):
            corners, edges, confident = jairon.find_board(image)
        self.assertTrue(confident)
        np.testing.assert_allclose(corners, quad * (640 / 480))
        self.assertEqual(edges.shape, image.shape[:2])


if __name__ == "__main__":
    unittest.main()
