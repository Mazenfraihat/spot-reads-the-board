from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import board_ocr


class OCRTests(unittest.TestCase):
    def test_text_is_printed_and_saved_with_line_breaks(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(board_ocr, "recognize_text", return_value="Hello world\nNotes: café"):
            output = io.StringIO()
            with redirect_stdout(output):
                board_ocr.transcribe_extraction(folder)
            self.assertIn("Hello world\nNotes: café", output.getvalue())
            self.assertEqual((Path(folder) / "recognized_text.txt").read_text(), "Hello world\nNotes: café\n")

    def test_empty_ocr_is_reported_without_inventing_text(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(board_ocr, "recognize_text", return_value=""):
            output = io.StringIO()
            with redirect_stdout(output):
                board_ocr.transcribe_extraction(folder)
            self.assertIn("No readable text", output.getvalue())
            self.assertEqual((Path(folder) / "recognized_text.txt").read_text(), "")

    def test_failure_does_not_write_a_transcript(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(board_ocr, "recognize_text", side_effect=RuntimeError("OCR unavailable")):
            with self.assertRaisesRegex(RuntimeError, "OCR unavailable"):
                board_ocr.transcribe_extraction(folder)
            self.assertFalse((Path(folder) / "recognized_text.txt").exists())
