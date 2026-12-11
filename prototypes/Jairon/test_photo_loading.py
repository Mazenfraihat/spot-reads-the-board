"""HEIC decoding checks; run using the project virtual environment."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

from jairon import list_photos, read_photo, run


class PhotoLoadingTests(unittest.TestCase):
    def setUp(self):
        register_heif_opener()
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_discovery_includes_heic_heif_and_mixed_case(self):
        expected = ["one.HEIC", "two.HeIf", "three.JPG", "four.png", "five.jpeg"]
        for name in expected + ["ignored.txt"]:
            (self.folder / name).touch()
        (self.folder / "directory.heic").mkdir()
        self.assertEqual({Path(p).name for p in list_photos(self.folder)}, set(expected))

    def test_heic_and_heif_decode_as_bgr_uint8(self):
        for suffix in (".HEIC", ".heif"):
            with self.subTest(suffix=suffix):
                path = self.folder / ("red" + suffix)
                Image.new("RGB", (80, 40), (240, 20, 10)).save(path, format="HEIF", quality=100)
                original = path.read_bytes()
                result = read_photo(path)
                self.assertEqual(result.shape, (40, 80, 3))
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_allclose(result[20, 40], [10, 20, 240], atol=5)
                self.assertEqual(path.read_bytes(), original)

    def test_exif_rotation_is_applied_once(self):
        path = self.folder / "rotated.heic"
        photo = Image.new("RGB", (80, 40), (240, 20, 10))
        exif = photo.getexif()
        exif[274] = 6  # 90 degrees clockwise
        photo.save(path, format="HEIF", exif=exif.tobytes())
        self.assertEqual(read_photo(path).shape, (80, 40, 3))

    def test_corrupt_heic_is_reported_in_summary(self):
        path = self.folder / "broken.heic"
        path.write_bytes(b"not an image")
        row = run(path, str(self.folder))
        self.assertEqual(row["note"], "unreadable file")
        self.assertNotEqual(row["board_found"], "yes")

    def test_png_loading_still_uses_bgr(self):
        path = self.folder / "blue.png"
        Image.new("RGB", (80, 40), (0, 0, 255)).save(path)
        np.testing.assert_array_equal(read_photo(path)[0, 0], [255, 0, 0])


if __name__ == "__main__":
    unittest.main()
