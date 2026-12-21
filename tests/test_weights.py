import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from clashcv import cli, weights


class WeightTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name)
        self.out = self.src / "out"
        self.out.mkdir()
        manifest = {}
        for name in ("best.pt", "cards.pt"):
            data = name.encode()
            (self.src / name).write_bytes(data)
            manifest[name] = (hashlib.sha256(data).hexdigest(), name)
        patcher = patch.object(weights, "WEIGHTS", manifest)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.object(weights, "_token", side_effect=AssertionError)
    @patch("urllib.request.urlopen", side_effect=AssertionError)
    def test_offline_cli(self, *_):
        for _ in range(2):
            cli.main(["download-weights", "--from-dir", str(self.src), "--out", str(self.out)])
        for name in weights.WEIGHTS:
            self.assertEqual((self.out / name).read_bytes(), name.encode())

    def test_invalid_second_file_preserves_destination(self):
        dst = self.out / "best.pt"
        dst.write_bytes(b"existing")
        (self.src / "cards.pt").write_bytes(b"bad")
        with self.assertRaisesRegex(SystemExit, "checksum mismatch"):
            weights.import_weights(self.src, self.out, force=True)
        self.assertEqual(dst.read_bytes(), b"existing")
        self.assertEqual(list(self.out.iterdir()), [dst])

    def test_missing_file(self):
        (self.src / "cards.pt").unlink()
        with self.assertRaisesRegex(SystemExit, "missing model"):
            weights.import_weights(self.src, self.out)
        self.assertFalse(any(self.out.iterdir()))

    def test_overwrite_requires_force(self):
        dst = self.out / "cards.pt"
        dst.write_bytes(b"old")
        with self.assertRaisesRegex(SystemExit, "--force"):
            weights.import_weights(self.src, self.out)
        self.assertFalse((self.out / "best.pt").exists())
        weights.import_weights(self.src, self.out, force=True)
        self.assertEqual(dst.read_bytes(), b"cards.pt")

    @patch.object(weights, "_token", return_value=None)
    @patch("urllib.request.urlopen", side_effect=HTTPError("url", 404, "missing", {}, None))
    def test_missing_release(self, *_):
        with self.assertRaisesRegex(SystemExit, "404.*--from-dir"):
            weights.download(self.out)
