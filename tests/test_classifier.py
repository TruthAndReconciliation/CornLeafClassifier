"""Synthetic smoke tests; no fixture represents the real trained weights."""
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from corn_leaf_classifier import checkpoint
from corn_leaf_classifier.classifier import CornLeafClassifier, build_model, preprocess_image
from corn_leaf_classifier.cli import main


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.image = root / "synthetic.png"
        Image.new("RGB", (280, 300), (50, 130, 30)).save(cls.image)
        cls.weights = root / checkpoint.CHECKPOINT_NAME
        model = build_model()
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.copy_(torch.tensor([0., 1., 2., 3.]))
        torch.save({
            "architecture": "efficientnet_b0",
            "class_names": list(checkpoint.CLASS_NAMES),
            "epoch": 16,
            "model_state": model.state_dict(),
        }, cls.weights)
        cls.digest = hashlib.sha256(cls.weights.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_preprocess(self):
        result = preprocess_image(self.image)
        self.assertEqual(tuple(result.shape), (1, 3, 224, 224))
        self.assertTrue(torch.isfinite(result).all())

    def test_original_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            checkpoint.verify_checkpoint(self.weights)

    def test_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            checkpoint.verify_checkpoint(self.weights.with_name("missing.pt"))

    def test_install_and_predict(self):
        target = self.weights.parent / "cache" / checkpoint.CHECKPOINT_NAME
        with patch.object(checkpoint, "EXPECTED_SHA256", self.digest), patch.object(
            checkpoint, "CACHE_PATH", target
        ):
            self.assertEqual(checkpoint.install_checkpoint(self.weights), target)
            self.assertEqual(checkpoint.resolve_checkpoint(target), target)
            result = CornLeafClassifier(target).predict(self.image)
            self.assertEqual(result["prediction"], "Healthy")
            self.assertEqual(set(result["model_scores"]), set(checkpoint.CLASS_NAMES))
            self.assertAlmostEqual(sum(result["model_scores"].values()), 1., places=6)
            self.assertEqual(main(["classify", str(self.image), "--model", str(target), "--json"]), 0)

    def test_cli_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "corn_leaf_classifier", "--help"],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("classify", result.stdout)

    def test_cli_rejects_wrong_checkpoint(self):
        self.assertEqual(
            main(["classify", str(self.image), "--model", str(self.weights)]), 1
        )


if __name__ == "__main__":
    unittest.main()
