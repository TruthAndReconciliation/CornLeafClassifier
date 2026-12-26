"""Command-line entry point."""
import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .checkpoint import install_checkpoint


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="corn-leaf",
        description="Classify a corn leaf image using the evaluated EfficientNet-B0 model.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    classify = commands.add_parser("classify", help="Classify a local image")
    classify.add_argument("image", type=Path)
    classify.add_argument("--model", type=Path, help="Path to the original checkpoint")
    classify.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    classify.add_argument("--json", action="store_true", help="Print machine-readable scores")
    install = commands.add_parser("install-model", help="Verify and install the original model")
    install.add_argument("checkpoint", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "install-model":
            print(f"Installed verified model: {install_checkpoint(args.checkpoint)}")
            return 0
        from .classifier import CornLeafClassifier

        result = CornLeafClassifier(args.model, args.device).predict(args.image)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("Prediction:", result["prediction"].replace("_", " "))
            for label, score in result["model_scores"].items():
                print(f"{label.replace('_', ' '):17s} {score:7.2%}")
            print("Model scores are not calibrated confidence or a plant diagnosis.")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
        print(f"corn-leaf: {error}", file=sys.stderr)
        return 1
