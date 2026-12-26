"""Locate and verify the exact checkpoint used in the recorded final test."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

CHECKPOINT_NAME = "best_validation_model.pt"
EXPECTED_SHA256 = "76d233127fa4681f46c7d36f9e4fe73493ab70df320dd2eacd1d215f0622d6c0"
CLASS_NAMES = ("Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy")
CACHE_PATH = Path.home() / ".corn-leaf-classifier" / CHECKPOINT_NAME


def verify_checkpoint(path: Path) -> Path:
    """Reject missing or different weights; never classify with random weights."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 does not match the evaluated October 20 model. "
            "Use the original best_validation_model.pt (fine-tuning epoch 16)."
        )
    return path


def resolve_checkpoint(path: Path | None = None) -> Path:
    if path is not None:
        return verify_checkpoint(path)
    bundled = Path(__file__).resolve().parent / "models" / CHECKPOINT_NAME
    for candidate in (bundled, CACHE_PATH):
        if candidate.is_file():
            return verify_checkpoint(candidate)
    raise FileNotFoundError(
        "The evaluated model is not installed. Run "
        "corn-leaf install-model /path/to/best_validation_model.pt "
        "or pass --model /path/to/best_validation_model.pt."
    )


def install_checkpoint(source: Path) -> Path:
    source = verify_checkpoint(source)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE_PATH.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        copyfile(source, staged)
        verify_checkpoint(staged)
        staged.replace(CACHE_PATH)
    finally:
        staged.unlink(missing_ok=True)
    return CACHE_PATH
