"""Optional acquisition of an explicitly requested, pinned vision checkpoint."""

import hashlib
import shutil
import tempfile
from pathlib import Path

REVISION = "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
SOURCE = "mlx-community/Qwen3.5-4B-4bit"
ROOT = Path.home() / "Library/Application Support/Pip/Models"
FILES = {
    "chat_template.jinja": "a585dec894e63da457d9440ec6aa7caa16d20860",
    "config.json": "cb3e1a878a5c4a0505e0c9967da45820b2ca6bd3",
    "model.safetensors": "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db",
    "model.safetensors.index.json": "40196ba58595ef9b3fad25a8a6daf3288b953c19",
    "preprocessor_config.json": "2ea84a437d448ff71b08df68fdd949d5cc4ebb64",
    "processor_config.json": "7ad6acdf4203f22b7b990e36ccc3a1fe38563d5e",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    "tokenizer_config.json": "a068e2468cff426a9b105006e74e044030a6faf4",
    "video_preprocessor_config.json": "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe",
    "vocab.json": "0aa0ce0658d60ac4a5d609f4eadb0e8e43514176",
}


def verify(path):
    for name, want in FILES.items():
        file = path / name
        if len(want) == 64:
            h = hashlib.sha256()
        else:
            h = hashlib.sha1(f"blob {file.stat().st_size}\0".encode())
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise ValueError("Integrity check failed for " + name)


def download():
    from huggingface_hub import snapshot_download

    ROOT.mkdir(mode=0o700, exist_ok=True, parents=True)
    dest = ROOT / REVISION
    if not dest.exists():
        if shutil.disk_usage(ROOT).free < 6_000_000_000:
            raise ValueError("At least 6 GB free space required")
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            path = Path(td)
            snapshot_download(
                SOURCE,
                revision=REVISION,
                allow_patterns=list(FILES),
                local_dir=path,
                token=False,
                max_workers=2,
            )
            verify(path)
            path.rename(dest)
    verify(dest)
    return dict(path=str(dest))
