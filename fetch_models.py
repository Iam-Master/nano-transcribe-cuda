"""Fetch and verify only the two GGUFs supported by this engine."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent / "models"
FILES = (
    (
        "cohere-transcribe-2.0-nano-gguf",
        "e964315c3683c5c767418452ccce0819f455ac11",
        "cohere-transcribe-2.0-nano-Q8_0.gguf",
        "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
    ),
    (
        "silero-vad-v6.2-gguf",
        "a9b2d61c20ae4ddf3644edb34969e8185a485448",
        "silero-vad-v6.2-F32.gguf",
        "0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6",
    ),
)


def verify(path, expected):
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the file and retry.")


def fetch(repo, revision, filename, digest):
    target = ROOT / filename
    if target.exists():
        verify(target, digest)
    else:
        url = f"https://huggingface.co/handy-computer/{repo}/resolve/{revision}/{filename}"
        print(f"Downloading {filename} ...", flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            partial = Path(temp) / filename
            with urllib.request.urlopen(url, timeout=120) as src, partial.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            verify(partial, digest)
            partial.rename(target)
    print(f"Verified {filename}")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for record in FILES:
        fetch(*record)
