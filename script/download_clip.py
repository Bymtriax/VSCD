from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
TARGET = Path(__file__).resolve().parents[1] / "weights" / "clip" / "ViT-L-14-336px.pt"
URL = f"https://openaipublic.azureedge.net/clip/models/{SHA256}/{TARGET.name}"


def verified(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == SHA256


def main():
    if TARGET.is_file() and verified(TARGET):
        print(f"Already verified: {TARGET}")
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TARGET.name} (934 MB)...", flush=True)
    with NamedTemporaryFile(dir=TARGET.parent, suffix=".part", delete=False) as file:
        temp = Path(file.name)
    try:
        with urlopen(URL, timeout=60) as response, temp.open("wb") as output:
            copyfileobj(response, output, length=1024 * 1024)
        if not verified(temp):
            raise ValueError("CLIP SHA-256 mismatch. The downloaded file was discarded.")
        temp.replace(TARGET)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Downloaded and verified: {TARGET}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"CLIP download failed: {error}")
