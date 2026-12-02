"""Install the official pretrained MSD-MusiCNN embedding graph."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from setmap.ai_model import model_directory
from setmap.similarity import DIGEST, NAME, SIZE, URL


def main() -> None:
    folder = model_directory()
    folder.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=45) as response:
        payload = response.read(SIZE + 1)
    if len(payload) != SIZE or sha256(payload).hexdigest() != DIGEST:
        raise ValueError("Unexpected graph size or digest")
    with TemporaryDirectory(dir=folder) as staging:
        graph = Path(staging) / f"{NAME}.pb"
        graph.write_bytes(payload)
        graph.replace(folder / graph.name)
    print(f"Installed {NAME} in {folder}")


if __name__ == "__main__":
    main()
