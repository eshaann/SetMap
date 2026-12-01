"""Download the official MusiCNN graph and model metadata."""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from setmap.ai_model import MODEL_BYTES, MODEL_NAME, MODEL_URL, model_directory, validate_artifacts


def main() -> None:
    folder = model_directory()
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        staging = Path(staging)
        graph = staging / f"{MODEL_NAME}.pb"
        metadata = staging / f"{MODEL_NAME}.json"
        for file, max_bytes in ((graph, MODEL_BYTES), (metadata, 256 * 1024)):
            with urlopen(f"{MODEL_URL}{file.suffix}", timeout=45) as response:
                payload = response.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise ValueError(f"Unexpected download size for {file.name}")
            file.write_bytes(payload)
        validate_artifacts(graph, metadata)
        graph.replace(folder / graph.name)
        metadata.replace(folder / metadata.name)
    print(f"Installed {MODEL_NAME} in {folder}")


if __name__ == "__main__":
    main()
