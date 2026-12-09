"""Create a small, fixed validation manifest from the public Imagenette archive."""

import argparse
import csv
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("imagenet_class_index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mapping = json.loads(args.imagenet_class_index.read_text())
    labels = {record[0]: int(index) for index, record in mapping.items()}
    with tarfile.open(args.archive, "r:gz") as archive:
        groups = defaultdict(list)
        for item in archive:
            path = PurePosixPath(item.name)
            if item.isfile() and len(path.parts) == 4 and path.parts[1] == "val":
                if path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                    groups[path.parts[2]].append(item)
        if len(groups) != 10 or any(key not in labels or len(images) < 5 for key, images in groups.items()):
            raise ValueError("Expected ten labeled Imagenette validation directories")
        args.output.mkdir()
        with (args.output / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "label", "wnid", "sha256"])
            for wnid, images in sorted(groups.items()):
                for index, image in enumerate(sorted(images, key=lambda item: item.name)[:5]):
                    image_name = f"{wnid}-{index}{PurePosixPath(image.name).suffix.lower()}"
                    with archive.extractfile(image) as member:
                        payload = member.read()
                    (args.output / image_name).write_bytes(payload)
                    writer.writerow([image_name, labels[wnid], wnid, hashlib.sha256(payload).hexdigest()])


if __name__ == "__main__":
    main()
