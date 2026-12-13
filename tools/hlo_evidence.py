"""Check the HLO-S2 evidence and optionally rebuild the original download packages."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts/hlo-s2"


def verify():
    hashes = {}
    for row in (STUDY / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = row.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        hashes[name] = digest
    models = [value for name, value in hashes.items() if name.endswith(".safetensors")]
    if len(models) != 6 or len(set(models)) != 6:
        raise ValueError("Expected six distinct LoRA adapters")
    print(f"Verified {len(hashes)} files including six adapters")
    return hashes


def export(destination, hashes):
    archives = json.loads((STUDY / "archives.json").read_text())
    destination.mkdir(parents=True, exist_ok=False)
    for name, spec in archives.items():
        target = destination / name
        with ZipFile(target, "x") as archive:
            for member, source, when, mode in spec["entries"]:
                if source not in hashes:
                    raise ValueError(f"Unverified source {source}")
                date = (int(when[:4]), *(int(when[i : i + 2]) for i in range(4, 14, 2)))
                info = ZipInfo(member, date)
                info.create_system = 3
                info.external_attr = mode
                archive.writestr(info, (ROOT / source).read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(target) as archive:
            for member, source, *_ in spec["entries"]:
                if hashlib.sha256(archive.read(member)).hexdigest() != hashes[source]:
                    raise ValueError(f"Invalid archive member {member}")
        identical = hashlib.sha256(target.read_bytes()).hexdigest() == spec["sha256"]
        print(name, "original ZIP hash" if identical else "verified contents, different compression")
    table = "results/hlo-s2/resource_comparison.csv"
    (destination / Path(table).name).write_bytes((ROOT / table).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="New directory for all ZIP files and the CSV")
    args = parser.parse_args()
    verified = verify()
    if args.export:
        export(args.export, verified)
