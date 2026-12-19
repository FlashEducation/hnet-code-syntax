#!/usr/bin/env python3
"""Build train/val/test byte splits per language from data/raw clones.

Controls (per plan section 3, scaled to CPU):
  - identical byte budgets per language: train 3,000,000 / val 150,000 /
    test 250,000 bytes (plan proposed 100 MB train for GPU; see README)
  - comments kept; line endings normalized to LF; UTF-8 only
  - exact-content dedup (sha256) before splitting, so no file appears twice
  - minified files excluded: name contains .min. or any line > 2000 chars
  - generated/vendored dirs excluded; per-file cap 200 KB
  - deterministic file order (seeded shuffle) so splits are reproducible

Outputs per language in data/splits/<lang>/:
  train.bin, val.bin, test.bin   concatenated bytes (files joined by LF)
  test_files/                    the individual test files (for ground truth)
  test_manifest.json             test file names in test.bin order + offsets
Plus data/splits/manifest.json with sources, licenses, and sizes.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"

EXT = {"python": ".py", "javascript": ".js", "csharp": ".cs", "java": ".java"}
SKIP_DIRS = {"node_modules", "dist", "build", "bin", "obj", ".git", "vendor",
             "target", "out", "packages"}
MAX_FILE = 200_000
BUDGETS = {"test": 250_000, "val": 150_000, "train": 3_000_000}
SEED = 1234

SOURCES = {
    "python": [
        ("pallets/flask", "BSD-3-Clause"), ("pallets/click", "BSD-3-Clause"),
        ("pallets/werkzeug", "BSD-3-Clause"), ("pallets/jinja", "BSD-3-Clause"),
        ("psf/requests", "Apache-2.0"), ("python-attrs/attrs", "MIT"),
    ],
    "javascript": [
        ("expressjs/express", "MIT"), ("axios/axios", "MIT"),
        ("moment/moment", "MIT"), ("preactjs/preact", "MIT"),
    ],
    "csharp": [
        ("JamesNK/Newtonsoft.Json", "MIT"), ("serilog/serilog", "Apache-2.0"),
    ],
    "java": [
        ("google/gson", "Apache-2.0"), ("FasterXML/jackson-core", "Apache-2.0"),
    ],
}


def load_files(lang: str) -> list[tuple[str, bytes]]:
    ext = EXT[lang]
    files = []
    seen = set()
    for path in sorted((RAW / lang).rglob(f"*{ext}")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if ".min." in path.name:
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if len(raw) > MAX_FILE or not raw.strip():
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if max((len(line) for line in text.split("\n")), default=0) > 2000:
            continue  # minified or generated single-line blob
        data = text.encode("utf-8")
        h = hashlib.sha256(data).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        files.append((str(path.relative_to(RAW / lang)), data))
    return files


def main() -> int:
    manifest = {"budgets": BUDGETS, "seed": SEED, "languages": {}}
    for lang in EXT:
        files = load_files(lang)
        random.Random(SEED).shuffle(files)
        out = SPLITS / lang
        out.mkdir(parents=True, exist_ok=True)
        test_dir = out / "test_files"
        test_dir.mkdir(exist_ok=True)
        for old in test_dir.iterdir():
            old.unlink()

        splits: dict[str, list[tuple[str, bytes]]] = {"test": [], "val": [], "train": []}
        used = {"test": 0, "val": 0, "train": 0}
        for name, data in files:
            for split in ("test", "val", "train"):
                if used[split] + len(data) <= BUDGETS[split]:
                    splits[split].append((name, data))
                    used[split] += len(data) + 1
                    break

        sizes = {}
        for split, items in splits.items():
            blob = b"\n".join(d for _, d in items)
            (out / f"{split}.bin").write_bytes(blob)
            sizes[split] = {"bytes": len(blob), "files": len(items)}

        # test files individually + offsets inside test.bin
        entries = []
        offset = 0
        for i, (name, data) in enumerate(splits["test"]):
            flat = f"{i:04d}_" + name.replace("/", "__")
            (test_dir / flat).write_bytes(data)
            entries.append({"file": flat, "source": name,
                            "offset": offset, "n_bytes": len(data)})
            offset += len(data) + 1
        (out / "test_manifest.json").write_text(json.dumps(entries, indent=1))

        manifest["languages"][lang] = {
            "sources": [{"repo": r, "license": lic} for r, lic in SOURCES[lang]],
            "pool_files_after_filters": len(files),
            "splits": sizes,
        }
        print(lang, sizes)
    SPLITS.mkdir(parents=True, exist_ok=True)
    (SPLITS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
