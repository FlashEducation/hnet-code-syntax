#!/usr/bin/env python3
"""Fetch small permissively licensed code corpora via shallow git clones.

Sources (all MIT / BSD-3-Clause / Apache-2.0):
  Python:     pallets/flask (BSD-3), pallets/click (BSD-3),
              pallets/werkzeug (BSD-3), psf/requests (Apache-2.0)
  JavaScript: expressjs/express (MIT), axios/axios (MIT),
              moment/moment (MIT), preactjs/preact (MIT)
  C#:         JamesNK/Newtonsoft.Json (MIT), serilog/serilog (Apache-2.0)
  Java:       google/gson (Apache-2.0), FasterXML/jackson-core (Apache-2.0)

Clones land in data/raw/<lang>/<repo>. Run once; build_splits.py does the rest.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

REPOS = {
    "python": [
        ("https://github.com/pallets/flask.git", "flask"),
        ("https://github.com/pallets/click.git", "click"),
        ("https://github.com/pallets/werkzeug.git", "werkzeug"),
        ("https://github.com/psf/requests.git", "requests"),
        ("https://github.com/pallets/jinja.git", "jinja"),
        ("https://github.com/python-attrs/attrs.git", "attrs"),
    ],
    "javascript": [
        ("https://github.com/expressjs/express.git", "express"),
        ("https://github.com/axios/axios.git", "axios"),
        ("https://github.com/moment/moment.git", "moment"),
        ("https://github.com/preactjs/preact.git", "preact"),
    ],
    "csharp": [
        ("https://github.com/JamesNK/Newtonsoft.Json.git", "newtonsoft"),
        ("https://github.com/serilog/serilog.git", "serilog"),
    ],
    "java": [
        ("https://github.com/google/gson.git", "gson"),
        ("https://github.com/FasterXML/jackson-core.git", "jackson-core"),
    ],
}


def main() -> int:
    for lang, repos in REPOS.items():
        for url, name in repos:
            dest = RAW / lang / name
            if dest.exists():
                print(f"skip {lang}/{name} (exists)")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"clone {url} -> {dest}")
            r = subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch", url, str(dest)],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                print(f"FAILED {url}\n{r.stderr[-500:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
