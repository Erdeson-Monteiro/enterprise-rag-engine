"""Index the sample corpus of the benchmark into a running API, to have something to ask about.

Uses only the standard library. Set API_URL and API_KEY when they differ from the defaults.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATASET = Path(__file__).parents[1] / "eval" / "dataset.json"


def main() -> None:
    url = os.getenv("API_URL", "http://localhost:8000").rstrip("/") + "/documents"
    documents = json.loads(DATASET.read_text(encoding="utf-8"))["documents"]
    request = urllib.request.Request(  # noqa: S310 - the URL comes from whoever runs the script.
        url,
        data=json.dumps({"documents": documents}).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": os.getenv("API_KEY", "")},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            print(json.load(response))
    except urllib.error.HTTPError as exc:
        sys.exit(f"HTTP {exc.code}: {exc.read().decode()}")
    except urllib.error.URLError as exc:
        sys.exit(f"API unreachable at {url}: {exc.reason}")


if __name__ == "__main__":
    main()
