"""Check ICU message catalogues using the FormatJS parser through a local Node process."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def unique_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate catalogue key: {key}")
        value[key] = item
    return value


def review_localization(source: str, target: str) -> dict:
    """Compare nested JSON ICU catalogues. Check keys, empty translations, arguments,
    rich-text tags, literal select branches, exact plural branches and ICU syntax.
    Locale-specific plural categories may differ. Return JSON pointers and parse positions.
    """
    if len(source) > 250_000 or len(target) > 250_000:
        raise ValueError("Each catalogue must be at most 250,000 characters.")
    catalogues = {
        "source": json.loads(source, object_pairs_hook=unique_keys),
        "target": json.loads(target, object_pairs_hook=unique_keys),
    }
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js 20 or later on the MCP host.")
    result = subprocess.run(
        [node, str(Path(__file__).with_name("check.mjs"))],
        input=json.dumps(catalogues, ensure_ascii=False), encoding="utf-8",
        capture_output=True, timeout=12, check=False,
    )
    if result.returncode:
        raise ValueError("Catalogue checker failed: " + result.stderr[:1500].strip())
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogues", nargs="*", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.catalogues:
        if len(args.catalogues) != 2:
            parser.error("Provide source.json and target.json.")
        result = review_localization(*(path.read_text(encoding="utf-8-sig") for path in args.catalogues))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    from fastmcp import FastMCP

    server = FastMCP("localization-release-review")
    server.tool(review_localization)
    server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)


if __name__ == "__main__":
    main()
