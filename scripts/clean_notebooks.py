"""Remove notebook outputs and runtime metadata, or check for them before commit."""

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_CELL_KEYS = {
    "execution", "ExecuteTime", "executionInfo", "outputId", "colab",
    "collapsed", "scrolled", "trusted",
}


def clean_notebook(notebook):
    """Clear saved execution state while preserving source and notebook structure."""
    metadata = notebook.setdefault("metadata", {})
    metadata.pop("widgets", None)
    metadata.pop("signature", None)
    if "colab" in metadata:
        metadata["colab"] = {"provenance": [], "toc_visible": True}
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell_metadata = cell.setdefault("metadata", {})
        for key in RUNTIME_CELL_KEYS:
            cell_metadata.pop(key, None)
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if cleanup is needed.")
    args = parser.parse_args()
    changed = []
    paths = sorted(REPO_ROOT.glob("*.ipynb"))
    for path in paths:
        original = json.loads(path.read_text(encoding="utf-8"))
        cleaned = clean_notebook(json.loads(json.dumps(original)))
        if original == cleaned:
            continue
        changed.append(path.name)
        if not args.check:
            path.write_text(
                json.dumps(cleaned, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    if args.check and changed:
        print("Notebooks contain execution state: " + ", ".join(changed))
        return 1
    print(f"Checked {len(paths)} notebooks; {len(changed)} required cleanup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
