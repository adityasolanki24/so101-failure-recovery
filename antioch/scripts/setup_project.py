"""Give each checkout a stable, distinct Antioch project identity (writes antioch.yaml, which is gitignored)."""

from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT / "antioch.yaml"
    if target.exists():
        print(f"Keeping existing {target}")
        return
    template = (ROOT / "antioch.example.yaml").read_text()
    with target.open("x") as file:
        file.write(template.replace("so101-REPLACE-WITH-UNIQUE-ID", f"so101-{uuid4().hex}"))
    print(f"Created {target}; keep this file for later runs (do not commit it).")


if __name__ == "__main__":
    main()
