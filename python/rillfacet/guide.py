"""``python -m rillfacet.guide``: how to use rillfacet from code, for coding agents.

Prints guide.md, which ships with the package: which API makes which output,
recipes to paste, and what usually goes wrong.
"""

import pathlib
import sys


def main() -> int:
    text = pathlib.Path(__file__).with_name("guide.md").read_text(encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))      # whatever the console's encoding
    return 0


if __name__ == "__main__":
    sys.exit(main())
