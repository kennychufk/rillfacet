"""Lists the examples, or prints one."""

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).parent


def scripts() -> dict:
    """Name -> path of every example."""
    return {p.stem: p for p in sorted(HERE.glob("*.py")) if not p.stem.startswith("_")}


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    found = scripts()
    if len(args) == 2 and args[0] == "show" and args[1] in found:
        print(found[args[1]].read_text(encoding="utf-8"), end="")
        return 0
    if args:
        print(f"usage: python -m rillfacet.examples [show NAME]\nNAME: {', '.join(found)}", file=sys.stderr)
        return 2
    for name, path in found.items():
        summary = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))).splitlines()[0]
        print(f"{name:<12} {summary}")
    print("\nRun one:   python -m rillfacet.examples.NAME\nRead one:  python -m rillfacet.examples show NAME")
    return 0


if __name__ == "__main__":
    sys.exit(main())
