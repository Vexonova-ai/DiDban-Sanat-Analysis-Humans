"""Compatibility entry point for the shared sequential video diagnostic."""

from scripts.analyze_video import main as analyze_main


def main(argv: list[str] | None = None) -> int:
    """Preserve the diagnostic's sequential, AVI-export defaults."""
    return analyze_main(argv, legacy=True)


if __name__ == "__main__":
    raise SystemExit(main())
