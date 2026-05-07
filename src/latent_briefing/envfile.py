"""Generate a minimal local .env from shell startup secrets."""

from pathlib import Path

SECRET_NAMES: tuple[str, ...] = ("OPENROUTER_API_KEY", "WANDB_API_KEY", "HF_WRITE_TOKEN")


def _extract_assignment(line: str, name: str) -> str | None:
    stripped = line.strip()
    prefixes = (f"export {name}=", f"{name}=")
    for prefix in prefixes:
        if stripped.startswith(prefix):
            return stripped.removeprefix(prefix).strip()
    return None


def generate_envfile(source: Path, destination: Path) -> list[str]:
    if not source.exists():
        raise FileNotFoundError(f"source shell file does not exist: {source}")

    found: dict[str, str] = {}
    for line in source.read_text().splitlines():
        for name in SECRET_NAMES:
            value = _extract_assignment(line, name)
            if value is not None:
                found[name] = value

    lines = [f"{name}={found[name]}" for name in SECRET_NAMES if name in found]
    destination.write_text("\n".join(lines) + ("\n" if lines else ""))
    return [name for name in SECRET_NAMES if name in found]


def main() -> None:
    copied = generate_envfile(Path.home() / ".zshrc", Path(".env"))
    print(f"wrote .env with: {', '.join(copied) if copied else 'no matching secrets'}")
