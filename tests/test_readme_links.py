import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _load_hatch_build():
    spec = importlib.util.spec_from_file_location(
        "hatch_build",
        ROOT / "hatch_build.py",
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readme_uses_relative_repo_links() -> None:
    assert "](src/clear_head/cbt/thought_record/card.md)" in README
    assert "](src/clear_head/cbt/evidence/card.md)" in README
    assert "](src/clear_head/cbt/dot/card.md)" in README
    assert "](src/clear_head/cbt/reframe/card.md)" in README
    assert "](CONTRIBUTING.md)" in README
    assert "](docs/integrating.md)" in README
    assert "](LICENSE)" in README
    assert "https://github.com/snakerzr/clear-head/blob/main/" not in README


def test_pypi_readme_rewrites_relative_links() -> None:
    hatch_build = _load_hatch_build()
    rewritten = hatch_build.rewrite_readme_for_pypi(README)

    assert (
        "](https://github.com/snakerzr/clear-head/blob/main/"
        "src/clear_head/cbt/thought_record/card.md)"
    ) in rewritten
    assert (
        "](https://github.com/snakerzr/clear-head/blob/main/CONTRIBUTING.md)"
    ) in rewritten
    assert (
        "](https://github.com/snakerzr/clear-head/blob/main/docs/integrating.md)"
    ) in rewritten
    assert "](https://github.com/snakerzr/clear-head/blob/main/LICENSE)" in rewritten
    assert "](src/clear_head/cbt/thought_record/card.md)" not in rewritten
    assert "](CONTRIBUTING.md)" not in rewritten
