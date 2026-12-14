"""The Space folders are built offline; no Hugging Face call is made here."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deploy_spaces", ROOT / "scripts" / "deploy_spaces.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_stage_space_has_dockerfile_readme_and_code(tmp_path):
    for kind in deploy.SPACES:
        out = deploy.stage_space(kind, tmp_path / kind, "https://github.com/example/repo")
        assert (out / "Dockerfile").read_text() == (ROOT / deploy.SPACES[kind]["dockerfile"]).read_text()
        readme = (out / "README.md").read_text()
        assert readme.startswith("---\n") and "sdk: docker" in readme and "app_port: 7860" in readme
        assert (out / "src" / "gridstress").is_dir()
        assert (out / "scripts" / "pull_state.py").exists()
        assert not list(out.rglob("__pycache__"))
        # every COPY source in the Dockerfile exists in the staged folder
        for line in (out / "Dockerfile").read_text().splitlines():
            if line.startswith("COPY "):
                for src in line.split()[1:-1]:
                    assert (out / src).exists(), (kind, src)


def test_short_description_fits_hf_limit(tmp_path):
    for kind in deploy.SPACES:
        readme = (deploy.stage_space(kind, tmp_path / kind, "u")).joinpath("README.md").read_text()
        short = next(line for line in readme.splitlines() if line.startswith("short_description:"))
        assert len(short.split(":", 1)[1].strip()) <= 60
