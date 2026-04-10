from pathlib import Path

from anima_whippet.config import load_config


def test_load_default_config():
    cfg = load_config()
    assert cfg.project.codename == "WHIPPET"
    assert cfg.paper.arxiv_id == "2501.05885"
    assert cfg.yolo26.default_scale == "m"
    assert cfg.paths.generated_model_dir == Path.cwd() / "configs" / "models"
