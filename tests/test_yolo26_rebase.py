from anima_whippet.yolo26_rebase import export_yolo26_yaml, render_yolo26_yaml


def test_render_yolo26_yaml_contains_custom_block():
    yaml_text = render_yolo26_yaml(scale="m", num_classes=10)
    assert "C2fFCA" in yaml_text
    assert "Detect" in yaml_text


def test_export_yolo26_yaml(tmp_path):
    output = export_yolo26_yaml(tmp_path / "whippet-yolo26m.yaml", scale="m", num_classes=10)
    assert output.exists()
    assert "WHIPPET YOLO26 rebase scaffold" in output.read_text(encoding="utf-8")
