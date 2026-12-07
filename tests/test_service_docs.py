"""docs/8-SERVICE.md says what the service does: variables, topics, error messages."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "8-SERVICE.md").read_text(encoding="utf-8")
SERVICE = ROOT / "dardcollect" / "service"
CODE = {p.name: p.read_text(encoding="utf-8") for p in SERVICE.glob("*.py")}
ALL = " ".join(CODE.values())


def test_every_environment_variable_in_the_code_is_documented_and_used():
    used = set(re.findall(r"DARDCOLLECT_SERVICE_[A-Z0-9_]+", ALL))
    documented = set(re.findall(r"`(DARDCOLLECT_SERVICE_[A-Z0-9_]+)`", DOC))
    assert used and used == documented, used ^ documented


def test_every_topic_is_documented():
    from dardcollect.service.settings import Topics

    for name in Topics().all():
        assert f"`{name}`" in DOC, name


def test_every_error_message_is_documented():
    texts = re.findall(r'(?:BadRequest|CropError)\(\s*f?"([^"]+)"', CODE["handler.py"])
    texts += re.findall(
        r'CropError\(\s*"([^"]+)"', (ROOT / "dardcollect" / "gend_crops.py").read_text()
    )
    assert len(texts) >= 12
    for text in texts:
        stem = text.split("{")[0].rstrip("'( ")
        assert stem[:28] in DOC, f"undocumented message: {text}"
    assert "internal error while preparing the resource" in DOC


def test_the_documented_response_schema_exists():
    assert (ROOT / "contracts" / "service" / "preprocessing_response_body.schema.json").is_file()
