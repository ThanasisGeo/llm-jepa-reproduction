import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_decision_named_in_the_code_exists():
    text = (ROOT / "DECISIONS.md").read_text()
    listed = set(re.findall(r"^\| \[(D\d+)\]", text, re.M))
    explained = set(re.findall(r"^## (D\d+) ", text, re.M))
    assert listed == explained
    files = [*ROOT.glob("llmjepa/*.py"), *ROOT.glob("scripts/*.py")]
    used = set(re.findall(r"\bD\d+\b", "".join(f.read_text() for f in files)))
    assert used and used <= explained, used - explained
