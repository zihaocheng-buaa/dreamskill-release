from pathlib import Path
import subprocess
import sys

from scripts.lint_comments import spans


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/lint_comments.py"


def test_literals_and_embedded_comments():
    examples = {
        "python": ('s = """# data"""  # rationale', ["# rationale"]),
        "typescript": ('const url = "https://a"; /* note */', ["/* note */"]),
        "html": ('<!doctype html><!-- a --><style>b{/* b */}</style><script>"//s"; // c\n</script>',
                 ["<!-- a -->", "/* b */", "// c"]),
        "yaml": ("x: |\n  # data\ny: 0 # reason", ["# reason"]),
        "bash": ("#!/bin/sh\necho '# data' # note", ["# note"]),
        "toml": ('x = "# tag" # why', ["# why"]),
    }
    for lang, (source, expected) in examples.items():
        assert [value for _, value in spans(source, lang)] == expected


def test_ratchet_compares_content_and_multiplicity(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    def lint():
        return subprocess.run([sys.executable, SCRIPT], cwd=tmp_path, capture_output=True, text=True)

    git("init", "-q")
    source = tmp_path / "module.py"
    source.write_text("x = 1  # existing\n# remove me\n")
    git("add", "module.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base")
    source.write_text("\nx = 1  # existing\n")
    assert lint().returncode == 0
    source.write_text("x = 1  # existing\n# existing\n")
    (tmp_path / "new.py").write_text('s = "# data"  # new\n')
    result = lint()
    assert result.returncode == 1
    assert result.stdout.splitlines() == ["module.py:2: # existing", "new.py:1: # new"]
