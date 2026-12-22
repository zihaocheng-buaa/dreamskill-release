"""List repository comments or reject additions relative to a Git revision."""

import argparse
from bisect import bisect_right
from collections import Counter
from io import StringIO
import os
from pathlib import Path
import re
import subprocess
import tokenize

from pygments.lexers import get_lexer_by_name
from pygments.token import Comment


LANGUAGES = {
    ".py": "python", ".pyi": "python", ".mts": "typescript", ".ts": "typescript",
    ".js": "javascript", ".mjs": "javascript", ".css": "css", ".html": "html",
    ".svg": "xml", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
    ".sh": "bash", ".tex": "tex", ".mmd": "mermaid",
}


def language(path):
    if path.name in {".containerignore", ".gitignore"}:
        return "ignore"
    if path.name.split(".")[0] in {"Containerfile", "Dockerfile"}:
        return "docker"
    if path.as_posix() == "scripts/dev" or path.name == ".env.example":
        return "bash"
    return LANGUAGES.get(path.suffix)


def spans(source, lang):
    if lang == "python":
        starts = [0, *(m.end() for m in re.finditer("\n", source))]
        for token in tokenize.generate_tokens(StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                line, column = token.start
                if line == 1 and column == 0 and token.string.startswith("#!"):
                    continue
                if line <= 2 and re.match(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+", token.line):
                    continue
                yield starts[line - 1] + column, token.string
    elif lang in {"ignore", "mermaid"}:
        pattern = r"^#[^\n]*" if lang == "ignore" else r"^[ \t]*(%%(?!\{)[^\n]*)"
        for match in re.finditer(pattern, source, re.M):
            yield match.start(match.lastindex or 0), match.group(match.lastindex or 0)
    else:
        for offset, kind, value in get_lexer_by_name(lang).get_tokens_unprocessed(source + "\n"):
            if kind not in Comment or kind in Comment.Preproc:
                continue
            if offset == 0 and value.startswith("#!") and lang in {"bash", "javascript", "typescript"}:
                continue
            yield offset, value.rstrip("\r\n")


def git_paths(*args):
    data = subprocess.check_output(["git", *args, "-z"])
    return {Path(os.fsdecode(p)) for p in data.split(b"\0") if p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="list all comment locations")
    mode.add_argument("--base", default="HEAD", help="compare the working tree to this revision")
    args = parser.parse_args()
    os.chdir(os.fsdecode(subprocess.check_output(["git", "rev-parse", "--show-toplevel"]).rstrip(b"\n")))
    paths = git_paths("ls-files", "--cached", "--others", "--exclude-standard")
    if not args.inventory:
        base = subprocess.check_output(["git", "rev-parse", "--verify", f"{args.base}^{{commit}}"], text=True).strip()
        old_paths = git_paths("ls-tree", "-r", "--name-only", base)
    failed = False
    for path in sorted(paths):
        lang = language(path)
        if not lang or path.is_symlink() or not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        comments = list(spans(source, lang))
        if not comments:
            continue
        allowed = Counter()
        if not args.inventory and path in old_paths:
            old = subprocess.check_output(["git", "show", f"{base}:{path}"]).decode("utf-8").replace("\r\n", "\n")
            allowed.update(value for _, value in spans(old, lang))
        newlines = [m.start() for m in re.finditer("\n", source)]
        for offset, value in comments:
            if allowed[value]:
                allowed[value] -= 1
                continue
            line = bisect_right(newlines, offset) + 1
            print(f"{path}:{line}: {value.splitlines()[0]}")
            failed = True
    return int(failed and not args.inventory)


if __name__ == "__main__":
    raise SystemExit(main())
