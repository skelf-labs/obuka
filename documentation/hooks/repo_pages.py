"""MkDocs hook: publish files from the repository root as site pages.

CLAIMS.md, CHANGELOG.md, CONTRIBUTING.md and the README's "What doesn't work
yet" section are rendered under project/ so the site never drifts from them.
The files in docs/project/ are placeholders; their content is replaced here at
build time.
Relative links in those files point at repository paths outside docs_dir, so
they are rewritten to absolute GitHub URLs (blob/ for files, tree/ for
directories); otherwise `mkdocs build --strict` would reject them.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/skelf-labs/obuka"

# site page -> (repository file, README heading to extract or None, page title or None)
PAGES = {
    "project/claims.md": ("CLAIMS.md", None, None),
    "project/limitations.md": ("README.md", "## What doesn't work yet", "What doesn't work yet"),
    "project/changelog.md": ("CHANGELOG.md", None, None),
    "project/contributing.md": ("CONTRIBUTING.md", None, None),
}

_INLINE = re.compile(r"(\]\()([^)\s]+)(\))")
_HREF = re.compile(r'(href=")([^"]+)(")')
_REFDEF = re.compile(r"^(\[[^\]]+\]:[ \t]*)(\S+)()", re.MULTILINE)


def _absolute(target: str) -> str:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith("#"):
        return target
    path, _, anchor = target.partition("#")
    if path.startswith("./"):
        path = path[2:]
    kind = "tree" if (REPO / path).is_dir() else "blob"
    url = f"{GITHUB}/{kind}/main/{path.rstrip('/')}"
    return f"{url}#{anchor}" if anchor else url


def _rewrite(text: str) -> str:
    for pattern in (_INLINE, _HREF, _REFDEF):
        text = pattern.sub(lambda m: m.group(1) + _absolute(m.group(2)) + m.group(3), text)
    return text


def _section(text: str, heading: str) -> str:
    start = text.index(heading + "\n") + len(heading) + 1
    end = text.find("\n## ", start)
    return text[start:] if end == -1 else text[start:end]


def _content(source: str, heading: str | None, title: str | None) -> str:
    text = (REPO / source).read_text(encoding="utf-8")
    if heading:
        body = _section(text, heading)
        text = (
            f"# {title}\n\n"
            f"This page is the \"{title}\" section of the "
            f"[README]({GITHUB}/blob/main/README.md), published as is.\n{body}"
        )
    return _rewrite(text)


def on_page_markdown(markdown, page, config, files):
    entry = PAGES.get(page.file.src_uri)
    return _content(*entry) if entry else markdown


def on_page_context(context, page, config, nav):
    entry = PAGES.get(page.file.src_uri)
    if entry:
        page.edit_url = f"{GITHUB}/edit/main/{entry[0]}"
    return context
