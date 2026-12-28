# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repo_paths import repo_root

DOCS_PACKAGES = ("sphinx", "sphinx_design", "sphinx_llm", "sphinx_markdown_builder")
HAVE_DOCS_PACKAGES = all(importlib.util.find_spec(name) for name in DOCS_PACKAGES)

CONF = """\
import sys

sys.path.insert(0, {ext!r})
extensions = ["sphinx_llm.txt", "markdown_nodes"]
"""

# The shape of a page that includes a Markdown file carrying its own license comment.
PAGE = """\
.. First notice.
.. Second notice.

.. raw:: html

   <!--
   Third notice.
   -->

Guide
=====

Opening paragraph.

.. code-block:: bash

   echo hello

Last section
------------

Closing paragraph.
"""


def lines_a_reader_shows(markdown):
    """Lines outside HTML comment blocks, which CommonMark opens only at a line start."""
    shown, in_comment = [], False
    for line in markdown.splitlines():
        if not in_comment and line.lstrip().startswith("<!--"):
            in_comment = True
        if in_comment:
            in_comment = "-->" not in line
        else:
            shown.append(line)
    return shown


@unittest.skipUnless(HAVE_DOCS_PACKAGES, "needs the packages in docs/requirements.txt")
class MarkdownNodesTests(unittest.TestCase):
    def build(self, page):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source, output = Path(tmp.name, "source"), Path(tmp.name, "output")
        source.mkdir()
        ext = str(repo_root() / "docs/source/_ext")
        (source / "conf.py").write_text(CONF.format(ext=ext), encoding="utf-8")
        (source / "index.rst").write_text(page, encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "sphinx", "-b", "llms-markdown", "-W", "-q"]
            + ["-t", "sphinx_llm_markdown", str(source), str(output)],
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return (output / "index.md").read_text(encoding="utf-8")

    def test_a_comment_ends_its_block_and_every_notice_is_kept(self):
        markdown = self.build(PAGE)
        self.assertIn(
            "<!-- First notice. -->\n<!-- Second notice. -->\n\n"
            "<!--\nThird notice.\n-->\n",
            markdown,
        )

    def test_the_page_survives_a_reader_that_parses_html(self):
        shown = lines_a_reader_shows(self.build(PAGE))
        leaked = [line for line in shown if "<!--" in line or "-->" in line]
        self.assertEqual(leaked, [])
        self.assertNotIn("Third notice.", shown)
        headings = [line for line in shown if line.startswith("#")]
        self.assertEqual(headings, ["# Guide", "## Last section"])
        self.assertIn("echo hello", shown)
        self.assertIn("Closing paragraph.", shown)


if __name__ == "__main__":
    unittest.main()
