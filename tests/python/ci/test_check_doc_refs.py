# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repo_paths import repo_root

spec = importlib.util.spec_from_file_location(
    "check_doc_refs", repo_root() / "scripts/check_doc_refs.py"
)
doc_refs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doc_refs)

RST = """\
Title
=====

.. code-block:: python

   import os
   from isaaccapture.real import thing

   from isaaccapture.missing_a import thing
   import isaaccapture.missing_b
"""

MD = """\
# Title

```python

import os
from isaaccapture.real import thing

import isaaccapture.missing_c
from isaaccapture.missing_d import thing
```

```py
import isaaccapture.missing_e
```
"""


def _line_of(source: str, text: str) -> int:
    """Return the 1-based line of the only line in source that contains text."""
    (line,) = [
        number
        for number, content in enumerate(source.splitlines(), start=1)
        if text in content
    ]
    return line


class ImportLineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        package = self.root / doc_refs.PYTHON_ROOT / "isaaccapture"
        package.mkdir(parents=True)
        (package / "real.py").write_text("thing = 1\n")

    def reported(self, name: str, source: str) -> dict[str, int]:
        """Return {module: reported line} for the broken imports in source."""
        path = self.root / name
        path.write_text(source)
        found = {}
        for problem in doc_refs._check(self.root, path):
            location, _, module = problem.partition(
                f": documented import does not resolve under {doc_refs.PYTHON_ROOT}/: "
            )
            found[module] = int(location.rsplit(":", 1)[1])
        return found

    def test_rst_import_is_reported_on_its_own_line(self):
        self.assertEqual(
            self.reported("page.rst", RST),
            {
                "isaaccapture.missing_a": _line_of(RST, "missing_a"),
                "isaaccapture.missing_b": _line_of(RST, "missing_b"),
            },
        )

    def test_markdown_import_is_reported_on_its_own_line(self):
        self.assertEqual(
            self.reported("page.md", MD),
            {
                "isaaccapture.missing_c": _line_of(MD, "missing_c"),
                "isaaccapture.missing_d": _line_of(MD, "missing_d"),
                "isaaccapture.missing_e": _line_of(MD, "missing_e"),
            },
        )


if __name__ == "__main__":
    unittest.main()
