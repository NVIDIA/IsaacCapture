# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directives that render the Human-1M validation rule reference from the writer's rule registry."""

from __future__ import annotations

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.ext.autodoc.mock import mock
from sphinx.util.docutils import SphinxDirective
from sphinx.util.nodes import nested_parse_with_titles

# The registry imports numpy-using modules the docs environment does not install.
_MOCKED = ["numpy", "pyarrow", "cv2"]


class _RegistryDirective(SphinxDirective):
    """Parse the text a ``data_quality_toolkit`` renderer returns as if it were written on the page."""

    renderer = ""

    def run(self):
        with mock(_MOCKED):
            from data_quality_toolkit.human1m.writer.validator import rules

            text = getattr(rules, self.renderer)()
        container = nodes.Element()
        source = f"<{self.name}>"
        nested_parse_with_titles(
            self.state, StringList(text.splitlines(), source), container
        )
        return container.children


class RulesDirective(_RegistryDirective):
    """``.. human1m-validation-rules::`` lists every finding code under the level that first runs it."""

    renderer = "render_reference_rst"


class ThresholdsDirective(_RegistryDirective):
    """``.. human1m-validation-thresholds::`` is the table of capture thresholds with their defaults and units."""

    renderer = "render_thresholds_rst"


def setup(app):
    app.add_directive("human1m-validation-rules", RulesDirective)
    app.add_directive("human1m-validation-thresholds", ThresholdsDirective)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
