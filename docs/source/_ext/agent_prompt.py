# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``agent-prompt``: one copyable prompt for a coding agent on a procedure page.

The argument completes "Help me ...". Content lines follow the template after a
blank line and are copied as written. ``:code-file:`` names one repository path
in those lines to link at the ref of a named build.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar
from urllib.parse import quote

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

SITE = "https://nvidia.github.io/IsaacCapture"
REPO = "https://github.com/NVIDIA/IsaacCapture"
AGENT_DOC = "for_agents"

LEAD_IN = "Copy this prompt to your coding agent as it is. The agent asks you for what it needs."

FULL = (
    'Read "For agents" ({agent_url})\n'
    "and the procedure\n"
    "({page_url}).\n"
    "Ask me to paste any unavailable page."
)
PROCEDURE_URL = (
    "Read the procedure at {page_url}.\nIf you can't access it, ask me to paste it."
)
# A plain build cannot tell where it will be published, so this form names no address.
SITE_UNKNOWN = (
    'Read "{page_title}" ({page_path}, relative to docs/source/).\n'
    "If you can't access it, ask me to paste it."
)
TEMPLATE = """\
Help me {task}.
{read}
When a choice is mine, ask one question at a time and list the options you found. Wait
for my answer before any action that depends on it. A skipped question is not a yes.
Answer documentation questions without accessing my machine. Before acting, check
relevant versions, host and container details where possible.
Stay within my request. Flag applicable warnings first.
Pause only the affected action for physical steps, licence acceptance or real device
effects. Get my approval before privileged changes, destructive operations or
external publication.
Report gaps, verified results and what remains for me."""


def _ref(config):
    """Ref sphinx-multiversion is building, or "" on a plain build."""
    return getattr(config, "smv_current_version", "")


def prompt_text(task, body, *, ref, has_agent_doc, docname, title, path, code_file):
    """Return the text to copy for one page."""
    if ref:
        site = f"{SITE}/{quote(ref)}"
        page_url = f"{site}/{quote(docname)}.html"
        if has_agent_doc:
            agent_url = f"{site}/{AGENT_DOC}.html"
            read = FULL.format(agent_url=agent_url, page_url=page_url)
        else:
            read = PROCEDURE_URL.format(page_url=page_url)
        if code_file:
            body = body.replace(code_file, f"{REPO}/blob/{quote(ref)}/{code_file}")
    else:
        read = SITE_UNKNOWN.format(page_title=title, page_path=path)
    text = TEMPLATE.format(task=task, read=read)
    return f"{text}\n\n{body}" if body else text


class AgentPrompt(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True
    has_content = True
    option_spec: ClassVar[dict] = {"code-file": directives.unchanged_required}

    def run(self):
        page = self.state.document.next_node(nodes.section)
        if page is None:
            raise self.error("agent-prompt goes below the page title.")
        body = "\n".join(self.content)
        code_file = self.options.get("code-file")
        if code_file:
            if code_file not in body:
                raise self.error(f":code-file: {code_file} is not in the content.")
            # The role's pre-commit check does not see this option.
            if not Path(self.env.srcdir, "..", "..", code_file).is_file():
                raise self.error(f":code-file: {code_file} is not in the repository.")
        text = prompt_text(
            " ".join(self.arguments[0].split()),
            body,
            # The ref and its pages. conf.py and app.confdir are the deploy checkout's.
            ref=_ref(self.config),
            has_agent_doc=AGENT_DOC in self.env.found_docs,
            docname=self.env.docname,
            title=page[0].astext(),
            path=Path(self.env.doc2path(self.env.docname, base=False)).as_posix(),
            code_file=code_file,
        )
        lead_in = nodes.paragraph(text=LEAD_IN)
        block = nodes.literal_block(text, text, language="text")
        self.set_source_info(lead_in)
        self.set_source_info(block)
        return [lead_in, block]


def _reread_for_new_form(app, env, added, changed, removed):
    """Prompts are fixed when a page is read, so a new ref or agent page outdates them."""
    form = (_ref(app.config), AGENT_DOC in env.found_docs)
    stale = getattr(env, "agent_prompt_form", form) != form
    env.agent_prompt_form = form
    return env.found_docs if stale else []


def setup(app):
    app.add_directive("agent-prompt", AgentPrompt)
    app.connect("env-get-outdated", _reread_for_new_form)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
