# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run with the docs requirements installed (``docs/requirements.txt``)."""

import io
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import docutils_namespace, patch_docutils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repo_paths import repo_root

SITE = "https://nvidia.github.io/IsaacCapture"
LEAD_IN = "Copy this prompt to your coding agent as it is. The agent asks you for what it needs."
REST = """\
When a choice is mine, ask one question at a time and list the options you found. Wait
for my answer before any action that depends on it. A skipped question is not a yes.
Answer documentation questions without accessing my machine. Before acting, check
relevant versions, host and container details where possible.
Stay within my request. Flag applicable warnings first.
Pause only the affected action for physical steps, licence acceptance or real device
effects. Get my approval before privileged changes, destructive operations or
external publication.
Report gaps, verified results and what remains for me."""

WUJI = "device/hand_tracking/wuji_glove"
READER = "device/cameras/index"
PLUGIN = "device/cameras/add_camera"
TASKS = {
    WUJI: "set up Wuji gloves",
    READER: "add camera input to my application",
    PLUGIN: "add a camera plugin to Isaac Capture",
}
TITLES = {WUJI: "Wuji Glove", READER: "Cameras", PLUGIN: "Add a New Camera"}
README = "src/core/camera/README.md"
READER_BODY = """\
First ask me whether the application is in Python or C++. Then ask which camera it reads
and what uses the frames. Offer the cameras in my configuration file, if I have one.
Use Isaac Capture's CameraReader. Follow "Reading cameras" in
src/core/camera/README.md at the matching revision.
Do not link a camera SDK or start the plugin from the reader.
Hold each frame set only while its pixels are in use. Wait for any GPU or encoder
reads to finish before releasing it.
Check the result with camera_bench. Report the camera ID and frame timings."""
PLUGIN_BODY = """\
First ask me which camera model it is, which SDK it uses and where the SDK is installed.
Work in an Isaac Capture checkout. Follow steps 1–5 of "Add a New Camera" in
docs/source/device/cameras/add_camera.rst at the matching revision.
Before writing code, read "Publishing cameras" in src/core/camera/AGENTS.md. Follow
"Publishing cameras" and "Writing a camera plugin" in src/core/camera/README.md.
Use src/plugins/camera_synthetic as the template. Also use the existing camera plugin
under src/plugins/ closest to my SDK.
Test option handling and stream descriptions without hardware. Check that an unknown
option stops the plugin with an error that names it. Run the unit tests, clang-format
and pre-commit. Confirm they pass before calling the work complete.
Give me the documented commands for the tests that need the camera and for measuring
600 frame sets with camera_bench. Help me check that the plugin starts without a
camera and serves it when I plug it in. Check that the plugin stays up when I unplug
it and readers get frames again when I reconnect it. Confirm that camera_bench shows
zero skipped frame sets at the camera's rate. Record measured results in the plugin
README. Mark any outstanding hardware checks as unverified."""
BODIES = {WUJI: "", READER: READER_BODY, PLUGIN: PLUGIN_BODY}


def page(docname, options=""):
    body = "".join(f"   {line}\n" for line in BODIES[docname].splitlines())
    title = TITLES[docname]
    return (
        f"{title}\n{'=' * len(title)}\n\nIntroduction.\n\n"
        f".. agent-prompt:: {TASKS[docname]}\n{options}\n{body}\n"
        f".. _{docname.rsplit('/', 1)[-1]}-label:\n\nFirst section\n-------------\n\nText.\n"
    )


def expected(docname, read, body=None):
    text = f"Help me {TASKS[docname]}.\n{read}\n{REST}"
    body = BODIES[docname] if body is None else body
    return f"{text}\n\n{body}" if body else text


def full(ref, docname):
    return (
        f'Read "For agents" ({SITE}/{ref}/for_agents.html)\n'
        "and the procedure\n"
        f"({SITE}/{ref}/{docname}.html).\n"
        "Ask me to paste any unavailable page."
    )


def procedure_only(ref, docname):
    return (
        f"Read the procedure at {SITE}/{ref}/{docname}.html.\n"
        "If you can't access it, ask me to paste it."
    )


def plain(docname):
    return (
        f'Read "{TITLES[docname]}" ({docname}.rst, relative to docs/source/).\n'
        "If you can't access it, ask me to paste it."
    )


def linked(ref):
    return READER_BODY.replace(
        README, f"https://github.com/NVIDIA/IsaacCapture/blob/{ref}/{README}"
    )


class Copyable(HTMLParser):
    """Text under conf.py's ``copybutton_selector``: ``div.highlight pre, pre.literal-block``."""

    def __init__(self):
        super().__init__()
        self.blocks = []
        self.divs = []
        self.text = None

    def handle_starttag(self, tag, attrs):
        classes = (dict(attrs).get("class") or "").split()
        if tag == "div":
            self.divs.append("highlight" in classes)
        elif tag == "pre" and (any(self.divs) or "literal-block" in classes):
            self.text = []

    def handle_endtag(self, tag):
        if tag == "div":
            self.divs.pop()
        elif tag == "pre" and self.text is not None:
            # sphinx-copybutton drops one final newline.
            self.blocks.append("".join(self.text).removesuffix("\n"))
            self.text = None

    def handle_data(self, data):
        if self.text is not None:
            self.text.append(data)


class AgentPromptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Like sphinx-multiversion: conf.py from the deploy checkout, pages from the ref.
        self.confdir = self.root / "deploy/docs/source"
        self.srcdir = self.root / "ref/docs/source"
        self.outdir = self.root / "html"
        self.write(
            self.confdir / "conf.py",
            f"import sys\nsys.path.insert(0, {str(repo_root() / 'docs/source/_ext')!r})\n"
            'extensions = ["sphinx_multiversion", "agent_prompt"]\nhtml_theme = "basic"\n',
        )
        self.write(self.confdir / "for_agents.rst", "For agents\n==========\n")
        self.write(self.root / "ref" / README, "# Camera library\n")
        self.write(self.srcdir / f"{WUJI}.rst", page(WUJI))
        self.write(
            self.srcdir / f"{READER}.rst", page(READER, f"   :code-file: {README}\n")
        )
        self.write(self.srcdir / f"{PLUGIN}.rst", page(PLUGIN))
        self.pages(WUJI, READER, PLUGIN, "for_agents")

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def pages(self, *docnames):
        """Give the ref these pages; ``for_agents`` is in it only when named."""
        entries = "".join(f"   {docname}\n" for docname in docnames)
        self.write(
            self.srcdir / "index.rst", f"Home\n====\n\n.. toctree::\n\n{entries}"
        )
        agent_page = self.srcdir / "for_agents.rst"
        if "for_agents" in docnames:
            self.write(agent_page, "For agents\n==========\n")
        else:
            agent_page.unlink(missing_ok=True)

    def build(self, ref=""):
        """Build as ``-D smv_current_version=<ref>`` would and return (app, warnings)."""
        warnings = io.StringIO()
        with patch_docutils(self.confdir), docutils_namespace():
            app = Sphinx(
                self.srcdir,
                self.confdir,
                self.outdir,
                self.root / "doctrees",
                "html",
                confoverrides={"smv_current_version": ref} if ref else None,
                status=None,
                warning=warnings,
            )
            app.build()
        return app, warnings.getvalue()

    def copied(self, ref=""):
        """Return the one text each page offers to copy."""
        _, warnings = self.build(ref)
        self.assertEqual(warnings, "")
        texts = {}
        for docname in (WUJI, READER, PLUGIN):
            parser = Copyable()
            html = (self.outdir / f"{docname}.html").read_text(encoding="utf-8")
            parser.feed(html)
            self.assertEqual(len(parser.blocks), 1, docname)
            self.assertEqual(html.count(f"<p>{LEAD_IN}</p>"), 1, docname)
            self.assertNotIn(LEAD_IN, parser.blocks[0])
            texts[docname] = parser.blocks[0]
        return texts

    def test_full_form_on_main_a_release_and_a_tag(self):
        for ref in ("main", "release/1.8.x", "v1.7.135"):
            with self.subTest(ref=ref):
                texts = self.copied(ref)
                self.assertEqual(texts[WUJI], expected(WUJI, full(ref, WUJI)))
                self.assertEqual(
                    texts[READER], expected(READER, full(ref, READER), linked(ref))
                )
                self.assertEqual(texts[PLUGIN], expected(PLUGIN, full(ref, PLUGIN)))

    def test_release_urls_keep_slashes_and_the_final_index(self):
        text = self.copied("release/1.8.x")[READER]
        self.assertIn(f"({SITE}/release/1.8.x/for_agents.html)", text)
        self.assertIn(f"({SITE}/release/1.8.x/device/cameras/index.html)", text)
        self.assertIn(
            'Follow "Reading cameras" in\nhttps://github.com/NVIDIA/IsaacCapture/blob/'
            "release/1.8.x/src/core/camera/README.md at the matching revision.\n",
            text,
        )

    def test_ref_without_the_agent_page_names_only_the_procedure(self):
        self.pages(WUJI, READER, PLUGIN)
        self.assertTrue((self.confdir / "for_agents.rst").is_file())
        for ref in ("release/1.8.x", "v1.7.135"):
            with self.subTest(ref=ref):
                texts = self.copied(ref)
                self.assertEqual(texts[WUJI], expected(WUJI, procedure_only(ref, WUJI)))
                self.assertEqual(
                    texts[READER],
                    expected(READER, procedure_only(ref, READER), linked(ref)),
                )
                self.assertEqual(
                    texts[PLUGIN], expected(PLUGIN, procedure_only(ref, PLUGIN))
                )
                self.assertNotIn("for_agents", "".join(texts.values()))

    def test_plain_preview_names_the_title_and_source_path(self):
        texts = self.copied()
        for docname, text in texts.items():
            with self.subTest(docname=docname):
                self.assertEqual(text, expected(docname, plain(docname)))
                self.assertNotIn("://", text)
        self.assertIn(
            'Read "Cameras" (device/cameras/index.rst, relative to docs/source/).',
            texts[READER],
        )

    def test_no_fill_ins_and_the_blank_line_before_page_lines(self):
        for ref in ("", "main"):
            with self.subTest(ref=ref):
                texts = self.copied(ref)
                self.assertNotIn("\n\n", texts[WUJI])
                self.assertEqual(texts[READER].count("\n\n"), 1)
                self.assertIn("for me.\n\nFirst ask me whether", texts[READER])
                self.assertTrue(texts[PLUGIN].endswith(f"for me.\n\n{PLUGIN_BODY}"))
                self.assertNotRegex("".join(texts.values()), r"\{\w*\}|<[^>]*>")

    def test_prompt_is_a_paragraph_and_a_literal_block_without_ids(self):
        app, _ = self.build("main")
        doctree = app.env.get_doctree(READER)
        block = doctree.next_node(nodes.literal_block)
        lead_in = block.parent[block.parent.index(block) - 1]
        self.assertIsInstance(lead_in, nodes.paragraph)
        self.assertEqual(lead_in.astext(), LEAD_IN)
        self.assertEqual(lead_in["ids"] + block["ids"], [])
        sections = list(doctree.findall(nodes.section))
        self.assertEqual(
            [s["ids"] for s in sections],
            [["cameras"], ["first-section", "index-label"]],
        )
        self.assertEqual(len(list(doctree.findall(nodes.raw))), 0)

    def test_rebuild_in_place_follows_the_ref_and_the_agent_page(self):
        self.assertEqual(self.copied()[WUJI], expected(WUJI, plain(WUJI)))
        self.assertEqual(self.copied("main")[WUJI], expected(WUJI, full("main", WUJI)))
        self.pages(WUJI, READER, PLUGIN)
        self.assertEqual(
            self.copied("main")[WUJI], expected(WUJI, procedure_only("main", WUJI))
        )

    def test_code_file_must_be_in_the_page_lines_and_the_repository(self):
        for path, problem in (
            ("src/core/camera/AGENTS.md", "is not in the content"),
            ("src/core/camera", "is not in the repository"),
        ):
            with self.subTest(path=path):
                self.write(
                    self.srcdir / f"{READER}.rst",
                    page(READER, f"   :code-file: {path}\n"),
                )
                _, warnings = self.build("main")
                self.assertIn(f":code-file: {path} {problem}", warnings)


if __name__ == "__main__":
    unittest.main()
