# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every piece of recorder text the backend picks an operator's sentence by is still written by the recorder.

The backend chooses its sentence for a refused command, a take that cannot be resolved and an encoder that did
not stop by a part of what the coordinator or the recording service said. A reworded refusal would then fall
through to the general sentence with no test failing. Each such part is looked for here in the code that says
it, so that rewording one side alone fails here and names the part.

Only what the code can say is searched: its string literals, and the calls, returns and formatted strings
that put a message together. A comment or a docstring that happens to hold the same words is not the recorder
saying them, so the source is parsed and neither is read.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import recording_service
from egocap.recording import episode_layout
from egocap_web import app, recording_command, recording_session, take_outcome
from recording_service import RecordingPhase

_SERVICE = Path(recording_service.__file__).parent
#: The files that word a refusal: the recording service, the session layout it reads, and the coordinator.
_FILES = (
    *sorted(_SERVICE.glob("*.py")),
    Path(episode_layout.__file__),
    Path(recording_session.__file__),
    Path(app.__file__),
)


def _docstrings(tree: ast.AST) -> set[int]:
    """The string nodes of ``tree`` that are docstrings, by identity: they describe the code and say nothing."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def said_in(sources: list[str]) -> tuple[str, str]:
    """What the code of ``sources`` can say, as (its string literals, the statements that build a message).

    The literals are their values, a formatted string's fixed pieces included. The calls, the returns and the
    formatted strings are written back out from the parsed code (``ast.unparse``), which is how a part put
    together from a sentence with a gap, or from a word handed over or handed back, is found. Neither holds a
    comment or a docstring.
    """
    literals, built = [], []
    for source in sources:
        tree = ast.parse(source)
        docstrings = _docstrings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                literals.append(node.value)
            elif isinstance(node, ast.Call | ast.JoinedStr | ast.Return):
                built.append(ast.unparse(node))
    return "\n".join(literals), "\n".join(built)


_LITERALS, _BUILT = said_in([path.read_text() for path in _FILES])

#: Parts the recorder puts together from a sentence with a gap and what fills the gap. Each is given with the
#: pieces the code holds, as ``ast.unparse`` writes them; every other part must be one string literal's text.
_PUT_TOGETHER = {
    **{
        f"quarantine location {problem}": ("quarantine location {problem}", f"return '{problem}'")
        for problem in ("is a link", "is not a directory", "is on another file system")
    },
    "cannot stop while": ("cannot {verb} while {self._phase.value}", "_active(episode_id, 'stop')"),
    "cannot discard while": ("cannot {verb} while {self._phase.value}", "_active(episode_id, 'discard')"),
    f"while {RecordingPhase.RECOVERY_REQUIRED.value}": ("while {self._phase.value}",),
}

_PARTS = sorted(
    {
        *(part for part, _ in recording_command._PENDING_REFUSALS),
        *(part for part, _ in recording_command._COMMAND_REFUSALS),
        *take_outcome._ENCODER_NOT_RELEASED,
    }
)


def missing(part: str, literals: str, built: str) -> list[str]:
    """The pieces of ``part`` that the code no longer says."""
    if part in _PUT_TOGETHER:
        return [piece for piece in _PUT_TOGETHER[part] if piece not in built]
    return [] if part in literals else [part]


@pytest.mark.parametrize("part", _PARTS)
def test_a_part_a_sentence_is_chosen_by_is_written_where_the_recorder_words_it(part):
    gone = missing(part, _LITERALS, _BUILT)
    assert not gone, f"{part!r} is matched by the backend, and the recorder no longer writes {gone}"


def test_every_part_put_together_is_one_the_backend_matches():
    # An entry left behind after its part was dropped would let a part pass on pieces nobody joins.
    assert set(_PUT_TOGETHER) <= set(_PARTS)


def test_rewording_a_refusal_fails_although_a_comment_and_a_docstring_still_hold_the_old_words():
    part = "is still running"
    service = (_SERVICE / "recording_service.py").read_text()
    spoken = "is still running; wait for it to finish"
    assert service.count(spoken) == 1 and service.count(part) > 1  # said once; described elsewhere too
    reworded = service.replace(spoken, "has not finished yet; wait for it to finish")
    others = [path.read_text() for path in _FILES if path.name != "recording_service.py"]
    assert part in reworded  # a search of the text would still find it
    assert missing(part, *said_in([*others, service])) == []
    assert missing(part, *said_in([*others, reworded])) == [part]


def test_neither_a_comment_nor_a_docstring_counts_as_the_recorder_saying_something():
    source = 'def refuse():\n    """Says is still running."""\n    # is still running\n    return "busy"\n'
    literals, built = said_in([source])
    assert literals == "busy" and "is still running" not in built
