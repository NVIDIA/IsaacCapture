# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every piece of recorder text the backend picks an operator's sentence by is still written by the recorder.

The backend chooses its sentence for a refused command, a take that cannot be resolved and an encoder that did
not stop by a part of what the coordinator or the recording service said. A reworded refusal would then fall
through to the general sentence with no test failing. Each such part is looked for here in the source of the
code that says it, so that rewording one side alone fails here and names the part.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import recording_service
from egocap.recording import episode_layout
from egocap_web import app, recording_command, recording_session, take_outcome
from recording_service import RecordingPhase

_SERVICE = Path(recording_service.__file__).parent
#: The source of what words a refusal: the recording service, the session layout it reads, and the coordinator.
_SAID_IN = "\n".join(
    path.read_text()
    for path in (
        *sorted(_SERVICE.glob("*.py")),
        Path(episode_layout.__file__),
        Path(recording_session.__file__),
        Path(app.__file__),
    )
)

#: Parts the recorder puts together from a sentence with a gap and what fills the gap. Each is given with the
#: pieces that are written out in the source; every other part must be written out whole.
_PUT_TOGETHER = {
    **{
        f"quarantine location {problem}": ("quarantine location {problem}", f'"{problem}"')
        for problem in ("is a link", "is not a directory", "is on another file system")
    },
    "cannot stop while": ("cannot {verb} while {self._phase.value}", '_active(episode_id, "stop")'),
    "cannot discard while": ("cannot {verb} while {self._phase.value}", '_active(episode_id, "discard")'),
    f"while {RecordingPhase.RECOVERY_REQUIRED.value}": ("while {self._phase.value}",),
}

_PARTS = sorted(
    {
        *(part for part, _ in recording_command._PENDING_REFUSALS),
        *(part for part, _ in recording_command._COMMAND_REFUSALS),
        *take_outcome._ENCODER_NOT_RELEASED,
    }
)


@pytest.mark.parametrize("part", _PARTS)
def test_a_part_a_sentence_is_chosen_by_is_written_where_the_recorder_words_it(part):
    pieces = _PUT_TOGETHER.get(part, (part,))
    missing = [piece for piece in pieces if piece not in _SAID_IN]
    assert not missing, f"{part!r} is matched by the backend, and the recorder no longer writes {missing}"


def test_every_part_put_together_is_one_the_backend_matches():
    # An entry left behind after its part was dropped would let a part pass on pieces nobody joins.
    assert set(_PUT_TOGETHER) <= set(_PARTS)
