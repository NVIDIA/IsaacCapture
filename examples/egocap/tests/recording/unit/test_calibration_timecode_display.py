# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The page that shows the time code and the server that hands it out: the page's own encoding is run and
# held against the reader's, and the server is asked over a socket of this test's own.

import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from egocap.calibration import timecode, timecode_display

NODE = shutil.which("node")


@pytest.fixture
def served():
    server = timecode_display.serve("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_the_page_is_given_the_readers_layout_and_the_clocks_limit():
    html = timecode_display.page()
    assert f"const LAYOUT = {json.dumps(timecode.layout())};" in html
    assert f"const MAX_ROUND_TRIP_MS = {timecode_display.MAX_ROUND_TRIP_MS};" in html
    assert f"const MAX_TIMER_STEP_MS = {timecode_display.MAX_TIMER_STEP_MS};" in html
    assert timecode_display.MAX_TIMER_STEP_MS < 1.0
    assert "__" not in html.replace("__proto__", "")


@pytest.mark.skipif(NODE is None, reason="needs node to run the page's script")
def test_the_pages_own_encoding_draws_the_cells_the_reader_expects():
    html = timecode_display.page()
    begin = html.index(timecode_display.ENCODING_BEGIN)
    encoding = html[begin : html.index(timecode_display.ENCODING_END)]
    cases = [(0, 1), (1, 67), (9_876_543, 28), (2**24 - 1, 255), (0x800000, 128), (0x00FF00, 53)]
    script = (
        f"const LAYOUT = {json.dumps(timecode.layout())};\n{encoding}\n"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(([tick, refresh]) => cellsFor(tick, refresh))));"
    )
    drawn = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    for (tick, refresh), grid in zip(cases, drawn):
        assert np.array_equal(np.array(grid, dtype=bool), timecode.cells(tick, refresh)), (tick, refresh)


def test_the_page_shows_no_code_while_the_browsers_timer_is_too_coarse():
    html = timecode_display.page()
    assert "const timerFine = TIMER_STEP_MS <= MAX_TIMER_STEP_MS;" in html
    # The refusal comes before the clock's and the refresh rate's, and draws nothing.
    refusal = html.index("if (!timerFine || known === null || !statable) {")
    assert refusal < html.index("this browser's timer is too coarse") < html.index("const grid = cellsFor(")


@pytest.mark.skipif(NODE is None, reason="needs node to run the page's script")
def test_the_pages_measure_of_a_timer_tells_a_coarse_one_from_a_fine_one():
    html = timecode_display.page()
    measure = html[html.index(timecode_display.TIMER_BEGIN) : html.index(timecode_display.TIMER_END)]
    # Timers that move one step every few askings, one that pauses once, and one that never moves.
    script = f"""{measure}
function stepping(step, every, pauseAt) {{
  let asked = 0, value = 1000;
  return {{ now() {{
    asked++;
    if (asked === pauseAt) value += 40;
    else if (asked % every === 0) value += step;
    return value;
  }} }};
}}
const still = {{ now() {{ return 5; }} }};
const steps = [stepping(1, 7, 0), stepping(0.1, 3, 0), stepping(0.005, 1, 0), stepping(0.1, 3, 9)]
  .map(timerStepMs).map((step) => Math.round(step * 1000) / 1000);
console.log(JSON.stringify({{ steps, still: timerStepMs(still) === Infinity }}));
"""
    told = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert told == {"steps": [1, 0.1, 0.005, 0.1], "still": True}
    limit = timecode_display.MAX_TIMER_STEP_MS
    assert [step <= limit for step in told["steps"]] == [False, True, True, True]


def _clock_script(deadline_ms: int, ask_ms: int) -> str:
    html = timecode_display.page()
    asking = html[html.index(timecode_display.CLOCK_BEGIN) : html.index(timecode_display.CLOCK_END)]
    limits = (
        f"const MAX_ROUND_TRIP_MS = {timecode_display.MAX_ROUND_TRIP_MS};\n"
        f"const MAX_CLOCK_AGE_MS = {timecode_display.MAX_CLOCK_AGE_MS};\n"
        f"const CLOCK_DEADLINE_MS = {deadline_ms};\nconst CLOCK_ASK_MS = {ask_ms};\n"
    )
    return limits + asking


def test_the_page_is_given_how_often_it_asks_how_long_it_waits_and_how_old_an_answer_may_be():
    html = timecode_display.page()
    assert f"const CLOCK_ASK_MS = {timecode_display.CLOCK_ASK_MS};" in html
    assert f"const CLOCK_DEADLINE_MS = {timecode_display.CLOCK_DEADLINE_MS};" in html
    assert f"const MAX_CLOCK_AGE_MS = {timecode_display.MAX_CLOCK_AGE_MS};" in html
    assert "const known = clock(performance.now());" in html
    # A request given up and the next one sent together fit well inside the age an answer may have.
    assert timecode_display.CLOCK_DEADLINE_MS + timecode_display.CLOCK_ASK_MS < timecode_display.MAX_CLOCK_AGE_MS


@pytest.mark.skipif(NODE is None, reason="needs node to run the page's script")
def test_an_answer_too_old_is_not_built_on_whether_or_not_another_arrived_since():
    age = timecode_display.MAX_CLOCK_AGE_MS
    script = (
        _clock_script(1000, 500)
        + f"""
exchanges = [{{ trip: 3, offset: 11, at: 100 }}, {{ trip: 1, offset: 22, at: 2000 }}];
exchanges.push({{ trip: 2, offset: 33, at: 4000 }});
const picked = [2100, 100 + {age} - 1, 2000 + {age} - 1, 2000 + {age}, 4000 + {age} - 1, 4000 + {age}]
  .map((now) => {{ const best = clock(now); return best === null ? null : best.offset; }});
exchanges = [{{ trip: 4.5, offset: 44, at: 100 }}];
console.log(JSON.stringify({{ picked, slow: clock(200) }}));
"""
    )
    told = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    # The fastest of the answers young enough; none once the last has aged, with no new answer needed to say so.
    assert told == {"picked": [22, 22, 22, 33, 33, None], "slow": None}


@pytest.mark.skipif(NODE is None, reason="needs node to run the page's script")
def test_a_request_for_the_clock_that_never_answers_is_given_up_and_asking_goes_on():
    script = (
        _clock_script(30, 5)
        + """
let asked = 0, givenUp = 0;
globalThis.fetch = (url, options) => {
  asked++;
  // The second request hangs until it is given up; the others answer at once.
  if (asked !== 2) return Promise.resolve({ json: async () => ({ monotonic_ns: asked * 1e9 }) });
  return new Promise((resolve, reject) => {
    options.signal.addEventListener("abort", () => { givenUp++; reject(new Error("given up")); });
  });
};
askClock();
setTimeout(() => {
  const now = performance.now();
  console.log(JSON.stringify({
    askedAgain: asked >= 4, givenUp, fresh: clock(now) !== null, aged: clock(now + MAX_CLOCK_AGE_MS),
    kept: exchanges.length <= 8,
  }));
  process.exit(0);
}, 400);
"""
    )
    told = json.loads(
        subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
    )
    assert told == {"askedAgain": True, "givenUp": 1, "fresh": True, "aged": None, "kept": True}


def test_the_server_hands_out_the_page_and_never_lets_it_be_kept(served):
    with urllib.request.urlopen(f"{served}/") as reply:
        assert reply.status == 200 and reply.headers["Content-Type"] == "text/html; charset=utf-8"
        assert reply.headers["Cache-Control"] == "no-store"
        # What a browser gives a page its finer timer for.
        assert reply.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert reply.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
        assert reply.read().decode("utf-8") == timecode_display.page()


def test_the_clock_handed_out_is_this_machines_monotonic_clock_at_the_moment_of_asking(served):
    before = time.monotonic_ns()
    with urllib.request.urlopen(f"{served}{timecode_display.CLOCK_PATH}?again=1") as reply:
        assert reply.headers["Cache-Control"] == "no-store"
        stated = json.loads(reply.read())["monotonic_ns"]
    assert before <= stated <= time.monotonic_ns()


def test_nothing_else_is_served(served):
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(f"{served}/other")
    assert refused.value.code == 404
