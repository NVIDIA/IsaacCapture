<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# recording_service

The Ego Capture UI **recording service**: submitted samples in, checked and finalized episodes out.
It is independent of acquisition, hardware and network transport; it never learns where a
sample came from, and a sample read from an existing dataset takes exactly the same path as
any other.

## `recording_service.RecordingService`

A caller supplies numeric samples and decoded camera images. The service validates and copies
each into one bounded queue, one worker per episode writes them through the native Zarr/MP4
backend by default, and `stop_episode` drains the queue, seals the files, checks what is actually on
disk, and finalizes (or rejects) the take.

```python
service = RecordingService(ServiceConfig(output_root, numeric_sources, video_sources, QcConfig(...)))
await service.open_session()
episode = await service.start_episode("task text", "operator")
service.submit_sample(episode.episode_id, sample)  # ACCEPTED or FULL; invalid input raises
result = await service.stop_episode(episode.episode_id)  # KEPT / QUARANTINED / REJECTED / RECOVERY_REQUIRED
await service.close()
```

### Opt-in Human-1M episodes

The native format remains the default. `RecordingService(config, episode_format=Human1MFormat(inputs_for=...))`
selects Human-1M for the service's whole session; import `Human1MFormat` from
`recording_service.human1m_recorder`. A session cannot be reopened under another format.
Install the `human1m` extra for PyArrow; the shard writer is loaded from this repository checkout.
The launcher selects the format with `--episode-writer {egocap,human1m}` (default `egocap`); see
`tools/start_system.py --help` for startup options.

`inputs_for` supplies qualified `Human1MInputs`: head-to-camera extrinsics, controller-to-glove offsets,
joint bases, and per-exposure hand visibility/confidence labels (or a declaration that labels are unavailable).
The launcher reads the first three from the station's calibration files when each take is admitted and declares
the labels unavailable; a take is refused before anything is written if a required transform is missing or a file
does not match the ego camera or conflicts with another source of the same calibration (raw intrinsics a take does not need may be
absent). Each take's manifest records the calibration hashes, the camera lag stated and taken off, and the
per-camera offsets. A head or controller that is untracked for longer than the alignment gap limit leaves no
bracketing sample and ends the take. The adapter is verified through the real service with synthetic qualified
inputs; real-episode and hardware acceptance remain separate checks.

`--human1m-camera-timing` (with `--episode-writer human1m`; default off) adds a per-camera timing summary to
each shard: sample count and first and last capture time before alignment, with a basis. A LiveKit sensor
capture time is recorded as mapped capture; any other clock (frame-ready, or an unverified direct camera) is
recorded as unavailable with a reason, which makes the rate unassessed for that camera, never a failed take.
The data-quality SDK's rate criterion uses this summary as an average source rate. The file format is in
`data_quality_toolkit/human1m/extensions.md`. It does not replace the live
checks below, which still need the full streams.

Human-1M stores aligned observations rather than raw source streams. Raw camera-rate/parity, tracking-freeze,
hand-liveness, body-joint and tracking-gap checks cannot be established from that output. An enabled gate that
cannot be measured reports `ERROR` and retains the take for recovery or discard; it never becomes a passing
check. Duration and encoded image size can still be measured. Disabled gates remain disabled, and advisory
checks do not decide whether the take is kept.

### What "checked" means

Two separate checks run on the sealed episode, and their results are never mixed.

**Storage integrity (always).** The staged Zarr/MP4 output must be readable and match the declared schema
(arrays, dtypes, shapes), every required source must have rows (rows with a pose, for a source named in
`QcConfig.posed_rows`; see below), accepted counts must equal written counts,
capture timestamps must be finite and non-decreasing, numeric values must be finite, and each MP4 must decode to
exactly as many frames as it has timestamps. A failed check rejects the take and keeps its data. A staged dataset
that cannot be opened at all is an `ERROR`, which retains the take for recovery or discard instead.

**Capture quality (optional, `QcConfig.capture`).** Run only on integrity-valid data, from the recorded
timestamps and values. Which streams each check reads is declared, and an unknown source or non-float field is a
`ConfigurationError` at `open_session`, never a silent skip:

```python
QcConfig(
    required_sources=("pico_controller", "head_human_camera"),
    capture=CaptureQcConfig(
        camera_expected_fps=(
            ("head_human_camera", 60.0),
        ),  # camera -> expected rate (Hz); None = the source's own fps
        pose_streams=(
            ("pico_controller", "head_pose"),
        ),  # (numeric source, float field) to watch; must be required
        tracking_gap_sources=("pico_controller",),  # sources whose longest time without a row is measured
        duration_limits_s=(1.0, 600.0),  # shortest and longest take; None runs no duration check
        camera_expected_size=(
            ("head_human_camera", None),
        ),  # camera -> (width, height) of its encoded file; None = the source's own size
        # defaults: camera_min_fps_ratio=0.86, freeze_seconds=1.0, freeze_eps=1e-6,
        # flat_seconds=2.0, flat_eps=1e-3, tracking_gap_seconds=1.0, fps_deviation_pct=10.0
    ),
)
```

An application does not have to write these by hand: `egocap.recording.capture_qc_policy` reads the documented
defaults file (`egocap/config/data_check/data_check_config.yaml`) and a station's overrides into one policy, and
`capture_config_for` turns that policy and the session's cameras and pose streams into this value.

| Check | Decision |
|---|---|
| `camera_min_fps:<camera>` (gate), two questions with the same `ratio`. The camera's average rate `(frames-1)/duration` over its own frames is below `ratio x expected` (asked when its frames span ten frame intervals of its expected rate). Or, in a take of thirteen intervals or more by its longest source, the camera recorded fewer frames than `ratio x (expected x take length - 3)`. A take too short for both is not judged | `REJECTED_CAMERA`: the take is rejected and only its own data is removed |
| `camera_frame_parity` (opt-in `camera_parity`): the listed cameras' frame counts differ by more than `camera_parity_max_diff` | `REJECTED_CAMERA` |
| `sustained_freeze:<source>/<field>`: no change above `freeze_eps` for `freeze_seconds` | `FLAGGED_BAD`: the episode is kept, with `bad_episode = True` and the native `freeze_check_passed = False` (with `freeze_check_issues`) in its metadata; with `ServiceConfig.quarantine` it is finalized in the quarantine folder (below) |
| `avatar_hand_liveness:<source>/<side>` (opt-in `avatar_hand_sources`): a hand with fewer than `avatar_min_states` rows, no recorded stream, or only streams frozen for the whole episode (a dead or disconnected glove) | `FLAGGED_BAD` |
| `pico_body_joints:<source>` (opt-in `pico_body`): wrong shape, no frames, non-finite values, or more invalid / all-identity frames than allowed | `FLAGGED_BAD` |
| `tracking_gap:<source>` (`tracking_gap_sources`, with `tracking_gap_marks_bad`): no row for `tracking_gap_seconds`, or fewer than two rows. A source that omits rows while its device is untracked shows a dropout only here: the freeze check compares consecutive rows and cannot see a hole. A row a source keeps with a judged joint stack all zero (a glove that still reports its sensors while a wrist is untracked) is read as an omitted one by this check, and passed over by `sustained_freeze`, `flat_motion` and `dead_stream` for that one stream: no pose that held still, and a gap for as long as it lasts. The source's other streams are still judged on that row, and a single transform that is zero is a pose, not such a row. Where a source has such rows the finding reads `no row with a pose for ...` or `only N of M rows hold a pose`, and the measurements also store `rows_recorded`. A take in which a required source has no row with a pose at all never gets here: `QcConfig.posed_rows` names, per required source, the joint-stack fields a row must hold a pose in to count as data, and the integrity check rejects a take without such a row whatever the capture policy is. The declaration is in neither digest | `FLAGGED_BAD`. Without `tracking_gap_marks_bad` the same measurement is the advisory `tracking_gap_warning:<source>` |
| `duration` (`duration_limits_s`, with `duration_marks_bad`): the longest single-source time span outside the limits | `FLAGGED_BAD`. Without `duration_marks_bad` it is the advisory `duration_warning` |
| `flat_motion`, `dead_stream` (a pose stream frozen the whole episode, noted as sensor dropout when pinned at identity), `zero_pose:<source>/<field>` (rows holding a 4x4 block below `zero_pose_eps`, with the row count stored; a row of a joint stack with every joint zero is an untracked device and is left to `tracking_gap`), `frame_drops:<camera>` (more than `max_dropped_frames` in any `drop_window_s`), `camera_rate_measurable:<camera>` (the take was too short for a camera rate, so `camera_min_fps` and `camera_fps_deviation` said nothing), `camera_fps_deviation:<camera>` (average rate more than `fps_deviation_pct` above or below the expected rate, which is what catches a rate declared too low), `resolution:<camera>` (`camera_expected_size`: the encoded file's frame size differs from the declared one) | advisory: warnings only; `frame_drops` is also saved as the native `frame_drops` metadata |

The station policy (`capture_qc_policy`) has no key for `avatar_hand_sources` or `pico_body`: `capture_config_for`
leaves both unset, so those two gates run only for an application that builds its `CaptureQcConfig` itself.

`camera_min_fps_enabled`, `freeze_enabled` and `dead_stream_enabled` switch one check off and leave the others on
the same streams running. A switchable check reports under a different name as a gate and as an advisory, so a
stored report says which it was without the policy.

**What the camera rate rule asks.** Rejecting a take removes its media, so the rule asks two plain things of
each camera, both with the same share (`camera_min_fps_ratio`, 0.86 by default) of its expected rate.

1. *Its rate while it ran*: `(frames - 1) / (last frame - first frame)` must reach `ratio x expected`. Asked
   when the camera's own frames span ten frame intervals of its expected rate (`MIN_RATE_INTERVALS`; 0.33 s at
   30 Hz). Over ten intervals one dropped frame costs a tenth of the average, which 0.86 allows; over seven or
   fewer it alone would reject the take.
2. *How much of the take it recorded*: `frames >= ratio x (expected x take length - 3)`. The take's length is
   the longest span of any one of its sources, so `expected x take length` is the frames a take of that length
   holds. Three intervals come off first (`CAMERA_PHASE_INTERVALS`): a healthy camera's first frame comes up to
   one interval after the take's first sample and its last up to one before the take's last, and a frame can be
   a little late. Asked of a take of thirteen intervals or more (0.43 s at 30 Hz). The formula and its reason
   are in one place, `capture_qc.frames_needed`.

The first question alone cannot see a camera that ran well for a part of the take: ten intervals of perfect
frames in a take of three seconds are a perfect rate. The second counts, so it has no edge to fall off: a
camera that starts late or stops early loses the frames that costs and no more, and one that covered a
fraction of the take fails. A finding of the second question reads "N frame(s) recorded of the F a T s take
holds at R fps (needs M)", and the result stores `frames`, `take_frames`, `needed_frames`, `take_s` and
`span_s` beside `fps` when the rate was measured.

A take too short for both questions is not judged: the gate passes with the evidence "too short to measure a
rate" and stores no rate, `camera_rate_measurable` adds a warning that says how many frames arrived in how
long, and the take's length is left to the duration check, which with the default limits warns that it is
under 1 s. Both thresholds, ten and thirteen intervals, are exact to a hundredth of a frame interval
(`capture_measure.INTERVAL_TOLERANCE`), and so is the frame count; that is far above the rounding of the
stamps, so the same take gets the same verdict at every camera rate.

What a camera that loses nothing must do to be rejected by the second question: miss, at the two ends of the
take together, more than 14 % of the take plus 2.6 frame intervals. At 30 Hz that is a first frame more than
0.23 s after Record in a 1 s take, 0.51 s in a 3 s take, 1.5 s in a 10 s take. No real camera's start has been
measured against this.

**A station can switch the rate rule off.** Everything above is the policy a station's file resolves to, and
that file can turn the rule off or weaken it: `guardrails.enabled: false`,
`guardrails.camera_min_fps_enabled: false`, a low `guardrails.camera_min_fps_ratio`, or a low
`guardrails.camera_expected_fps` for one camera. A take whose camera delivered half its frames is then kept,
counted as saved and time-aligned, with at most a warning. Only the file on the recording PC can do this; no
command from the page can. The backend's settings view lists it in `quality_checks.notices`; nothing else on the
page shows it.

Each device check runs only for the sources you declare, and the declaration is validated against the recorded
schema before recording (an Avatar source without hand fields, a Pico body field that is not a float `(24, 4, 4)`
array, or a parity camera that is not a video source is a `ConfigurationError`). Declare Avatar and Pico checks only
for stations whose profile records those fields.

A measured camera failure outranks bad tracking (any tracking gate); known bad tracking outranks a check that could not
run. Capture QC not configured is `SKIPPED` (nothing was measured). A check that could not run is `ERROR`: the take is
retained for recovery (still SEALED, `RECOVERY_REQUIRED`) so a recovery re-runs the checks or the operator discards it;
it is never kept as unflagged data, and nothing is ever reported as passed without being measured. Every camera and
stream is measured separately, so one read error cannot erase another's
measured failure. `EpisodeResult.qc_decision` and `capture_quality` carry the decision and per-check results (with
the measured values); kept episodes store them as `capture_qc_*` metadata, with `domain_checks` set to `EXECUTED` or
`SKIPPED`. `freeze_check_passed` is written only when a freeze check ran (`True` if it passed, `False` if it failed).

**Where a bad take goes (`ServiceConfig.quarantine`).** Off, a take marked bad is finalized like any other and
carries `bad_episode = True`. On, it is finalized at `<output_root>/_quarantine/<session>/episode_<N>` instead
(`<N>` is its index in its session), with `quarantined = True` in its metadata, and ends
`Disposition.QUARANTINED` with `EpisodeResult.quarantine_path` set and `final_path` empty, so nothing that
consumes published output takes it for one. The session never moves: only where that one take is published
differs, and the manifest records it (`finalization: QUARANTINE`, then phase `QUARANTINED`).

- The session's quarantine folder is created when its first take is sent there, stamped as that session's own
  like a routed group, and given the session's frozen `config.yaml` and preserved calibration files. It is built
  with its stamp inside the session's sidecar directory and renamed into place, so it never exists without the
  stamp: whatever interrupts the claim leaves no folder or the finished one. An empty folder with no stamp counts
  as absent and is replaced; one that holds anything without this session's stamp is never adopted.
- Its totals list every episode in it under `discarded_episode_indices` with its reasons, and they are rewritten
  before the take's `QUARANTINED` checkpoint: a recorder stopped in between leaves the take pending, and the
  recovery repeats them. A quarantined take is not counted as valid in any state: the folder is stamped
  `quarantine: true` and each take in it says `quarantined: true`, and the daily counters exclude on either.
- The quarantine location must be a plain directory on the file system of the recordings, since a take gets
  there by one rename. A location that is a link, is a file, or is on another file system refuses a new session
  (`ConfigurationError: quarantine location is a link ...`) and every later `start_episode`, not the first bad
  take. A session reopened to resolve what it left behind is not refused: `recover_episode` of a take that was
  to be quarantined says why it cannot finish, and `discard_pending` still works.
- A quarantined take takes no output slot in a routed group, like a rejected one.
- The path is canonical and validated like a routed one (no symlink, no traversal, the folder must carry this
  session's stamp) before any rename. A crash between the rename and the `QUARANTINED` checkpoint is recovered
  by identity: the take is found where it was published and its data is not written again.
- Discard never deletes quarantined output, and a durably quarantined take is not pending, so there is nothing
  to discard. A take still in its pending directory is another matter: that directory is the take's own
  unfinished data wherever it was going, so it can be discarded whatever the quarantine folder looks like
  (a link, a file, a slot something else holds).
- The switch is part of the configuration digest only when it is on, and never of the layout digest: a take
  still to be judged is finished by the switch in force when it is judged, while a checked take finishes by
  its recorded intent whatever the switch says later.
- No studio folder can be named `_quarantine`: a studio name loses its leading underscores when it becomes a
  directory name.

**Practice takes.** `start_episode(..., practice=True)` starts a take its operator records as practice. It is
recorded, checked and finalized like any other; its manifest (`practice`) and, for a practice take only, its
metadata say so, and a recovery keeps the mark. The service does nothing else with it: whoever delivers
recordings reads the mark. A manifest written before the mark existed reads as not practice.

**Exempt takes.** `start_episode(..., exempt_from_capture_checks=True)` starts a take the capture checks never
judge, for a calibration recording that holds still or covers a lens on purpose. Storage integrity is still
checked. The take is kept with the decision `SKIPPED`, and its manifest (`capture_checks_exempt`) and metadata
(`capture_qc_exempt`) say why. The flag is frozen when the take starts, so a recovery treats it the same way.
In every other respect an exempt take is an ordinary saved take: it ends `KEPT`, a caller that counts kept takes
counts it, and the backend hands it to time alignment like any other. A caller that must tell them apart reads
the attribute.

A pending take that was completely written (SEALED or CHECKED) must match the configuration only in its
layout-affecting parts (sources, required sources, latency, calibration, whether output is routed): a new capture
policy, a changed quarantine switch or a newer `ALGORITHM_VERSION` cannot strand it. A CHECKED take already carries its
decision and the policy that made it, and is finished by them. A SEALED take is still to be judged, and `recover_episode`
judges it by the policy, the switch and the algorithm in force at that moment, exactly as it would have been judged had
nothing stopped the recorder. When those differ from the ones the take was recorded under (`PendingEpisode.settings_changed`
says so beforehand), the checkpoint that holds the verdict also rewrites the manifest's `capture_policy`, `config_digest`
and `layout_digest` to the current ones and adds the note `judged by later settings: ...` to the take's issues, so the
record and the episode's `capture_qc_policy` name the rules that made the verdict and never the ones in force while the
take was recorded. Nothing is rewritten when the checks fail to run: the take stays SEALED with the policy it was
created with. Nothing here happens on its own: a pending take is finished only by `recover_episode`.

The decision is made durable (with the exact policy and algorithm version that made it) before any
cleanup, together with one *finalization intent* for the checked take: `KEEP` publishes it, `QUARANTINE` publishes it
in the quarantine folder, `REMOVE` deletes its own data (a camera rejection), `RETAIN` leaves its data for explicit
resolution (an integrity failure). Recovery follows the
recorded intent and never re-derives it from policy. If removing a camera-rejected take's data fails or is interrupted, the take stays listed for
`recover_episode`, which finishes the removal (the ownership stamp is deleted last so it stays retryable).

**No take ends where neither call resolves it.** `discard_pending` first asks whether the take may be discarded
at all (a take already in its final place is refused, and nothing is recorded), then writes `discard_requested`
into the manifest, and only then deletes; for a take that was to be quarantined it also clears what an
interrupted claim of the quarantine folder left in the sidecar (a plain directory only: a link or a file under
that name is left alone). Whatever interrupts the deletion, the record says the take's data was
being removed: its emptied directory is still its own, `discard_pending` finishes the job, and `recover_episode`
refuses it, because its data may be partly gone. `tests/recording_service/test_no_stuck_take.py` stops the
recorder before every file-changing call of starting, finishing, quarantining, rejecting and discarding a take
and checks that a new recorder resolves it with one of the two calls, in either order.

**A take rejected for integrity** keeps its data in `episode_<N>.pending`. It is resolved (it blocks nothing),
`retained_rejections()` lists it for the session a recorder has open while that data is on disk,
`recover_episode` refuses it, and `discard_pending` removes the data and records `DISCARDED`; the manifest keeps
the failed integrity report. A read of the whole output (below) does not list it: once its session is closed its
data simply stays at `<session>/episode_<N>.pending`, as it always has.

**What a note says about the disk.** A recorder note that comes from a failed write names the cause in a word
of its own right after its first words: `write failed [storage: full]: ...`, and likewise `quota`, `read-only`
and `denied` (`ENOSPC`, `EDQUOT`, `EROFS`, `EACCES`/`EPERM`). The word is written only for a failure on a file
under the recording output: the system's error number says what went wrong and the error's own file name says
where, and neither is read from text. A calibration file that cannot be read or an encoder program that cannot
be run is a permission error too, and not the recordings disk; a failure that names no file is nobody's. Only
the failure and what it was raised from are looked at. The system names no file when a write or a sync fails,
which is how a full disk usually shows, so the recorder's own writers (a record, a take's rows, the sync of a
take's directory) put the name of the file they were writing on such an error (`episode_layout.naming_the_file`).
`storage_problem(exc, output_root)` gives the same word for a failure a caller caught itself. A write that
fails during a take is noted beside the reason the take was interrupted for. A discard that is refused before
it begins is noted as `discard refused: ...` (the take is already in its final place, or the directory under
its name is not its own), not as a failed one: repeating it would change nothing.

**Which sessions are open.** A recorder holds its session's lock, and for as long as it does (recording, sealed,
being checked, idle between takes) it rewrites the lock file about once a second from a thread of its own: the
beat. The lock tells another recorder on the same machine at once. The beat tells a reader wherever the
directory can be seen, also where a lock taken on one machine is not seen on another, and it needs no clocks to
agree: a reader looks at the lock file twice, 2.5 s apart or more by its own clock, and a session whose file
changed in between is open. No time on the disk is ever compared with the reader's clock, so files stamped in
the future change nothing. One beat is a 20-byte write and a time stamp.

The lock file is the session's own ordinary file, for both sides. A look (`session_beat`,
`session_lock_is_free`) does not follow a link and reads no folder or pipe under the name: such a one counts as
no lock file, nobody holding the session. A recorder agrees: `SessionLock` refuses to take a session whose lock
file is a link, a folder, a pipe or a file with a second name (`LockFileNotPlain`; `open_session` raises
`StateError: ... cannot be opened: its lock file is a link, a folder or a file with a second name`), so no
session is ever held through something a reader does not look at. The session directory itself may be reached
through a link.

A beat that stops is not seen by the reader it was meant for, so the recorder watches its own. Whatever a beat
raises, it is logged when it begins and tried again a beat later; the thread that beats does not end before
the session is released. `RecordingService.beat_silence()` is the seconds since the last beat was written once
they reach the reader's 2.5 s (a stalled disk, a write that fails, a starved process), else `None`;
`snapshot().issues` says so while it lasts; and a take during which the beat stopped that long carries the
note `session beat stopped during the take` in its record and its result. The recorder goes on recording: it
cannot make the disk take a beat, and the take in hand is safest finished.

**What earlier sessions left behind.** `pending_under_output_root()` lists, without opening any session, the
unresolved takes in the sessions this station recorded, and records found in a session directory they were not
written for (`PendingEpisode.misplaced`, with `written_for` naming the session the record belongs to: a
directory copied or renamed by hand; listed, never acted on, and such a directory's records are reported as
unreadable when it is opened). A session is this station's when the name frozen in its `config.yaml` is one of
`stations` (every name the station has had; by default the configuration's own `station_label`) or when it
carries no name at all. An entry of the output that cannot be read is passed over and logged once.

Pass the same `OutputScan` to repeated reads. It is what tells an open session from an abandoned one: a take is
listed from the second read on, once two looks 2.5 s apart or more found its session's lock free and its beat
unchanged. `OutputScan.judge(session)` answers the same for one session before a caller reopens it, and
`note_closed(session)` records that the caller itself just released it. It is also what keeps repeated reads
cheap: a session read with nothing left, and a session whose `config.yaml` was read and names another station,
are not opened again, so a repeated read costs one listing of the output plus the sessions that still hold a
take. Nothing is concluded from a session whose lock was held, whose beat was seen, or whose `config.yaml`
could not be read yet (a new session has its sidecar before its `config.yaml`), or whose records could not be
listed: it is looked at again. Without an `OutputScan` the call is a single look that asks each session's lock
and nothing else.

Which takes wait is one rule, `takes_left_behind(session, scan)`, for this listing and for any other caller that
must know (a correction of a session's labels asks it). `OutputScan.held_closed(session)` is for such a caller,
a writer that is not a recorder: it judges the session as `judge` does, waiting for its own second look when the
session has not been watched, then holds the session's lock for the block with `SessionHold`, which writes no
beat. `SessionOpen` when a recorder has the session by its lock or its beat. What the scan knew of the session
before the hold is what it knows after, so the hold is taken for a recorder only while it lasts.

Changing the
capture policy or algorithm makes an in-flight take incompatible rather than re-judging it silently. Manifests written
before capture QC existed (schema 1) still recover and read as "not run".

### Local routing (optional, `ServiceConfig.routing`)

Without `routing` kept episodes stay in the session (`<output_root>/<session>/episode_N`). With it they are
published to `<output_root>/<Studio>/<timestamp>/episode_<k>`, on the same filesystem as staging
(one atomic rename; no copy engine):

```python
ServiceConfig(
    ...,
    routing=RoutingConfig(
        session_studio="",  # set to force one studio for every take
        studio_by_task=(("stack blocks", "Kitchen"), ("set the table", "Dining Room")),
        known_studios=("Kitchen", "Dining_Room"),  # canonical spellings
        unmatched_studio="_unmatched",
    ),
)
```

- The studio is resolved when the take **starts** (session override, else the task-to-studio map, else the unmatched
  bucket) and stored in its manifest, so a later task change cannot reroute a take waiting for QC. Mode and theme
  conventions (Diverse, Freeform, Mid Train, ...) are the application's job: it resolves them into these inputs.
- A *group* (`<Studio>/<timestamp>`) is created once per (studio, task, calendar day) for a session and reused; its
  `zarr.json` carries an ownership stamp and dataset-level attributes. Its routes are recorded in
  `<session>/.recording/routes.json` beside the manifests.
- The output slot `k` is assigned only when a take is **kept**, and frozen durably before publication. A rejected or
  discarded attempt takes no slot; a kept episode that capture QC flagged bad does (it is real output).
  `EpisodeResult.episode_index` is the attempt identity (it never skips); `output_index` is the slot.
- Group attributes (`num_episodes`, `total_data_time_hours`, `episode_lengths`, `discarded_episode_indices` and
  `discarded_reasons`) are **recomputed from the finalized episodes** after each finalization, never incremented, so a
  retry or crash cannot double count. "Saved" counts flagged-bad episodes; the bad record lists them with their reasons.
- An existing directory at the assigned slot, or a group not stamped as this session's, is a collision: the take is
  retained untouched and nothing is merged or overwritten. Recovery finds a take that was renamed into its group before
  its checkpoint was saved. Routed paths are validated (exactly `<Studio>/<group>/episode_<k>`, no symlinks or
  traversal) before any rename or delete, and routed finalized output is never deleted by discard.
- Whether routing is configured is part of the configuration digest: a take recorded without routing is not
  recoverable under a routed configuration (and vice versa), because its destination was never decided. The studio
  mapping itself is not part of it: each take's studio is frozen in its manifest when it starts, so changing the mapping
  later does not strand a pending take.
- The configuration digest also covers `calibration_assets` (the set of station files this deployment copies in) --
  **enabling or changing that set changes both digests for every new session going forward.** A SEALED/CHECKED take left
  pending from before such a deployment change will fail its layout-digest check and `recover_episode` will refuse it
  outright (`StateError: ... recorded with a different configuration`); there is no override, only `discard_pending`.
  Resolve every pending take under the prior deployment before rolling out a calibration_assets change -- this is
  explicit deployment sequencing the operator performs; the service leaves existing manifests exactly as written
  rather than rewriting them to paper over a configuration change. One kind of asset is not covered: an asset
  declared with `in_configuration=False`, which only describes a session and changes nothing about how its data is
  laid out or read. Its name is left out of both digests, so adding it strands no pending take; a session written
  before it existed is reopened as it is and nothing is written into it.
- The digests cover every numeric source's fields, so a source that gains a field makes a new layout. The layouts
  a source had in takes still on disk are named, by source, in `ServiceConfig.earlier_layouts`. A pending take
  whose record matches the configuration with one of them in that source's place is recoverable:
  its integrity check runs against that one, so the later field is not asked of it, and its record keeps the
  digests of its own layout (a SEALED one judged later gets that layout's digests under the policy in force). They
  are part of no digest and nothing is recorded by them; a layout that is not named is refused as before. A reopened
  session keeps its `config.yaml`, which names sources and frame types and no fields, and its next take is recorded
  with the fields in force.
- `config.yaml` (the station identity, `{"meta": {"egocap_station_name": ...}}`, and `produced_by`, the software
  that opened the session; NOT a full source description) and the session's preserved calibration-asset files are copied into each routed group's root the
  first time that group exists (from the session's own preserved copies, never re-read from live settings); see
  `_seed_group_assets` in `recording_service.py`. A group, and a session's quarantine folder, is given every such
  file or none: a copy that fails takes back what that call had placed, so files that belong together are never
  left there by halves, and the take is retained until finishing it copies them again. Because this snapshot carries no `video_sources`/`numeric_sources`/
  `recording` block, the data-loading pipeline's source-config/alignment reader (see `../README.md`'s data layout
  and format section) cannot run against a session's or routed group's `config.yaml`; that reader needs its source
  configuration supplied separately, never read from the recorded output.

No `data_check_config.yaml` is written in each group directory (the policy a take was judged by is stored
with the take, as `capture_qc_policy`), and there is no time-range overlap check across sources: their
timestamps are never subtracted from one another. Group totals are recomputed fresh whenever a
take in the group is finalized or recovered, not reconciled against a prior count when a session
is reopened. An integrity-rejected take keeps its data and reports its path in its result; it is
not listed in the pending list. Samples the caller never submitted, such as ones dropped before
admission, are invisible to every check. The service writes only to the station's own local
storage.

Behavior worth knowing:

- `submit_sample` never waits. `FULL` means the queue is at `queue_capacity` and nothing was consumed: wait and
  retry the same sample. The queue counts samples, not bytes, so memory is bounded by `queue_capacity` times the
  largest sample (512 x a 1280x800 RGB frame is about 1.5 GB). Overflow cannot corrupt a recording or the
  service, but a caller that ignores `FULL` silently loses that sample and the integrity checks cannot see the
  gap (accepted still equals written); live use at high rates needs a byte or per-source budget first.
- A failed integrity check rejects the take and keeps its data; nothing is finalized on a failed check. A
  camera-gate rejection removes the take's own data instead (see above).
- Cancelling a waiting caller never cancels the service's work. Repeating `stop_episode`
  joins the same stop. `close()` waits against one deadline and reports release truthfully:
  an encoder whose release is unconfirmed keeps the session locked and the data in place.
- A video encoder is finished or stopped, and which depends on what becomes of the take's data. A take that is
  kept (`stop_episode`, and whatever retains a take for recovery) has its encoders finished
  (`EpisodeStore.seal`, `abort`): one that does not confirm leaves the file in doubt, so the take is retained
  with the note `encoder release unconfirmed`, is not recoverable, and nothing is forced. A take whose data is
  being removed (`discard_episode`, `discard_pending`, and a take that failed to start) has its encoders
  stopped (`EpisodeStore.abandon`): one that has already ended, however it ended, is over; one still running
  is asked to stop by ending its input, then terminated, then killed, each with a bounded wait on the take's
  storage thread, and the discard then completes as any other. So a discard also removes a take retained with
  an unconfirmed release. Only an encoder still running after the kill keeps the data, with the note
  `encoder still running after it was killed; data kept, restart the recorder`; a later discard tries again,
  and the session stays locked meanwhile.
- A take that fails to start after its record was written waits to be discarded, with a result of its own
  (`RECOVERY_REQUIRED`, note `start failed: ...`) as the snapshot's `last_result`.
- Readable pending episodes block a new take until resolved with `recover_episode` (sealed or checked
  episodes only) or `discard_pending`. Some states cannot be resolved by any call and need a manual fix
  before the session records again (the service exposes no repair API for these cases):
  - a corrupt, unsupported or non-canonical manifest (bad JSON, unknown `schema_version` or
    `storage_phase`, paths that are not the canonical `episode_N`/`episode_N.pending`): it is listed in the
    snapshot issues, not as a pending episode, and blocks a new take. Repair the manifest by hand, or move
    it out of `.recording/` once the episode's data has been dealt with;
  - a sealed or checked pending directory whose identity stamp (`recording_episode_id` in its root
    metadata) is missing or belongs to another episode: recovery and discard both refuse it, so inspect the
    directory and remove or re-stamp it by hand. The exception is an empty directory left by an interrupted
    removal whose intent is on record (a camera-rejected take, or a take with `discard_requested`; the stamp is
    deleted last): that is finished by recovery or discard for the first and by discard for the second;
  - a manifest written for another session than the directory that holds it (a session directory copied or
    renamed by hand): it is listed in the snapshot issues like an unreadable one, nothing acts on it, and it
    blocks a new take in that directory;
  - a missing or changed session copy of a required calibration asset: `open_session` refuses the session.
    Restore the copy from the original file (its hash is recorded in `.recording/calibration_assets.json`).
- Manifest checkpoints are published in memory only after they are durably written. If the SEALED checkpoint
  cannot be saved, the take fails with a clear error and is not recoverable: discard it with `discard_pending`
  and record again. For CHECKED, FINALIZED and REJECTED a failed write leaves the last durable
  phase and `recover_episode` retries it, in the same process or after a restart. For DISCARDED, the retry
  is `discard_pending`.
- `close()` during RECORDING discards the active take; a stop that was already accepted is allowed to finish.
- The service takes a detached snapshot of its configuration at construction; later changes to the caller's
  config objects do not affect it.

| Module | Contents |
|---|---|
| `models.py` | Configuration, sample, result and error types (all recording-owned frozen dataclasses; arrays and dicts inside them are not deep-frozen). |
| `recording_service.py` | The service and its session-wide format selection. |
| `recorder.py` | `TakeContext`, the per-take `DataRecorder` protocol and the directory operations of `EpisodeFormat`. |
| `native_recorder.py` | The default native Zarr/MP4 recorder and format operations. |
| `human1m_recorder.py` | The opt-in Human-1M recorder, shard checks, ownership, publication and discard. |
| `human1m_align.py` | Bounded camera/tracker alignment and per-source sample accounting. |
| `human1m_fields.py` | Qualified take inputs and aligned pose/joint mapping into Human-1M observation fields. |
| `human1m_encoder.py` | The Human-1M H.264 encoder with bounded keyframe spacing. |
| `output_scan.py` | Reading what earlier sessions left behind across the whole output, cheaply when repeated. |
| `stage_clock.py` | How long an operation on a take and its stages took, for the one log line that says where the time went (a warning when it was slow). |

Storage, quality checking, routing and dataset reading live in `egocap/recording/`
(`episode_store.py`, `episode_layout.py`, `dataset_check.py`, `dataset_reader.py`, `capture_qc.py`, `capture_measure.py`,
`route.py`). The service imports nothing from the capture side; that is enforced by
`tests/recording_service/test_dependency_boundary.py`.

## Tests and acceptance

`tests/recording_service/` runs the public API against a real recorded episode
(`EGOCAP_REAL_EPISODE=<episode dir>`) with the real backend; without it those tests are
SKIPPED. The quarantine tests, the tests of every path that deletes a take's media, the stop-at-every-step runs
and the tests of what a read of the output lists (`test_quarantine_service.py`, `test_quarantine_location.py`,
`test_removal_scope.py`, `test_no_stuck_take.py`, `test_takes_left_behind.py`, `test_short_take_verdicts.py`)
build their takes in the test and always run. `recording/tools/replay_episode.py` is the full acceptance run: it replays an
episode through the service and independently verifies the output against a SHA-256 manifest
of the input. These tests are not wired into CI; run them locally.
