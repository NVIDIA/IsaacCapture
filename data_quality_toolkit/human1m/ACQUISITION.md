<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Camera timing summary (acquisition extension v1)

A shard may carry one optional file that records how many samples each camera produced and when the first and
last of them were captured. It is evidence about acquisition, which the delivered rows cannot give: they are
aligned to a reference clock, so their count and spacing say nothing about the source rate. A shard without the
file is a normal Human-1M delivery.

Path, relative to the shard root: `extensions/acquisition/v1/camera_timing.parquet`. The module
`data_quality_toolkit.human1m.acquisition` writes, validates and reads it; importing it needs no Parquet library.

## Columns

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `episode_id` | string | no | Episode the row belongs to; must exist in the shard. |
| `source_name` | string | no | Original camera name. `(episode_id, source_name)` is unique. |
| `sample_count` | int64 | no | Samples the camera produced for the take, counted before alignment and before any lag correction, whether or not a row used them. At least 0. |
| `first_capture_s` | float64 | yes | Capture time in seconds of the first sample, in the order the samples arrived. |
| `last_capture_s` | float64 | yes | Capture time in seconds of the last sample, in the same order. |
| `basis` | string | no | `capture`: the camera's documented capture clock. `mapped_capture`: capture time produced by a documented clock mapping. `unavailable`: no qualified capture time. |
| `reason` | string | yes | Why the basis is `unavailable` (for example `unknown_clock`, `receive_only`, `invalid_endpoint`); required then, absent otherwise. |

Extra columns are ignored.

## Rules

- The endpoints are the first and last samples as recorded, never the smallest and largest, so a repeated or
  reversed endpoint is stored as measured.
- A qualified row (`capture`, `mapped_capture`) has finite endpoints. With one sample they are equal; with none
  both are null. An `unavailable` row has null endpoints and a reason.
- Counts are facts even when the clock is not qualified: an `unavailable` row still says how many samples arrived.
- The file holds no target rate. A benchmark profile supplies it, and the average rate over the take is
  `(sample_count - 1) / (last_capture_s - first_capture_s)`; with fewer than two samples or a span that is not
  positive the rate is 0. It is an average: it does not show drops, bursts or jitter inside the take.

Example rows:

| episode_id | source_name | sample_count | first_capture_s | last_capture_s | basis | reason |
| --- | --- | --- | --- | --- | --- | --- |
| ep-1 | head_left | 301 | 100.0 | 110.0 | mapped_capture | |
| ep-1 | wrist | 298 | | | unavailable | unknown_clock |
| ep-1 | spare | 0 | | | capture | |

## Reading it

`Episode.camera_timing` in `data_quality_toolkit.human1m.reader` returns `None` when the shard has no file, and
otherwise a mapping from camera name to `CameraTiming` (empty for an episode the file has no rows for). A missing
file is absence of evidence. A file that is not a regular file, is unreadable, breaks a rule above or names an
episode the shard does not have raises `AcquisitionError` when it is read; opening the shard and reading the
delivered rows are unaffected. The file is part of the shard revision, so changing it invalidates results computed
from it.
