<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Human-1M writer validation

The writer reports every problem it finds as an immutable **finding** passed to your `on_validation` callback. The full guide (validation levels, finding fields, errors and refusals, thread and waiting guarantees, worked examples) and the complete rule reference, generated from the rule registry in `rules.py`, are on the documentation page [Human-1M writer validation](https://nvidia.github.io/IsaacCapture/main/references/human1m_validation.html). In this repository the page's source is `docs/source/references/human1m_validation.rst`.

## Choose a validation level

Pass `validation_level` once, when you open the shard. Every episode and frame inherits it.

| Level | What it checks |
| --- | --- |
| `integrity` (default) | What you hand the writer and what it publishes. |
| `capture` | Adds recording-health warnings while you record. |
| `audit` | Adds readback of the stored tables. |

```python
from data_quality_toolkit.human1m.writer import begin_shard


def handle_finding(finding):
    if finding.effect == "continues":
        show_operator_notice(finding.message)


shard = begin_shard(destination, config, validation_level="capture", on_validation=handle_finding)
```

The rule registry is `rules.py` in this directory; change a rule there and the page's reference regenerates.
