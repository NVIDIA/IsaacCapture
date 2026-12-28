# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The kinds of failure a storage request can end in, by what the operator can do about them.

Named in a module of their own, which imports nothing: the sentences and the page's answer are built from
these names, and must be there to say "upload could not start" on a computer where the storage client's
library is not.
"""

from __future__ import annotations

UNREACHABLE = "unreachable"  # no answer: the network, the address or a proxy
CERTIFICATE = "certificate"  # the storage could not be verified
TLS_FAILED = "tls"  # the secure connection failed for a reason that is not a dropped connection or a certificate
CLOCK = "clock"  # this computer's clock is too far from the storage's
KEY_UNKNOWN = "key_unknown"  # the storage does not know the access key
KEY_EXPIRED = "key_expired"  # a key with an end date has reached it
REQUEST_REFUSED = "request_refused"  # the key is known; the secret or a signing setting does not match
FORBIDDEN = "forbidden"  # the key may not do this here
NO_BUCKET = "no_bucket"  # the storage has no bucket of the name that is set
BUSY = "busy"  # the storage asked to be tried again later
DAMAGED = "damaged"  # what arrived was not what was sent
BROKEN_PARTS = "broken_parts"  # the storage lost track of a file sent in parts
UNEXPECTED = "unexpected"  # an answer this client has no kind for

#: Failures that trying again can cure. Every other kind needs someone to change something first.
RETRYABLE = frozenset({UNREACHABLE, BUSY, DAMAGED, BROKEN_PARTS})
