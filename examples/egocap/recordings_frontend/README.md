<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# egocap-recordings-frontend

PoC demo page for browsing and downloading recorded files -- not part of
the final system design, and not a `RecordingService` responsibility of its
own. See `../backend/egocap_web/recordings.py`'s module docstring for the
backend side.

A separate Vite/TypeScript project from `../frontend` -- its own
`package.json`, `tsconfig.json`, `vite.config.ts`, and output directory --
so this feature never touches the main capture-preview app's toolchain.
`src/main.ts` polls `GET /recordings/api/list[/<path>]` every 4s and
renders a breadcrumb/grid view; clicking a file hits
`GET /recordings/files/<path>` to download it.

The listing says, for each camera of a finished take, whether its video
holds the corrected picture, and the page shows it: a take's folder carries
one mark for each camera ("Corrected", "As received", or "Not known" when
the take's records cannot say), and inside a take each camera's video
carries its own. The backend reads this from the take's own records, the
session's `rectification.json`; a take in the session it was recorded in
that has no such record was recorded as received. `src/marks.ts` turns the
listing's answer into the words.

Once `EGOCAP_RECORDINGS_ENABLED=1` is set, the listing and every file need
the run's control token, the one the backend prints at startup. The page
shows a sign-in form until it has it: `POST /recordings/api/session` with the
token in `X-Control-Token` answers with a same-site, HTTP-only cookie scoped
to `/recordings`, which the listing calls and the plain download links then
carry. The page does not keep the token. A backend restart issues a new
token, so the form comes back. A request a browser marks as coming from
another site is refused whatever it carries. The page's own static files
are served without the token: they hold no recording.

## Setup

```bash
npm install
```

## Development

The backend must be running with the feature enabled (off by default --
see `recordings.py`'s module docstring):

```bash
# From egocap/
EGOCAP_RECORDINGS_ENABLED=1 uv run uvicorn egocap_web.app:app --app-dir backend --port 8000
```

```bash
# From egocap/recordings_frontend/ -- Vite's dev server, proxying
# /recordings/api and /recordings/files to the backend above (see
# vite.config.ts; the proxy target is 127.0.0.1:8000)
npm run dev
```

## Production build

```bash
npm run build
```

Produces `dist/`, which `recordings.py` serves directly under `/recordings/`
from the same FastAPI process once present -- a source checkout before
`npm run build` here can still run the backend standalone, just without the
page mounted.

## Type checking

```bash
npm run lint   # tsc -b --noEmit
```

## Tests

```bash
npm test   # node --test tests/
```

Node's own test runner reads the TypeScript source as it is, which needs
Node 22.18 or newer; no test dependency is installed. It covers the marks'
wording (`tests/marks.test.mjs`). The listing itself, and everything else
the backend does, is covered by the backend's
`tests/backend/test_recordings.py`.
