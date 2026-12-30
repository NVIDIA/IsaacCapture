<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-party notices

This runtime is the GooeyXR spatial UI library (Apache License 2.0, see [`LICENSE`](./LICENSE) and
[`NOTICE`](./NOTICE)), exported as source. This file lists the third-party components that are part of it
or that it loads, with the copyright notice and license text each one requires. Nothing below is covered by
the Apache-2.0 grant; each component stays under its own license.

| Component          | Version           | License     | How this runtime uses it                                     |
| ------------------ | ----------------- | ----------- | ------------------------------------------------------------ |
| Inter (font)       | 4.001             | SIL OFL 1.1 | Included in `src/text/fontAssets/`; the default font         |
| `three` (three.js) | peer: `>=0.170.0` | MIT         | Imported (`three` only); provided by the host application    |
| `opentype.js`      | `^2.0.0`          | MIT         | Imported to parse the font; provided by the host application |

## 1. Included in this runtime

### Inter (font)

`src/text/fontAssets/Inter-Regular.ttf` (the default), `Inter-Medium.ttf` (weight 500) and `Inter-Bold.ttf` (weight 700) are **Inter 4.001**; Medium and Bold are the unmodified static TrueType files from the official Inter 4.1 release (<https://github.com/rsms/inter/releases/tag/v4.1>). Copyright 2016 The Inter Project Authors, Copyright 2016 The Inter Project Authors
(<https://github.com/rsms/inter>), licensed under the **SIL Open Font License, Version 1.1**. The full
license text is in [`src/text/fontAssets/OFL.txt`](./src/text/fontAssets/OFL.txt) and must travel with any
copy of the font. The font is not part of the Apache-2.0 grant: it stays under the OFL, and it may not be
sold by itself. The Reserved Font Name restriction applies to modified versions of the font only; GooeyXR
does not modify it. Apps can pass their own font to `loadFont(url)` instead of using this one.

## 2. Dependencies provided by the host application (not included)

### three.js (`three`)

Copyright © 2010-2026 three.js authors. Licensed under the MIT License (<https://github.com/mrdoob/three.js>).
GooeyXR builds on three.js's math, scene graph and `BatchedMesh`; it imports only the `three` package itself. Applications that use GooeyXR also ship three.js
and must carry its notice:

    The MIT License

    Copyright © 2010-2026 three.js authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.

### opentype.js (`opentype.js`)

Parses font files for text rendering (<https://github.com/opentypejs/opentype.js>). It has no runtime
dependencies of its own. Applications that use GooeyXR ship it and must carry its notice:

    The MIT License (MIT)

    Copyright (c) 2020 Frederik De Bleser

    Permission is hereby granted, free of charge, to any person obtaining a copy of
    this software and associated documentation files (the "Software"), to deal in
    the Software without restriction, including without limitation the rights to
    use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
    the Software, and to permit persons to whom the Software is furnished to do so,
    subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
    FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
    IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
    CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## 3. Algorithm reference

GooeyXR's text renderer draws glyphs from their vector outlines on the GPU using the **Slug** algorithm
published by Eric Lengyel (<https://github.com/EricLengyel/Slug>). The renderer in `src/text/` is
GooeyXR's own implementation of that algorithm; the algorithm and its reference math were checked against
that publication.
