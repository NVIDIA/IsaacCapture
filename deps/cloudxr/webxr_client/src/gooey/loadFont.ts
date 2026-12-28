/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { loadFont } from '../../gooeyxr/src/index';

/**
 * The one font load shared by every mount. `loadFont` fetches, parses and builds a new atlas each
 * time it is called, so a remount (or React Strict Mode's double mount) must not call it again.
 * Only the Regular face is loaded; the panel uses no other weight.
 */
let fontLoad: Promise<void> | null = null;

/** Loads the font once; a failed load is retried on the next call. */
export function loadGooeyFont(): Promise<void> {
  fontLoad ??= loadFont(undefined, {}).catch((error: unknown) => {
    fontLoad = null;
    throw error;
  });
  return fontLoad;
}
