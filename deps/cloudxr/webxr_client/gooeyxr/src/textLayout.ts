/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Default font size for `Text`/`DynamicText`/`Button` labels, in the same
 * world-space units as everything else in this library right now — there's
 * no px-to-world unit conversion yet.
 */
export const DEFAULT_FONT_SIZE = 0.03;

/** Default text color when `TextParams.color` is omitted. */
export const DEFAULT_TEXT_COLOR = 'white';

/** Builds a leaf `LayoutNode` whose size comes entirely from `measure` — shared by `Text` and `DynamicText`. */
export { createLeafLayoutNode as createTextLayoutNode } from './layout/index.js';
