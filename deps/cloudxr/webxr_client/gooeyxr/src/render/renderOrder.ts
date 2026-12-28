/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Explicit draw-order tiers for every transparent UI material in this
 * library — fills lowest, decorative content (icons/polygons) next, text on
 * top. Needed because every one of these materials sets `depthWrite: false`
 * (see `materialGL.ts`'s own doc comment for why: without it, a legitimately
 * transparent fragment would depth-cull whatever's meant to be visible
 * behind it). That fix removes the depth buffer as a way to resolve draw
 * order between overlapping transparent layers, leaving three.js's own
 * distance-based sort as the only signal — which is numerically unstable
 * for this library's near-coplanar layout (`Container.ts`'s `CHILD_Z_STEP`
 * separates nesting levels by as little as 0.001 units), and was observed
 * on-device as random per-frame flicker between overlapping UI elements.
 * Assigning `Object3D.renderOrder` from these tiers makes draw order
 * deterministic — three.js sorts transparent objects by `renderOrder` first,
 * distance only as a tiebreaker within the same tier — independent of any
 * camera-jitter-sized distance changes.
 */
export const RENDER_ORDER_FILL = 0;
export const RENDER_ORDER_DECORATION = 1;
export const RENDER_ORDER_TEXT = 2;
