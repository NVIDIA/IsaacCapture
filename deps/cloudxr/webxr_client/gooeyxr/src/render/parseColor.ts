/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Color } from 'three';

/** Matches only the classic 4-argument `rgba(r, g, b, a)`/`hsla(h, s, l, a)` forms, so a plain 3-argument `rgb()`/`hsl()` never has its last channel mistaken for alpha. */
const ALPHA_PATTERN =
  /^(?:rgba|hsla)\(\s*[\d.]+%?\s*,\s*[\d.]+%?\s*,\s*[\d.]+%?\s*,\s*([\d.]+)\s*\)$/i;

/**
 * Parses a CSS-like color string — hex (`#rrggbb`), a named color
 * (`'white'`), or `rgb()`/`rgba()`/`hsl()`/`hsla()` — into a `THREE.Color`
 * plus a separate opacity. `THREE.Color` itself has no alpha channel, and
 * `Color.setStyle` silently drops an `rgba()`/`hsla()` string's alpha
 * component, so it's extracted here instead.
 */
export function parseColor(css: string): { color: Color; opacity: number } {
  const alphaMatch = ALPHA_PATTERN.exec(css.trim());
  // `Color.setStyle` handles every supported syntax (hex, named, rgb/hsl variants) but warns about
  // and drops an rgba()/hsla() alpha, so hand it the alpha-free form and read the alpha ourselves.
  const color = new Color().setStyle(
    alphaMatch ? css.trim().replace(/^(rgb|hsl)a\((.*),[^,]*\)$/i, '$1($2)') : css
  );
  // No match means either a 3-argument rgb()/hsl(), a hex string, or a named color — none of which carry alpha, so default to fully opaque.
  const opacity = alphaMatch ? Number(alphaMatch[1]) : 1;
  return { color, opacity };
}
