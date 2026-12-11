/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Texture } from 'three';

/**
 * Icons are registered, not loaded by URL at construction time — matching
 * DESIGN.md §4's "static image from a registered atlas": the app decodes
 * and packs its own icon images up front (however it likes — a build-time
 * atlas, individual `THREE.TextureLoader` calls, a `CanvasTexture`, …) and
 * hands each one to `registerIcon` once, by name. `addIcon(name, ...)` then
 * looks the texture up synchronously, the same way `Text`/`DynamicText`
 * require `loadFont()` to have resolved first rather than loading a font
 * lazily per label. This keeps `Icon` construction synchronous and keeps
 * this library out of the business of an image-loading pipeline it has no
 * opinion on.
 */
const registeredIcons = new Map<string, Texture>();

/**
 * Registers `texture` under `name` so `Container.addIcon(name)` can look it up. Registering the
 * same name again replaces the previous texture (the old one is not disposed here — the caller
 * still owns it).
 *
 * @param name - The name icons will reference.
 * @param texture - The decoded texture to draw, with alpha for any transparent regions.
 *
 * @example
 * ```ts
 * registerIcon('settings', new THREE.TextureLoader().load('/icons/settings.png'));
 * panel.addIcon('settings', { width: 0.04, height: 0.04 });
 * ```
 *
 * @category Icons
 */
export function registerIcon(name: string, texture: Texture): void {
  registeredIcons.set(name, texture);
}

/** Looks up a previously `registerIcon`-ed texture by name. */
export function getIconTexture(name: string): Texture | undefined {
  return registeredIcons.get(name);
}

/**
 * Whether `name` has been registered — lets a caller check before `Container.addIcon` throws.
 *
 * @param name - The icon name to look up.
 * @returns `true` if `registerIcon` has been called with this name.
 *
 * @category Icons
 */
export function hasIcon(name: string): boolean {
  return registeredIcons.has(name);
}
