/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Object3D } from 'three';

import { Container } from './Container.js';
import type { ContainerParams } from './types.js';

/** Default construction params applied unless a caller overrides them. */
const DEFAULTS: Pick<ContainerParams, 'billboard' | 'handle'> = {
  billboard: true,
  handle: false,
};

/**
 * Creates a root, world-anchored Container and parents it directly under `scene`
 * (or any other `Object3D`) — the one call that both creates a node and places
 * it in the caller's scene graph. Every other node is built from this root (or one of
 * its descendants) through its `add*` methods.
 *
 * The root faces the camera by default (`billboard: true`); pass `billboard: false` to keep a
 * fixed orientation.
 *
 * @param scene - The scene, group, or other `Object3D` the root is added to.
 * @param params - Layout and fill params for the root; see {@link ContainerParams}.
 * @returns The new root Container. Call its `render()` after adding children.
 *
 * @example
 * ```ts
 * await loadFont();
 * const root = createContainer(scene, { position: [0, 1.4, -1], handle: true });
 * const panel = root.addPanel({ padding: 0.03, backgroundColor: '#1e2230' });
 * panel.addText('Hello, XR');
 * root.render();
 * ```
 *
 * @category Entry points
 */
export function createContainer(scene: Object3D, params: ContainerParams = {}): Container {
  return new Container(scene, { ...DEFAULTS, ...params });
}
