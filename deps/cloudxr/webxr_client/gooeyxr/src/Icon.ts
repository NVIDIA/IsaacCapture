/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Mesh, MeshBasicMaterial, PlaneGeometry, type Object3D } from 'three';

import { getIconTexture } from './icon/index.js';
import type { LayoutNode } from './layout/index.js';
import { createLeafLayoutNode } from './layout/index.js';
import { Node } from './Node.js';
import { RENDER_ORDER_DECORATION } from './render/renderOrder.js';
import type { IconParams } from './types.js';

/** `IconParams`' size default when neither `width` nor `height` is given — the same rough scale as this library's default font size (`DEFAULT_FONT_SIZE`), so an icon reads as roughly "one line of text tall" out of the box. */
const DEFAULT_ICON_SIZE = 0.05;

/**
 * A static image drawn from a registered icon (see `registerIcon` in
 * `src/icon`) — a single textured quad, built once at construction and
 * never rebuilt. A leaf in layout: it contributes its fixed `width`/
 * `height` (each independently defaulting to `DEFAULT_ICON_SIZE` if
 * omitted) to its parent's layout, the same way `Text` contributes its
 * measured size, but never has children of its own.
 * @throws at construction if `source` hasn't been `registerIcon`-ed yet.
 *
 * @category Nodes
 */
export class Icon extends Node {
  /** The name this icon was registered under (see `registerIcon`). */
  readonly source: string;
  /** The params this icon was constructed with. */
  readonly params: IconParams;
  private readonly mesh: Mesh;

  constructor(parent: Object3D, source: string, params: IconParams = {}) {
    super(parent);
    this.source = source;
    this.params = params;

    const texture = this.guard(() => {
      const found = getIconTexture(source);
      if (!found) {
        throw new Error(
          `Icon: no icon registered under "${source}" — call registerIcon("${source}", texture) before constructing an Icon that references it.`
        );
      }
      return found;
    });

    const width = params.width ?? DEFAULT_ICON_SIZE;
    const height = params.height ?? DEFAULT_ICON_SIZE;
    // depthWrite: false — same reasoning as every other transparent UI material in this codebase
    // (see materialGL.ts's own doc comment): without it, a fully-transparent pixel of the icon's
    // own texture would still write a depth value, depth-culling whatever's meant to be visible
    // behind it at exactly that pixel.
    const material = new MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false });
    this.mesh = new Mesh(new PlaneGeometry(width, height), material);
    // See render/renderOrder.ts's own doc comment for why this is needed now that depthWrite is false.
    this.mesh.renderOrder = RENDER_ORDER_DECORATION;
    this.object3D.add(this.mesh);
  }

  /**
   * Disposes this icon's own plane geometry and material before detaching it, so changing views
   * repeatedly does not leak GPU resources. The registered texture is shared with every other icon
   * of the same name and is never disposed here. Safe to call more than once.
   */
  override destroy(): void {
    // Dispose only once: a repeat call must not touch resources already released.
    if (this.isDestroyed) return;
    this.mesh.geometry.dispose();
    (this.mesh.material as MeshBasicMaterial).dispose();
    super.destroy();
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. A fixed-size leaf — `width`/`height` never change after construction.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const width = this.params.width ?? DEFAULT_ICON_SIZE;
    const height = this.params.height ?? DEFAULT_ICON_SIZE;
    const node = createLeafLayoutNode(() => ({ width, height }));
    layoutNodeOf.set(this, node);
    return node;
  }
}
