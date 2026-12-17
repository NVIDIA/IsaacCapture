/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BoxGeometry, Color, Mesh, MeshBasicMaterial, type Object3D, type Raycaster } from 'three';

import { Container } from './Container.js';
import {
  COLLISION_LAYER,
  createPressHandle,
  disposeProxy,
  type Interactive,
  type PressHandle,
} from './interact.js';
import type { LayoutNode, Rect } from './layout/index.js';
import { Node } from './Node.js';
import { parseColor } from './render/index.js';
import { getFont } from './text/index.js';
import { Text } from './Text.js';
import type { ButtonParams, ButtonCallbacks } from './types.js';

/**
 * How much the hover fill color shifts from the base, as a fraction of the
 * way toward white. Multiplicative/lerp-toward-an-endpoint, not an additive
 * `Color.offsetHSL` lightness delta — three.js's `Color` operates in a
 * linear working space by default, where the same absolute lightness offset
 * is a much larger perceptual jump for a dark color than a light one, and
 * can clip a dark base color (e.g. a typical dark UI fill) straight to
 * pure black.
 */
const HOVER_LIGHTEN = 0.2;

/** `ButtonParams.pressColor`'s default — a flat, fixed yellow rather than a shift from the base color, so a press always reads clearly regardless of the button's own base color. Matches Container's own default handle-hover color for a consistent "yellow means actively interacting" convention across the library. */
const DEFAULT_PRESS_COLOR = 'yellow';

/** `ButtonParams.disabledColor`'s default — a neutral, muted gray, independent of `backgroundColor`, so "disabled" reads consistently regardless of the button's own base color. */
const DEFAULT_DISABLED_COLOR = '#555555';

/** A collision proxy's thickness along Z — thin, only needs to catch a roughly head-on ray. */
const COLLISION_PROXY_DEPTH = 0.01;

/**
 * A Container with an attached press/hover state machine and a label — not a
 * separate render primitive. Composes a `Container` internally (rather than
 * extending it) purely to avoid a circular class hierarchy with `Container`,
 * which itself constructs `Button`s. Its label defaults to centered on both
 * axes (`justifyContent: 'center'`, on top of `Container`'s own
 * `align: 'center'` default) — a single-line label reads as "centered in
 * the button" out of the box, unless the caller overrides it.
 *
 * Hit-testing uses a plain low-poly `BoxGeometry` collision proxy — never
 * the button's real fill/label geometry — raycasted via a standard
 * `THREE.Raycaster` the caller drives (see `hitTest`). Hover/press feedback
 * is a live fill-color repaint, derived from `backgroundColor` if one was
 * given; a button with no `backgroundColor` still fires every callback, it
 * just has no fill to visibly repaint.
 *
 * @category Widgets
 */
export class Button extends Node implements Interactive {
  /** The button's label node, e.g. to change its text via `label.text`. */
  readonly label: Text;
  /** The params this button was constructed with. */
  readonly params: ButtonParams;
  private readonly callbacks: ButtonCallbacks;
  private readonly container: Container;
  private readonly collisionProxy: Mesh;
  private readonly baseColor: Color | null;
  private readonly hoverColor: Color | null;
  private readonly pressColor: Color | null;
  private readonly disabledColor: Color | null;
  /** Each state's alpha from its CSS color, so a translucent button keeps its translucency through hover, press and disabled. */
  private readonly opacities: { base: number; hover: number; press: number; disabled: number } = {
    base: 1,
    hover: 1,
    press: 1,
    disabled: 1,
  };
  private hovered = false;
  private pressed = false;
  /** The handle that currently owns this button's press, or `null` when none does. */
  private pressHandle: PressHandle | null = null;
  private isEnabled = true;

  constructor(
    parent: Object3D,
    text: string,
    params: ButtonParams = {},
    callbacks: ButtonCallbacks = {}
  ) {
    super(parent);
    this.guard(getFont); // the label needs it: fail before the button builds anything
    this.params = params;
    this.callbacks = callbacks;
    this.isEnabled = params.enabled ?? true;

    if (params.backgroundColor) {
      const base = parseColor(params.backgroundColor);
      const hover = params.hoverColor ? parseColor(params.hoverColor) : null;
      const press = parseColor(params.pressColor ?? DEFAULT_PRESS_COLOR);
      const disabled = parseColor(params.disabledColor ?? DEFAULT_DISABLED_COLOR);
      this.baseColor = base.color;
      this.hoverColor = hover
        ? hover.color
        : base.color.clone().lerp(new Color(0xffffff), HOVER_LIGHTEN);
      this.pressColor = press.color;
      this.disabledColor = disabled.color;
      // A derived hover shade keeps the base alpha; an explicit state color brings its own.
      this.opacities = {
        base: base.opacity,
        hover: hover ? hover.opacity : base.opacity,
        press: press.opacity,
        disabled: disabled.opacity,
      };
    } else {
      this.baseColor = this.hoverColor = this.pressColor = this.disabledColor = null;
    }

    // A Container's fill isn't actually built until its first render() (see Container.ts's own
    // "zero until first layout pass" convention) — a post-construction repaint() call here would
    // be a silent no-op. Baking the correct starting color into the Container's own construction
    // params instead is what makes a Button built with enabled: false actually start disabled.
    this.container = new Container(this.object3D, {
      justifyContent: 'center',
      // An icon sits before the label on one row; both stay inside this one button's hit target.
      ...(params.icon
        ? { direction: 'row' as const, alignItems: 'center' as const, gap: 0.01 }
        : {}),
      ...params,
      backgroundColor:
        !this.isEnabled && this.disabledColor
          ? cssColor(this.disabledColor, this.opacities.disabled)
          : params.backgroundColor,
    });
    // A missing icon detaches the half-built button rather than leaving it behind (see Node.guard).
    if (params.icon) {
      const iconName = params.icon;
      this.guard(() => this.container.addIcon(iconName, params.iconParams));
    }
    this.label = this.container.addText(text, params.labelParams);

    this.collisionProxy = new Mesh(
      new BoxGeometry(0, 0, COLLISION_PROXY_DEPTH),
      new MeshBasicMaterial()
    );
    this.collisionProxy.layers.set(COLLISION_LAYER);
    this.object3D.add(this.collisionProxy);
  }

  /** The callbacks this button was constructed with — exposed for the future interaction system. */
  get eventCallbacks(): ButtonCallbacks {
    return this.callbacks;
  }

  /** Raycasts this button's collision proxy — never its real render geometry. Note this is a pure geometry query, unaffected by `enabled`; interaction is actually blocked in `setHovered`/`onPressStart`, not here. */
  hitTest(raycaster: Raycaster): boolean {
    return raycaster.intersectObject(this.collisionProxy, false).length > 0;
  }

  /** Whether this button currently responds to hover/press interaction. */
  get enabled(): boolean {
    return this.isEnabled;
  }

  /**
   * Enables/disables interaction; a no-op if unchanged. While disabled, the
   * fill repaints to `disabledColor` and stays there — `setHovered`/
   * `onPressStart` both become no-ops for callback/repaint purposes (see
   * their own doc comments) until re-enabled.
   */
  setEnabled(enabled: boolean): void {
    if (enabled === this.isEnabled) return;
    this.isEnabled = enabled;
    if (!enabled && this.pressed)
      this.onPressCancel(); // a held press must not outlive being disabled
    else this.repaint();
  }

  /**
   * Updates hover state; a no-op if unchanged. Always tracks the real hover
   * state (even while disabled, so it's already correct the moment
   * `setEnabled(true)` re-enables the button), but only fires
   * `onHoverStart`/`onHoverEnd` and repaints while enabled — while
   * disabled, the fill already shows `disabledColor` regardless, so
   * there's nothing to repaint.
   */
  setHovered(hovered: boolean): void {
    if (hovered === this.hovered) return;
    this.hovered = hovered;
    if (!this.isEnabled) return;
    if (hovered) this.callbacks.onHoverStart?.();
    else this.callbacks.onHoverEnd?.();
    this.repaint();
  }

  /** Begins a press: fires `onPressStart` and repaints to the press color. A no-op while disabled — a press can't begin at all, so `onPressEnd`'s later `wasPressed` check naturally stays false and never misfires `onClick`. */
  onPressStart(): void {
    if (!this.isEnabled) return;
    this.pressed = true;
    this.callbacks.onPressStart?.();
    this.repaint();
  }

  /**
   * Ends a press: fires `onPressEnd`, then `onClick` only if the release is
   * still over this same button — press-then-release-on-same-target, so a
   * ray that drifts off the button mid-press (or a controller shake) never
   * misfires a click.
   */
  onPressEnd(confirmed = false): void {
    const wasPressed = this.pressed;
    this.pressed = false;
    this.pressHandle = null;
    this.callbacks.onPressEnd?.();
    this.repaint();
    // A release the caller already checked against its own ray needs no shared hover.
    if (wasPressed && (confirmed || this.hovered)) this.callbacks.onClick?.();
  }

  /** Abandons a press: fires `onPressEnd` and repaints, but never `onClick`, whatever the hover state. */
  onPressCancel(): void {
    this.pressed = false;
    this.pressHandle = null;
    this.callbacks.onPressEnd?.();
    this.repaint();
  }

  /** Frees everything this button owns: its fill and label (batched slots included) and its hit-test proxy. A press still held when this runs can no longer click. */
  override destroy(): void {
    if (this.isDestroyed) return;
    this.pressed = false;
    this.pressHandle = null;
    this.hovered = false;
    this.container.destroy(); // releases the fill and label glyph slots, not just the scene-graph link
    disposeProxy(this.collisionProxy);
    super.destroy();
  }

  /** `Interactive.updateHover` — see that interface's own doc comment. */
  updateHover(raycasters: readonly Raycaster[]): void {
    this.setHovered(raycasters.some(raycaster => this.hitTest(raycaster)));
  }

  /** `Interactive.tryPress` — see that interface's own doc comment. Refuses while already pressed, since one pressed flag cannot serve two pointers. */
  tryPress(raycaster: Raycaster): PressHandle | null {
    if (this.pressed || !this.hitTest(raycaster)) return null;
    this.onPressStart();
    if (!this.pressed) return null; // disabled: nothing was acquired, so there is nothing to hand out
    const handle = createPressHandle(
      {
        onPressEnd: confirmed => this.onPressEnd(confirmed),
        onPressCancel: () => this.onPressCancel(),
        stillOver: rc => this.hitTest(rc),
      },
      candidate => candidate === this.pressHandle
    );
    this.pressHandle = handle;
    return handle;
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    // Delegates to the internal Container's own layout node (which already
    // includes the label), then registers that same node under `this` too,
    // so a parent Container — which holds this Button, not its internal
    // Container, as a child — can look it up by the reference it actually has.
    const node = this.container.toLayoutNode(layoutNodeOf);
    layoutNodeOf.set(this, node);
    return node;
  }

  /**

   * `Node.applyOwnLayout` — see that method's own doc comment. Delegates to the internal `Container`, then resizes the collision proxy to match.

   *

   * @internal

   */
  override applyOwnLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    this.container.applyOwnLayout(layoutNodeOf, rects);
    const rect = rects.get(layoutNodeOf.get(this)!)!;
    this.resizeCollisionProxy(rect.width, rect.height);
  }

  /**

   * `Node.refreshBatchTransforms` — see that method's own doc comment. Delegates to the internal `Container`.

   *

   * @internal

   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    this.container.refreshBatchTransforms(matrixWorldFresh);
  }

  /** Rebuilds the collision proxy at the button's resolved size — geometry can't be resized in place, so this disposes and replaces it. */
  private resizeCollisionProxy(width: number, height: number): void {
    this.collisionProxy.geometry.dispose();
    this.collisionProxy.geometry = new BoxGeometry(width, height, COLLISION_PROXY_DEPTH);
  }

  /** Repaints the fill to match the current hover/press state; a no-op if no `backgroundColor` was ever set. */
  private repaint(): void {
    if (!this.baseColor) return;
    const state = !this.isEnabled
      ? 'disabled'
      : this.pressed
        ? 'press'
        : this.hovered
          ? 'hover'
          : 'base';
    const color = {
      disabled: this.disabledColor,
      press: this.pressColor,
      hover: this.hoverColor,
      base: this.baseColor,
    }[state]!;
    this.container.setFillColor(color, this.opacities[state]);
  }
}

/** A CSS color string for `color` at `opacity`: plain hex when opaque, `rgba()` otherwise, so alpha survives a Container re-parse. */
function cssColor(color: Color, opacity: number): string {
  if (opacity >= 1) return `#${color.getHexString()}`;
  // getStyle() is `rgb(r,g,b)` in sRGB, the space parseColor reads back.
  return color.getStyle().replace('rgb(', 'rgba(').replace(')', `,${opacity})`);
}
