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
import { Polygon } from './Polygon.js';
import { parseColor } from './render/index.js';
import { getFont } from './text/index.js';
import { DEFAULT_FONT_SIZE, DEFAULT_TEXT_COLOR } from './textLayout.js';
import type { CheckboxParams, CheckboxCallbacks } from './types.js';

/** The box's default size when `width`/`height` are omitted — roughly "one line of text tall", the same scale `Icon` defaults to. Exported so `Select`'s own per-row box defaults to this exact same size, rather than a second, independently-hardcoded copy that could silently drift out of sync. */
export const DEFAULT_BOX_SIZE = 0.03;
/**
 * The box's own resting fill color — unlike an earlier version of this
 * class, checked/unchecked no longer swap the box's own fill between two
 * colors; the box stays this one neutral color regardless of state, and a
 * `Polygon` checkmark (see `CHECK_COLOR`/`CHECK_STROKE_*` below) is shown or
 * hidden instead — matching the visual reference this was designed against
 * (`docs/guide/assets/basic-panel-preview.svg`'s own checkbox).
 */
const BOX_COLOR = new Color('#323844');
/** The checkmark's own stroke color — a distinct accent, not a lightened/darkened `BOX_COLOR`, so it reads clearly against the box at any hover/press state. */
const CHECK_COLOR = new Color('#55d6be');
const HOVER_LIGHTEN = 0.2;
const PRESS_DARKEN = 0.3;
/** `CheckboxParams.disabledColor`'s default — a neutral, muted gray, distinct from `BOX_COLOR` so "disabled" reads clearly. */
const DEFAULT_DISABLED_COLOR = '#555555';
/** A collision proxy's thickness along Z — thin, only needs to catch a roughly head-on ray. */
const BOX_PROXY_DEPTH = 0.01;

/**
 * The checkmark's two strokes, as literal vertex quads in the box's own 0-1
 * space (see `Polygon`'s own doc comment for that convention) — a short
 * lower-left leg and a longer upper-right leg, each a thin rectangle running
 * along the tick's own line direction (computed once, by hand, offline; not
 * worth computing at runtime for a shape that never changes). Together they
 * trace an ordinary ✓ shape, matching the reference SVG's own checkmark.
 */
// Wound counter-clockwise (matching the working rectangle every other Polygon caller in this
// codebase uses, e.g. examples/basic's own network-bar quads) — PolygonBatch's material has no
// explicit `side` override, so it defaults to `THREE.FrontSide`'s ordinary backface culling,
// which silently discards a clockwise-wound instance instead of drawing it.
const CHECK_STROKE_SHORT: readonly (readonly [number, number])[] = [
  [0.17, 0.49],
  [0.39, 0.25],
  [0.45, 0.31],
  [0.23, 0.55],
];
const CHECK_STROKE_LONG: readonly (readonly [number, number])[] = [
  [0.45, 0.25],
  [0.83, 0.71],
  [0.77, 0.77],
  [0.39, 0.31],
];

/**
 * A labeled toggle — a small square `Container` (the box) plus a sibling
 * `Text` label, laid out in a row `Container` exactly like any other pair of
 * `Container` children (both added via `row.addContainer`/`row.addText`, so
 * they participate in the row's own flex layout normally — unlike
 * `Slider`'s free-floating thumb, the box's size is always fixed from
 * `CheckboxParams`, so its collision proxy never needs resizing after
 * construction). Hit-testing and the press state machine follow the same
 * collision-proxy-plus-`THREE.Raycaster` convention as `Button`, but a
 * completed press toggles `checked` and fires `onChange` instead of firing
 * `onClick`.
 *
 * @category Widgets
 */
export class Checkbox extends Node implements Interactive {
  /** The label text shown beside the box. */
  readonly label: string;
  private readonly callbacks: CheckboxCallbacks;
  private readonly row: Container;
  /** The indicator box, exposed for introspection (tests, debugging); drive the checkbox through `checked` instead. */
  readonly box: Container;
  private readonly checkMarkShort: Polygon;
  private readonly checkMarkLong: Polygon;
  private readonly boxProxy: Mesh;
  private isChecked: boolean;
  private hovered = false;
  private pressed = false;
  /** The handle that currently owns this checkbox's press, or `null` when none does. */
  private pressHandle: PressHandle | null = null;
  private isEnabled: boolean;
  private readonly disabledColor: Color;
  /** The box's resting fill; hover and press shades derive from it. */
  private readonly boxColor: Color;

  constructor(
    parent: Object3D,
    label: string,
    params: CheckboxParams = {},
    callbacks: CheckboxCallbacks = {}
  ) {
    super(parent);
    this.guard(getFont); // the label needs it: fail before the polygons allocate batch slots
    this.label = label;
    this.isChecked = params.checked ?? false;
    this.callbacks = callbacks;
    this.isEnabled = params.enabled ?? true;
    this.disabledColor = parseColor(params.disabledColor ?? DEFAULT_DISABLED_COLOR).color;
    this.boxColor = params.boxColor ? parseColor(params.boxColor).color : BOX_COLOR;
    const checkColor = params.checkColor ?? colorToHex(CHECK_COLOR);

    const width = params.width ?? DEFAULT_BOX_SIZE;
    const height = params.height ?? DEFAULT_BOX_SIZE;

    this.row = new Container(this.object3D, {
      direction: 'row',
      gap: DEFAULT_BOX_SIZE * 0.6,
      alignItems: 'center',
    });
    // A Container's fill isn't actually built until its first render() (see Container.ts's own
    // "zero until first layout pass" convention) — a post-construction repaint() call would be a
    // silent no-op here. Baking the correct starting color in directly is what makes a Checkbox
    // built with enabled: false actually start disabled.
    this.box = this.row.addContainer({
      width,
      height,
      backgroundColor: this.isEnabled ? colorToHex(this.boxColor) : colorToHex(this.disabledColor),
      borderRadius: Math.min(width, height) * 0.15,
    });
    // A Polygon's own batch slot is allocated immediately at construction (unlike a Container's
    // fill), so its initial `visible` — unlike the box's own background color above — can safely
    // reflect the real starting `checked` state right here, with no separate post-construction
    // repaint() step needed for this part.
    this.checkMarkShort = this.box.addPolygon(CHECK_STROKE_SHORT, {
      color: checkColor,
      visible: this.isChecked,
    });
    this.checkMarkLong = this.box.addPolygon(CHECK_STROKE_LONG, {
      color: checkColor,
      visible: this.isChecked,
    });
    this.row.addText(label, {
      fontSize: DEFAULT_FONT_SIZE,
      color: DEFAULT_TEXT_COLOR,
      ...params.labelParams,
    });

    // Sized to the whole row (box + gap + label), not just the box, so hovering/clicking the
    // label toggles the checkbox too — matches ordinary checkbox UX. Attached to `row`, not
    // `box`, so it's centered on the row's own resolved bounds (see `Button`'s identical
    // zero-then-resize-in-`applyOwnLayout` pattern, since the row's size isn't known yet here).
    this.boxProxy = new Mesh(new BoxGeometry(0, 0, BOX_PROXY_DEPTH), new MeshBasicMaterial());
    this.boxProxy.layers.set(COLLISION_LAYER);
    this.row.object3D.add(this.boxProxy);
  }

  /** Whether the checkbox is currently checked. */
  get checked(): boolean {
    return this.isChecked;
  }

  /** Programmatic set — the same paint-only write path a press uses. Never fires `onChange`, which is reserved for real user interaction. */
  set checked(value: boolean) {
    this.isChecked = value;
    this.repaint();
  }

  /** The callbacks this checkbox was constructed with — exposed for the interaction system. */
  get eventCallbacks(): CheckboxCallbacks {
    return this.callbacks;
  }

  /** Raycasts the box's collision proxy — never its real render geometry. Note this is a pure geometry query, unaffected by `enabled`; interaction is actually blocked in `setHovered`/`onPressStart`, not here. */
  hitTest(raycaster: Raycaster): boolean {
    return raycaster.intersectObject(this.boxProxy, false).length > 0;
  }

  /** Whether this checkbox currently responds to hover/press interaction. */
  get enabled(): boolean {
    return this.isEnabled;
  }

  /** Enables/disables interaction; a no-op if unchanged. While disabled, the box repaints to `disabledColor` and stays there — `setHovered`/`onPressStart` both become no-ops for repaint/toggle purposes until re-enabled. */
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
   * `setEnabled(true)` re-enables the checkbox), but only repaints while
   * enabled — while disabled, the box already shows `disabledColor`
   * regardless, so there's nothing to repaint.
   */
  setHovered(hovered: boolean): void {
    if (hovered === this.hovered) return;
    this.hovered = hovered;
    if (this.isEnabled) this.repaint();
  }

  /** Begins a press: repaints the box to its press color. A no-op while disabled — a press can't begin at all, so `onPressEnd`'s later `wasPressed` check naturally stays false and never misfires a toggle. */
  onPressStart(): void {
    if (!this.isEnabled) return;
    this.pressed = true;
    this.repaint();
  }

  /**
   * Ends a press: toggles `checked` and fires `onChange` only if the release
   * is still over this same box — press-then-release-on-same-target, so a
   * ray that drifts off the box mid-press never misfires a toggle.
   */
  onPressEnd(confirmed = false): void {
    const wasPressed = this.pressed;
    this.pressed = false;
    this.pressHandle = null;
    // A release the caller already checked against its own ray needs no shared hover.
    if (wasPressed && (confirmed || this.hovered)) {
      this.isChecked = !this.isChecked;
      this.callbacks.onChange?.(this.isChecked);
    }
    this.repaint();
  }

  /** Abandons a press: repaints out of the press color and never toggles. */
  onPressCancel(): void {
    this.pressed = false;
    this.pressHandle = null;
    this.repaint();
  }

  /** Frees everything this checkbox owns: its row, box, check marks and label (batched slots included) and its hit-test proxy. A press still held when this runs can no longer toggle. */
  override destroy(): void {
    if (this.isDestroyed) return;
    this.pressed = false;
    this.pressHandle = null;
    this.hovered = false;
    this.row.destroy(); // recursively frees the box, polygons and label
    disposeProxy(this.boxProxy);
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

   * `Node.toLayoutNode` — see that method's own doc comment. Delegates to the internal row `Container`'s own layout node.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const node = this.row.toLayoutNode(layoutNodeOf);
    layoutNodeOf.set(this, node);
    return node;
  }

  /**

   * `Node.applyOwnLayout` — see that method's own doc comment. Delegates to the internal row `Container`, then resizes the collision proxy to match.

   *

   * @internal

   */
  override applyOwnLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    this.row.applyOwnLayout(layoutNodeOf, rects);
    const rect = rects.get(layoutNodeOf.get(this)!)!;
    this.resizeCollisionProxy(rect.width, rect.height);
  }

  /**

   * `Node.refreshBatchTransforms` — see that method's own doc comment. Delegates to the internal row `Container`.

   *

   * @internal

   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    this.row.refreshBatchTransforms(matrixWorldFresh);
  }

  /** Rebuilds the collision proxy at the row's resolved size — geometry can't be resized in place, so this disposes and replaces it. */
  private resizeCollisionProxy(width: number, height: number): void {
    this.boxProxy.geometry.dispose();
    this.boxProxy.geometry = new BoxGeometry(width, height, BOX_PROXY_DEPTH);
  }

  /** Repaints the box to match the current checked/hover/press state. */
  private repaint(): void {
    // The checkmark's own visibility always reflects the real checked state, independent of
    // enabled/hover/press — a disabled-but-checked box still shows its tick, just on a muted box
    // color below, matching ordinary disabled-checkbox UX.
    this.checkMarkShort.setVisible(this.isChecked);
    this.checkMarkLong.setVisible(this.isChecked);

    if (!this.isEnabled) {
      this.box.setFillColor(this.disabledColor);
      return;
    }
    const color = this.pressed
      ? this.boxColor.clone().multiplyScalar(1 - PRESS_DARKEN)
      : this.hovered
        ? this.boxColor.clone().lerp(new Color(0xffffff), HOVER_LIGHTEN)
        : this.boxColor;
    this.box.setFillColor(color);
  }
}

/** Formats a `THREE.Color` as a `#rrggbb` string, for `ContainerParams.backgroundColor`. */
function colorToHex(color: Color): string {
  return `#${color.getHexString()}`;
}
