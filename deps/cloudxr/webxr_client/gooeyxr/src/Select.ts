/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BoxGeometry, Color, Mesh, MeshBasicMaterial, type Object3D, type Raycaster } from 'three';

import { DEFAULT_BOX_SIZE } from './Checkbox.js';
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
import { DEFAULT_FONT_SIZE, DEFAULT_TEXT_COLOR } from './textLayout.js';
import type { SelectParams, SelectCallbacks } from './types.js';
const SELECTED_COLOR = new Color('#4caf50');
const UNSELECTED_COLOR = new Color('#3a3a3a');
const HOVER_LIGHTEN = 0.2;
const PRESS_DARKEN = 0.3;
/** `SelectParams.disabledColor`'s default — a neutral, muted gray, applied uniformly to every row (not just varied per selected/unselected) while disabled. */
const DEFAULT_DISABLED_COLOR = '#555555';
/** A collision proxy's thickness along Z — thin, only needs to catch a roughly head-on ray. */
const BOX_PROXY_DEPTH = 0.01;

/** One option row's constructed parts — per-row hover/press state lives on `Select` itself, keyed by index. */
interface Row {
  row: Container;
  box: Container;
  boxProxy: Mesh;
}

/**
 * A column of mutually-exclusive, checkbox-shaped rows — not a dropdown,
 * always fully expanded. Each row is a small square box `Container` plus a
 * sibling label `Text`, both real children of that row's own `Container`
 * (same composition `Checkbox` uses), stacked in one outer column
 * `Container`. Reuses the same collision-proxy-plus-`THREE.Raycaster`
 * per-row press state machine as `Checkbox`, but owns one new behavior
 * `Checkbox` doesn't need: pressing a row selects it and deselects every
 * other row, with the exclusivity logic living here rather than pushed
 * down into a shared row primitive.
 *
 * @category Widgets
 */
export class Select extends Node implements Interactive {
  /** The option labels, in row order. */
  readonly options: readonly string[];
  private readonly callbacks: SelectCallbacks;
  private readonly column: Container;
  private readonly rows: Row[];
  private selected: number;
  private hoveredIndex: number | null = null;
  private pressedIndex: number | null = null;
  /** The handle that currently owns this select's press, or `null` when none does. */
  private pressHandle: PressHandle | null = null;
  private readonly boxSize: number;
  private isEnabled: boolean;
  private readonly disabledColor: Color;

  constructor(
    parent: Object3D,
    options: string[],
    params: SelectParams = {},
    callbacks: SelectCallbacks = {}
  ) {
    super(parent);
    this.guard(() => {
      if (options.length === 0) {
        // A select with no options has nothing to select — not a valid widget.
        throw new RangeError('Select: options must be a non-empty array.');
      }
      getFont(); // every row has a label: fail before any row allocates batch slots
    });
    // Copied so the caller reversing or editing its own array later cannot desync rows from callbacks.
    this.options = [...options];
    this.selected = clampIndex(params.selectedIndex ?? 0, options.length);
    this.callbacks = callbacks;
    this.boxSize = params.boxSize ?? DEFAULT_BOX_SIZE;
    this.isEnabled = params.enabled ?? true;
    this.disabledColor = parseColor(params.disabledColor ?? DEFAULT_DISABLED_COLOR).color;

    this.column = new Container(this.object3D, {
      gap: params.gap ?? this.boxSize * 0.5,
      align: 'left',
    });
    this.rows = this.options.map((option, index) => this.buildRow(option, index));
  }

  /** The index of the currently-selected option. */
  get selectedIndex(): number {
    return this.selected;
  }

  /** Programmatic set — the same paint-only write path a press uses. Never fires `onChange`, which is reserved for real user interaction.
   * @throws if `index` is out of range for `options`. */
  set selectedIndex(index: number) {
    // Reject an out-of-range index outright — a caller bug worth surfacing, not something to silently clamp.
    if (index < 0 || index >= this.options.length) {
      throw new RangeError(
        `Select: index ${index} is out of range (${this.options.length} option(s)).`
      );
    }
    this.selected = index;
    this.repaintAll();
  }

  /** The currently-selected option's label. */
  get selectedOption(): string {
    return this.options[this.selected];
  }

  /** The callbacks this select was constructed with — exposed for the interaction system. */
  get eventCallbacks(): SelectCallbacks {
    return this.callbacks;
  }

  /** Each row's box `Container` — exposed for introspection/testing, in option order. */
  get rowBoxes(): readonly Container[] {
    return this.rows.map(r => r.box);
  }

  /** Raycasts every row's collision proxy and returns the index of the one hit, or `null` if none. Note this is a pure geometry query, unaffected by `enabled`; interaction is actually blocked in `setHovered`/`onPressStart`, not here. */
  hitTest(raycaster: Raycaster): number | null {
    // Rows never overlap, so at most one proxy can be hit — return the first (only) match.
    for (let i = 0; i < this.rows.length; i++) {
      if (raycaster.intersectObject(this.rows[i].boxProxy, false).length > 0) return i;
    }
    return null;
  }

  /** Whether this select currently responds to hover/press interaction. */
  get enabled(): boolean {
    return this.isEnabled;
  }

  /** Enables/disables interaction; a no-op if unchanged. While disabled, every row repaints to `disabledColor` and stays there — `setHovered`/`onPressStart` both become no-ops for repaint/selection purposes until re-enabled. */
  setEnabled(enabled: boolean): void {
    if (enabled === this.isEnabled) return;
    this.isEnabled = enabled;
    if (!enabled) this.onPressCancel(); // a held press must not outlive being disabled
    this.repaintAll();
  }

  /**
   * Updates which row (if any) is hovered; a no-op if unchanged. Always
   * tracks the real hover state (even while disabled, so it's already
   * correct the moment `setEnabled(true)` re-enables the select), but only
   * repaints while enabled — while disabled, every row already shows
   * `disabledColor` regardless, so there's nothing to repaint.
   */
  setHovered(index: number | null): void {
    if (index === this.hoveredIndex) return;
    const previous = this.hoveredIndex;
    this.hoveredIndex = index;
    if (!this.isEnabled) return;
    if (previous !== null) this.repaintRow(previous);
    if (index !== null) this.repaintRow(index);
  }

  /** Begins a press on whichever row is currently hovered; a no-op if none is, or if disabled. */
  onPressStart(): void {
    if (!this.isEnabled || this.hoveredIndex === null) return;
    this.pressedIndex = this.hoveredIndex;
    this.repaintRow(this.pressedIndex);
  }

  /**
   * Ends a press: selects the pressed row and fires `onChange` only if the
   * release is still over that same row — press-then-release-on-same-
   * target, so a ray that drifts off the row mid-press never misfires a
   * selection change.
   */
  onPressEnd(confirmed = false): void {
    const pressed = this.pressedIndex;
    this.pressedIndex = null;
    this.pressHandle = null;
    // A release the caller already checked against its own ray needs no shared hover: another
    // pointer hovering a different row must not veto it.
    const overPressed = confirmed || pressed === this.hoveredIndex;
    if (pressed !== null && overPressed && pressed !== this.selected) {
      this.selected = pressed;
      this.repaintAll();
      this.callbacks.onChange?.(this.selected, this.selectedOption);
    } else if (pressed !== null) {
      // Not a selection change (ray drifted off the row, or it was already selected) — still
      // revert that row's paint out of its press color.
      this.repaintRow(pressed);
    }
  }

  /** `Interactive.updateHover` — see that interface's own doc comment. Picks the first raycaster that hits any row, in list order, rather than every hit index — a ray can only ever hover one row of a Select at a time anyway (rows never overlap), so "first hit wins" is enough to satisfy the union-across-pointers contract without inventing multi-row hover. */
  updateHover(raycasters: readonly Raycaster[]): void {
    let index: number | null = null;
    for (const raycaster of raycasters) {
      const hit = this.hitTest(raycaster);
      if (hit !== null) {
        index = hit;
        break;
      }
    }
    this.setHovered(index);
  }

  /** Frees everything this select owns: every row, box and label (batched slots included) and each row's hit-test proxy. A press still held when this runs can no longer select. */
  override destroy(): void {
    if (this.isDestroyed) return;
    this.pressedIndex = null;
    this.pressHandle = null;
    this.hoveredIndex = null;
    for (const { boxProxy } of this.rows) disposeProxy(boxProxy);
    this.column.destroy(); // recursively frees the rows, boxes and labels
    super.destroy();
  }

  /** Abandons a press: repaints the pressed row out of its press color and never selects. */
  onPressCancel(): void {
    const pressed = this.pressedIndex;
    this.pressedIndex = null;
    this.pressHandle = null;
    if (pressed !== null) this.repaintRow(pressed);
  }

  /** `Interactive.tryPress` — see that interface's own doc comment. Refuses while a row is already pressed, since one pressed row cannot serve two pointers. `setHovered` is called first (not just relied on from a prior hover pass) since `onPressStart` presses whichever row `hoveredIndex` currently names — this keeps a press correct even for an XR controller's discrete select event with no preceding hover update this frame. */
  tryPress(raycaster: Raycaster): PressHandle | null {
    const index = this.hitTest(raycaster);
    if (index === null || this.pressedIndex !== null) return null;
    this.setHovered(index);
    this.onPressStart();
    // A disabled Select presses nothing; there is then nothing to release or cancel.
    if (this.pressedIndex === null) return null;
    const handle = createPressHandle(
      {
        onPressEnd: confirmed => this.onPressEnd(confirmed),
        onPressCancel: () => this.onPressCancel(),
        stillOver: rc => this.hitTest(rc) === this.pressedIndex,
      },
      candidate => candidate === this.pressHandle
    );
    this.pressHandle = handle;
    return handle;
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. Delegates to the internal column `Container`'s own layout node.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const node = this.column.toLayoutNode(layoutNodeOf);
    layoutNodeOf.set(this, node);
    return node;
  }

  /**

   * `Node.applyOwnLayout` — see that method's own doc comment. Delegates to the internal column `Container`, then resizes each row's own collision proxy independently.

   *

   * @internal

   */
  override applyOwnLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    this.column.applyOwnLayout(layoutNodeOf, rects);
    // Each row resolves to its own rect, so each row's proxy is resized independently —
    // geometry can't be resized in place, only disposed and replaced (see Button's identical pattern).
    for (const { row, boxProxy } of this.rows) {
      const rect = rects.get(layoutNodeOf.get(row)!)!;
      boxProxy.geometry.dispose();
      boxProxy.geometry = new BoxGeometry(rect.width, rect.height, BOX_PROXY_DEPTH);
    }
  }

  /**

   * `Node.refreshBatchTransforms` — see that method's own doc comment. Delegates to the internal column `Container`.

   *

   * @internal

   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    this.column.refreshBatchTransforms(matrixWorldFresh);
  }

  /** Builds one option's row: a row Container holding a box Container and a label Text, plus the box's collision proxy. */
  private buildRow(option: string, index: number): Row {
    const row = this.column.addContainer({
      direction: 'row',
      gap: this.boxSize * 0.6,
      alignItems: 'center',
    });
    // A Container's fill isn't actually built until its first render() (see Container.ts's own
    // "zero until first layout pass" convention) — a post-construction repaintAll() call would be
    // a silent no-op here. Baking the correct starting color in directly is what makes a Select
    // built with enabled: false actually start disabled.
    const box = row.addContainer({
      width: this.boxSize,
      height: this.boxSize,
      backgroundColor: this.isEnabled
        ? colorToHex(index === this.selected ? SELECTED_COLOR : UNSELECTED_COLOR)
        : colorToHex(this.disabledColor),
      borderRadius: this.boxSize * 0.15,
    });
    row.addText(option, { fontSize: DEFAULT_FONT_SIZE, color: DEFAULT_TEXT_COLOR });

    // Sized to the whole row (box + gap + label), not just the box, so hovering/clicking the
    // label selects the row too — matches Checkbox's identical fix. Attached to `row`, not
    // `box`, so it's centered on the row's own resolved bounds; zero-sized here and resized in
    // `applyOwnLayout` once that's known (see `Button`'s identical pattern).
    const boxProxy = new Mesh(new BoxGeometry(0, 0, BOX_PROXY_DEPTH), new MeshBasicMaterial());
    boxProxy.layers.set(COLLISION_LAYER);
    row.object3D.add(boxProxy);

    return { row, box, boxProxy };
  }

  /** Repaints every row — used after a selection change, since both the newly- and previously-selected rows need to update. */
  private repaintAll(): void {
    for (let i = 0; i < this.rows.length; i++) this.repaintRow(i);
  }

  /** Repaints one row's box to match its current selected/hovered/pressed state. */
  private repaintRow(index: number): void {
    if (!this.isEnabled) {
      this.rows[index].box.setFillColor(this.disabledColor);
      return;
    }
    const base = index === this.selected ? SELECTED_COLOR : UNSELECTED_COLOR;
    const pressed = index === this.pressedIndex;
    const hovered = index === this.hoveredIndex;
    const color = pressed
      ? base.clone().multiplyScalar(1 - PRESS_DARKEN)
      : hovered
        ? base.clone().lerp(new Color(0xffffff), HOVER_LIGHTEN)
        : base;
    this.rows[index].box.setFillColor(color);
  }
}

/** Restricts `index` to a valid position within an `optionCount`-length list. */
function clampIndex(index: number, optionCount: number): number {
  return Math.min(Math.max(index, 0), optionCount - 1);
}

/** Formats a `THREE.Color` as a `#rrggbb` string, for `ContainerParams.backgroundColor`. */
function colorToHex(color: Color): string {
  return `#${color.getHexString()}`;
}
