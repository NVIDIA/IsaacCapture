/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BoxGeometry,
  Color,
  Mesh,
  MeshBasicMaterial,
  Plane,
  PlaneGeometry,
  Quaternion,
  Vector3,
  type Object3D,
  type Raycaster,
} from 'three';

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
import type { SliderParams, SliderCallbacks, ContainerParams } from './types.js';

const DEFAULT_WIDTH = 0.3;
const DEFAULT_HEIGHT = 0.02;
/** `SliderParams.trackColor`/`fillColor`/`thumbColor`'s defaults. */
const DEFAULT_TRACK_COLOR = '#3a3a3a';
/** `SliderParams.fillColor`'s default — a teal accent, matching `Checkbox`'s own checkmark color for a consistent accent convention across the library. */
const DEFAULT_FILL_COLOR = '#55d6be';
/** `SliderParams.thumbColor`'s default — a warm gold accent, distinct from both `DEFAULT_THUMB_PRESS_COLOR` (a flatter, pure yellow) and `DEFAULT_THUMB_HOVER_COLOR` (blue) so all three states read as clearly different. */
const DEFAULT_THUMB_COLOR = '#f4c85c';
/** `SliderParams.thumbPressColor`'s default — a flat yellow, matching Button's own default press color for a consistent "yellow means actively interacting" convention across the library. */
const DEFAULT_THUMB_PRESS_COLOR = 'yellow';
/**
 * `SliderParams.thumbHoverColor`'s default — a distinct accent color, not
 * just a lighten-toward-white: the thumb's default resting color
 * (`DEFAULT_THUMB_COLOR`) is already a light gray close to white, so
 * `Button`'s own lighten-based hover feedback (`HOVER_LIGHTEN`) would
 * barely register here. A hue shift toward blue reads as clearly "hovered"
 * regardless of how close the resting color already is to white.
 */
const DEFAULT_THUMB_HOVER_COLOR = '#6fa8ff';
/** `SliderParams.disabledColor`'s default — a neutral, muted gray, distinct from the thumb's other states. */
const DEFAULT_DISABLED_COLOR = '#555555';
/** The thumb's diameter, as a multiple of the track's own thickness — bigger than the track itself so it's easy to grab. */
const THUMB_SCALE = 2.4;
/** A collision proxy's thickness along Z — thin, only needs to catch a roughly head-on ray. */
const THUMB_PROXY_DEPTH = 0.01;
/**
 * How far the thumb is nudged toward the camera relative to the track, so
 * its fill never sits exactly coplanar with (and z-fights against) the
 * track's own fill — the same fixed-nudge convention `Container.ts` uses
 * for its own children, duplicated here (not imported) since the thumb is
 * positioned manually rather than through `Container`'s own layout pass.
 */
const THUMB_Z_STEP = 0.001;
/**
 * How far the progress-fill segment is nudged toward the camera relative to the track — strictly
 * between the track's own plane (`0`) and the thumb's (`THUMB_Z_STEP`), so it draws over the
 * track's own fill but stays behind the thumb.
 */
const FILL_Z_STEP = THUMB_Z_STEP / 3;
/**
 * How far the fill's own rounded left cap is nudged toward the camera relative to the track —
 * strictly between the flat fill rect's own plane (`FILL_Z_STEP`) and the thumb's
 * (`THUMB_Z_STEP`), so the cap's rounded silhouette is what's actually visible at the fill's own
 * left tip (the flat rect's own square corner sits behind it there) without ever z-fighting
 * against either neighbor.
 */
const FILL_CAP_Z_STEP = (THUMB_Z_STEP * 2) / 3;

/** Restricts `value` to `[min, max]`. */
function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

/**
 * A value in `[min, max]`, editable by dragging a thumb — a track
 * `Container` (`width`/`height`, default a thin horizontal bar) plus a
 * small draggable "thumb" `Container` nested inside it but positioned
 * manually (never added via `track.addContainer`, so it never
 * participates in the track's own flex layout). Hit-testing and drag
 * tracking follow the same collision-proxy-plus-`THREE.Raycaster`
 * convention as `Button` (see `interact.ts`), constrained to the track's
 * own local X axis and normalized against its resolved width by `step`.
 *
 * @category Widgets
 */
export class Slider extends Node implements Interactive {
  /** The lowest value. */
  readonly min: number;
  /** The highest value. */
  readonly max: number;
  /** The increment the value snaps to while dragging. */
  readonly step: number;
  private readonly callbacks: SliderCallbacks;
  private readonly track: Container;
  /** The draggable thumb, exposed for introspection (tests, debugging); drive the slider through `value` instead. */
  readonly thumb: Container;
  private readonly fill: Mesh;
  private readonly fillCap: Container;
  private readonly fillCapRadius: number;
  private readonly thumbProxy: Mesh;
  private readonly trackProxy: Mesh;
  private currentValue: number;
  private trackWidth = 0;
  private thumbDiameter: number;
  private dragging = false;
  /** The handle that currently owns this slider's drag, or `null` when none does. */
  private pressHandle: PressHandle | null = null;
  private hovered = false;
  private isEnabled: boolean;
  private readonly thumbColor: Color;
  private readonly thumbHoverColor: Color;
  private readonly thumbPressColor: Color;
  private readonly disabledColor: Color;
  private readonly dragPlane = new Plane();
  private readonly dragPoint = new Vector3();
  // Scratch objects reused across every onDragTo call (fires on every pointermove while
  // dragging) — allocating fresh Vector3/Quaternion instances that often would otherwise churn
  // enough garbage during a sustained drag to cause visible, intermittent GC-pause jank.
  private readonly dragNormal = new Vector3();
  private readonly dragQuaternion = new Quaternion();
  private readonly dragOrigin = new Vector3();

  constructor(parent: Object3D, params: SliderParams, callbacks: SliderCallbacks = {}) {
    super(parent);
    this.guard(() => {
      if (params.min >= params.max) {
        // A degenerate range has no valid position for the thumb, so reject it outright.
        throw new RangeError(`Slider: min (${params.min}) must be less than max (${params.max}).`);
      }
    });
    this.min = params.min;
    this.max = params.max;
    this.step = params.step ?? 1;
    this.currentValue = clamp(params.value ?? params.min, params.min, params.max);
    this.callbacks = callbacks;
    this.thumbColor = parseColor(params.thumbColor ?? DEFAULT_THUMB_COLOR).color;
    this.thumbHoverColor = parseColor(params.thumbHoverColor ?? DEFAULT_THUMB_HOVER_COLOR).color;
    this.thumbPressColor = parseColor(params.thumbPressColor ?? DEFAULT_THUMB_PRESS_COLOR).color;
    this.disabledColor = parseColor(params.disabledColor ?? DEFAULT_DISABLED_COLOR).color;
    this.isEnabled = params.enabled ?? true;

    const width = params.width ?? DEFAULT_WIDTH;
    const height = params.height ?? DEFAULT_HEIGHT;
    this.thumbDiameter = height * THUMB_SCALE;

    this.track = new Container(this.object3D, {
      width,
      height,
      backgroundColor: params.trackColor ?? DEFAULT_TRACK_COLOR,
      borderRadius: height / 2,
    });

    // The filled portion of the track, from its left edge up to the thumb's current position —
    // split into two pieces so the fast-changing part (dragged on every pointermove) never pays
    // for a full geometry rebuild:
    //
    // 1. `fillCap`: a small round dot — an ordinary `Container` (`width`/`height` both `height`,
    //    `borderRadius: height / 2`), pinned once to the track's own left edge and never moved
    //    again except on a genuine track resize. Left in the DEFAULT shared, batched fill path
    //    (unlike `thumb` below, no `batched: false`) specifically because it's static — it never
    //    fights the "re-uploads the batch's entire shared matrices/colors texture on every write"
    //    cost the way something dragged every frame would (see `thumb`'s own doc comment on that).
    // 2. `fill`: a plain flat-edged Mesh providing the actual growing/shrinking portion, positioned
    //    to start at `fillCap`'s own center (so `fillCap`'s rounded silhouette is what's visible at
    //    the tip, not `fill`'s own square corner) and updated via a pure `scale.x` write on every
    //    value change — no geometry rebuild, no GPU buffer re-upload, just a matrix recompute. Its
    //    geometry is built exactly ONCE, at a fixed 1-meter reference width with its own local
    //    origin translated to its own left edge (not centered, `PlaneGeometry`'s own default), so
    //    `scale.x` directly equals the desired width in meters.
    this.fillCapRadius = height / 2;
    this.fillCap = new Container(this.track.object3D, {
      width: height,
      height,
      backgroundColor: params.fillColor ?? DEFAULT_FILL_COLOR,
      borderRadius: this.fillCapRadius,
    });
    this.fillCap.render(); // builds its fill immediately — repositioned once trackWidth is known, see applyOwnLayout

    const fillGeometry = new PlaneGeometry(1, height);
    fillGeometry.translate(0.5, 0, 0);
    this.fill = new Mesh(
      fillGeometry,
      new MeshBasicMaterial({ color: parseColor(params.fillColor ?? DEFAULT_FILL_COLOR).color })
    );
    this.fill.position.z = FILL_Z_STEP;
    this.track.object3D.add(this.fill);

    this.thumb = new Container(this.track.object3D, {
      width: this.thumbDiameter,
      height: this.thumbDiameter,
      backgroundColor: `#${this.thumbColor.getHexString()}`,
      borderRadius: this.thumbDiameter / 2,
      // Dragged on every pointermove — sharing the static batch would force its entire shared
      // matrices/colors texture to re-upload on every one of those frames for no benefit (see
      // Container's internal `batched: false` path).
      batched: false,
    } as ContainerParams);
    // The thumb is positioned manually (see `repositionThumb`), never reached by a
    // parent Container's layout walk — its own `render()` is the only thing that
    // ever builds its fill mesh, and its fixed size never changes, so one call
    // here is enough; `repositionThumb` is a pure position write from then on.
    this.thumb.render();

    this.thumbProxy = new Mesh(
      new BoxGeometry(this.thumbDiameter, this.thumbDiameter, THUMB_PROXY_DEPTH),
      new MeshBasicMaterial()
    );
    this.thumbProxy.layers.set(COLLISION_LAYER);
    this.thumb.object3D.add(this.thumbProxy);

    // Covers the whole track (behind the thumb, whose own proxy is checked first — see
    // `hitTest`'s call-site convention in the app's pointerdown handler) so clicking anywhere on
    // the bar jumps the thumb straight there instead of only being draggable once already grabbed.
    this.trackProxy = new Mesh(
      new BoxGeometry(width, height, THUMB_PROXY_DEPTH),
      new MeshBasicMaterial()
    );
    this.trackProxy.layers.set(COLLISION_LAYER);
    this.track.object3D.add(this.trackProxy);

    if (!this.isEnabled) this.repaintThumb(); // starts disabled — paint disabledColor immediately, not the resting thumb color
  }

  /** The slider's current value, clamped to `[min, max]`. */
  get value(): number {
    return this.currentValue;
  }

  /** Programmatic set — the same paint-only write path a drag uses. Never fires `onChange`, which is reserved for real user interaction. */
  set value(next: number) {
    this.currentValue = clamp(next, this.min, this.max);
    this.repositionThumb();
  }

  /** The callbacks this slider was constructed with — exposed for the interaction system. */
  get eventCallbacks(): SliderCallbacks {
    return this.callbacks;
  }

  /** Raycasts the thumb's collision proxy — never its real render geometry. Note this is a pure geometry query, unaffected by `enabled`; interaction is actually blocked in `setHovered`/`onPressStart`, not here. */
  hitTest(raycaster: Raycaster): boolean {
    return raycaster.intersectObject(this.thumbProxy, false).length > 0;
  }

  /** Raycasts the full track's collision proxy — used to detect a click on the bar itself, away from the thumb (see `startTrackDrag`). */
  hitTestTrack(raycaster: Raycaster): boolean {
    return raycaster.intersectObject(this.trackProxy, false).length > 0;
  }

  /** Whether this slider currently responds to hover/drag interaction. */
  get enabled(): boolean {
    return this.isEnabled;
  }

  /** Enables/disables interaction; a no-op if unchanged. While disabled, the thumb repaints to `disabledColor` and stays there — `setHovered`/`onPressStart` both become no-ops for repaint/drag purposes until re-enabled. */
  setEnabled(enabled: boolean): void {
    if (enabled === this.isEnabled) return;
    this.isEnabled = enabled;
    if (!enabled && this.dragging)
      this.onPressCancel(); // a held drag must not outlive being disabled
    else this.repaintThumb();
  }

  /**
   * Updates hover state; a no-op if unchanged. Always tracks the real hover
   * state (even while disabled, so it's already correct the moment
   * `setEnabled(true)` re-enables the slider), but only repaints while
   * enabled — while disabled, the thumb already shows `disabledColor`
   * regardless, so there's nothing to repaint.
   */
  setHovered(hovered: boolean): void {
    if (hovered === this.hovered) return;
    this.hovered = hovered;
    if (!this.isEnabled) return;
    // While dragging, the thumb already shows the press color — don't let a stray hover
    // update overwrite it with the hover color mid-drag.
    if (!this.dragging) this.repaintThumb();
  }

  /** Begins a drag: repaints the thumb to its press color. Call `onDragTo` on every subsequent pointer move while dragging. A no-op while disabled — a drag can't begin at all. */
  onPressStart(): void {
    if (!this.isEnabled) return;
    this.dragging = true;
    this.thumb.setFillColor(this.thumbPressColor);
  }

  /**
   * While dragging, moves the thumb to track `raycaster`'s ray — a no-op if not currently
   * dragging (see `moveThumbToRay` for the actual ray-to-fraction math).
   */
  onDragTo(raycaster: Raycaster): void {
    if (!this.dragging) return;
    this.moveThumbToRay(raycaster);
  }

  /**
   * Handles a click on the track itself, away from the thumb (see `hitTestTrack`): jumps the
   * thumb straight to that point and begins a drag from there, so continuing to move the pointer
   * without releasing keeps adjusting the value — one click both sets and grabs, rather than
   * requiring a first click to jump and a second to then drag. A no-op while disabled — matches
   * `onPressStart`, which this delegates to for the actual drag-state guard.
   */
  startTrackDrag(raycaster: Raycaster): void {
    if (!this.isEnabled) return;
    this.onPressStart();
    try {
      this.moveThumbToRay(raycaster);
    } catch (error) {
      // A throwing onChange must not leave the drag held, or every later press would be refused;
      // the value already applied stays.
      this.onPressEnd();
      throw error;
    }
  }

  /**
   * Moves the thumb to wherever `raycaster`'s ray crosses the track's own plane, clamped to the
   * track's local X axis — a no-op if the ray doesn't hit the track's plane at all (a ray
   * parallel to it, in principle).
   */
  private moveThumbToRay(raycaster: Raycaster): void {
    this.dragNormal
      .set(0, 0, 1)
      .applyQuaternion(this.track.object3D.getWorldQuaternion(this.dragQuaternion));
    this.track.object3D.getWorldPosition(this.dragOrigin);
    this.dragPlane.setFromNormalAndCoplanarPoint(this.dragNormal, this.dragOrigin);
    if (!raycaster.ray.intersectPlane(this.dragPlane, this.dragPoint)) return;

    const local = this.track.object3D.worldToLocal(this.dragPoint);
    const usable = Math.max(this.trackWidth - this.thumbDiameter, 1e-6);
    const localStart = -this.trackWidth / 2 + this.thumbDiameter / 2;
    const fraction = clamp((local.x - localStart) / usable, 0, 1);
    this.setValueFromFraction(fraction);
  }

  /** Ends a drag: repaints the thumb back to its resting (or hovered) color. */
  onPressEnd(): void {
    this.dragging = false;
    this.pressHandle = null;
    this.repaintThumb();
  }

  /** Frees everything this slider owns: track, fill cap, fill mesh, thumb (batched slots included) and both hit-test proxies. A drag still held when this runs stops tracking. */
  override destroy(): void {
    if (this.isDestroyed) return;
    this.dragging = false;
    this.pressHandle = null;
    disposeProxy(this.thumbProxy);
    disposeProxy(this.trackProxy);
    this.fill.geometry.dispose();
    (this.fill.material as MeshBasicMaterial).dispose();
    this.fill.removeFromParent();
    // Thumb and fill cap are built directly (not via `track.add*`), so the track's own destroy
    // would not reach them.
    this.thumb.destroy();
    this.fillCap.destroy();
    this.track.destroy();
    super.destroy();
  }

  /** Abandons a drag: the thumb stays where it last tracked and returns to its resting color. */
  onPressCancel(): void {
    this.onPressEnd();
  }

  /** `Interactive.updateHover` — see that interface's own doc comment. */
  updateHover(raycasters: readonly Raycaster[]): void {
    this.setHovered(raycasters.some(raycaster => this.hitTest(raycaster)));
  }

  /**
   * `Interactive.tryPress` — see that interface's own doc comment. Checks the thumb before the
   * track (see `hitTestTrack`'s own doc comment: a click on the track itself both jumps the thumb
   * and begins a drag from there) — this is the one widget where a single press can land on
   * either of two distinct sub-zones with different behavior, resolved entirely inside this
   * method so `pickAndPress` never needs to know `Slider` has more than one pressable zone.
   */
  tryPress(raycaster: Raycaster): PressHandle | null {
    if (this.dragging) return null; // one drag state cannot serve two pointers
    if (this.hitTest(raycaster)) {
      this.onPressStart();
    } else if (this.hitTestTrack(raycaster)) {
      this.startTrackDrag(raycaster);
    } else {
      return null;
    }
    if (!this.dragging) return null; // disabled: nothing was acquired, so there is nothing to hand out
    const handle = createPressHandle(
      {
        onDragTo: rc => this.onDragTo(rc),
        onPressEnd: () => this.onPressEnd(),
        onPressCancel: () => this.onPressCancel(),
      },
      candidate => candidate === this.pressHandle
    );
    this.pressHandle = handle;
    return handle;
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. Delegates to the internal track `Container`'s own layout node — the thumb is positioned manually, not via layout (see class doc comment).

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const node = this.track.toLayoutNode(layoutNodeOf);
    layoutNodeOf.set(this, node);
    return node;
  }

  /**

   * `Node.applyOwnLayout` — see that method's own doc comment. Delegates to the internal track `Container`, then records the resolved track width the thumb positions itself against.

   *

   * @internal

   */
  override applyOwnLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    this.track.applyOwnLayout(layoutNodeOf, rects);
    const rect = rects.get(layoutNodeOf.get(this)!)!;
    this.trackWidth = rect.width;
    this.trackProxy.geometry.dispose();
    this.trackProxy.geometry = new BoxGeometry(rect.width, rect.height, THUMB_PROXY_DEPTH);

    // fillCap is pinned to the track's own left edge, and fill's own local origin (its left edge,
    // see the constructor's own doc comment) to fillCap's center — both fixed points that only
    // ever move on a real resize (this method), never on a per-value change (repositionThumb only
    // ever touches fill's own scale.x from here on).
    const capX = -this.trackWidth / 2 + this.fillCapRadius;
    this.fillCap.object3D.position.set(capX, 0, FILL_CAP_Z_STEP);
    this.fillCap.refreshBatchTransforms();
    this.fill.position.set(capX, 0, FILL_Z_STEP);

    this.repositionThumb();
  }

  /**
   * The thumb is deliberately never a real child of `track` (see this
   * class's own doc comment), so `track.refreshBatchTransforms()` alone
   * would never reach it — resync it, and `fillCap` (also never a real
   * child of `track`), explicitly.
   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    this.track.refreshBatchTransforms(matrixWorldFresh);
    this.thumb.refreshBatchTransforms(matrixWorldFresh);
    this.fillCap.refreshBatchTransforms(matrixWorldFresh);
  }

  /** Maps a `[0, 1]` drag fraction to a stepped value and, only if it actually changed, repositions the thumb and fires `onChange`. */
  private setValueFromFraction(fraction: number): void {
    const raw = this.min + fraction * (this.max - this.min);
    const stepped = Math.round(raw / this.step) * this.step;
    const next = clamp(stepped, this.min, this.max);
    if (next === this.currentValue) return;
    this.currentValue = next;
    this.repositionThumb();
    this.callbacks.onChange?.(this.currentValue);
  }

  /** Places the thumb along the track's local X axis to match `currentValue`, clamped so it never runs off either end of the track. */
  private repositionThumb(): void {
    const fraction = (this.currentValue - this.min) / (this.max - this.min);
    const usable = Math.max(this.trackWidth - this.thumbDiameter, 0);
    const x = -this.trackWidth / 2 + this.thumbDiameter / 2 + fraction * usable;
    this.thumb.object3D.position.set(x, 0, THUMB_Z_STEP);
    // A manual position write outside of layout/drag/billboard — those call sites already resync
    // batch transforms themselves (see Node.refreshBatchTransforms' own doc comment), this one
    // doesn't, so it must trigger its own resync.
    this.thumb.refreshBatchTransforms();

    // The fill spans from the track's own left edge to the thumb's current CENTER (not its left
    // edge) — so even at the minimum value, the fill peeks out from under the thumb by half its
    // diameter, rather than disappearing to zero width, matching the reference SVG's own look.
    // `fillCap` (a static round dot, positioned once in applyOwnLayout, never touched here) already
    // covers the leftmost `capRadius` of that span — `fill`'s own scale only needs to cover the
    // remainder, since it's positioned (also in applyOwnLayout) to start exactly at `fillCap`'s own
    // center.
    const totalFillWidth = x + this.trackWidth / 2;
    this.fill.scale.x = Math.max(totalFillWidth - this.fillCapRadius, 0);
  }

  /** Repaints the thumb to match current disabled/hover state (never called while dragging, which always shows the press color — disabled always wins over hover). */
  private repaintThumb(): void {
    const color = !this.isEnabled
      ? this.disabledColor
      : this.hovered
        ? this.thumbHoverColor
        : this.thumbColor;
    this.thumb.setFillColor(color);
  }
}
