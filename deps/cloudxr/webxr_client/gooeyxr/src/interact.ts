/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Mesh, MeshBasicMaterial, Raycaster } from 'three';

import type { Node } from './Node.js';

/**
 * The `THREE.Layers` channel GooeyXR's own hit-testing proxies live on —
 * never the layer a camera renders by default (0). A proxy stays `visible`
 * (required for `Raycaster` to consider it at all) but is removed from
 * layer 0 and placed on this one instead, so it's invisible to any camera
 * that never explicitly enables it, while still raycastable by any
 * `Raycaster` that does (`raycaster.layers.enable(COLLISION_LAYER)`).
 *
 * Deliberately not 1 or 2: three.js's `WebXRManager` hardcodes those two
 * layers as its own per-eye stereo channels during any WebXR session
 * (`cameraXR.layers.mask = camera.layers.mask | 0b110`, then clears layer 2
 * from the left eye's camera and layer 1 from the right eye's — see its own
 * `// enable eye layers (1 = left, 2 = right)` comment) — every collision
 * proxy in the library would otherwise become visible, as a flat white
 * box, in whichever eye that layer isn't excluded from, the instant a real
 * XR session starts. Confirmed on-device: this is exactly what was
 * happening before this was changed.
 *
 * @category Interaction
 */
export const COLLISION_LAYER = 4;

/**
 * Frees a hit-test proxy's geometry and material; widgets call it for each proxy they own when
 * destroyed. Internal: not re-exported from the package entry point.
 *
 * @internal
 */
export function disposeProxy(proxy: Mesh): void {
  proxy.geometry.dispose();
  (proxy.material as MeshBasicMaterial).dispose();
  proxy.removeFromParent();
}

/**
 * Wraps a widget's press handle so every call is ignored unless `isCurrent` still says this handle
 * owns the widget's press. A handle left over from an abandoned press (the widget was disabled,
 * destroyed or re-pressed meanwhile) can then never end or cancel a newer owner's press.
 *
 * @internal
 */
export function createPressHandle(
  parts: PressHandle,
  isCurrent: (handle: PressHandle) => boolean
): PressHandle {
  const handle: PressHandle = {
    onPressEnd: confirmed => {
      if (isCurrent(handle)) parts.onPressEnd(confirmed);
    },
    onPressCancel: () => {
      if (isCurrent(handle)) parts.onPressCancel();
    },
  };
  if (parts.onDragTo) {
    handle.onDragTo = raycaster => {
      if (isCurrent(handle)) parts.onDragTo!(raycaster);
    };
  }
  if (parts.stillOver) handle.stillOver = raycaster => parts.stillOver!(raycaster);
  return handle;
}

/**
 * What continuing/ending a press does, for whichever widget (or widget
 * sub-zone — e.g. a `Slider`'s thumb vs. its track, a `Container`'s own
 * drag handle) claimed it via `Interactive.tryPress`. `onDragTo` is
 * optional: a plain click target (`Button`, `Checkbox`, a `Select` row)
 * has nothing to do while the pointer keeps moving during the same press,
 * only `Slider`/`Container.handle` (drag-capable) provide it.
 *
 * @category Interaction
 */
export interface PressHandle {
  /** Called on every pointer move while the press is held, with the pointer's current ray. */
  onDragTo?(raycaster: Raycaster): void;
  /**
   * Called once when the press is released. `confirmed` is true only when the releasing pointer's own
   * fresh ray was checked with `stillOver` and is still on the pressed target, which makes the
   * release authoritative for activation; otherwise the widget falls back to its own (shared) hover.
   */
  onPressEnd(confirmed?: boolean): void;
  /**
   * Called instead of `onPressEnd` when the press is abandoned (pointer cancelled, lost, or the
   * session ended): the widget returns to rest and never activates. Required so an abandoned press
   * can never fall back to `onPressEnd` and activate the control.
   */
  onPressCancel(): void;
  /**
   * Whether `raycaster` (the releasing pointer's own, freshly aimed ray) is still over the target
   * this press began on. A release over anything else is a cancellation, so one pointer's
   * activation never depends on what *another* pointer is hovering. Omit for drag-style handles
   * that always complete.
   */
  stillOver?(raycaster: Raycaster): boolean;
}

/**
 * A node kind that participates in pointer interaction — implemented by
 * `Button`, `Checkbox`, `Select`, `Slider`, and `Container` (for its own
 * drag handle only; a handle-less `Container` still implements this, but
 * every call is a safe no-op — see `Container.hitTestHandle`'s own doc
 * comment). Each widget resolves its own internal detail here (which of
 * possibly several sub-zones — `Slider`'s thumb vs. track, a `Select`'s own
 * rows — a ray actually landed on, and what pressing there should do), so
 * `pickAndPress`/`updateHoverTree` below never need any widget-specific
 * knowledge at all.
 *
 * @category Interaction
 */
export interface Interactive {
  /**
   * Updates this node's own hovered visual state, considering every ray in
   * `raycasters` together — hovered if ANY of them currently hits this
   * node, not just the most recently checked one. Independent of any other
   * node's hover state (unlike `tryPress`, this is never "topmost wins";
   * every Interactive node in a tree gets its own check).
   *
   * Takes a list, not one `Raycaster`, because hover must reflect every
   * concurrently active pointer (the mouse, and up to two XR controllers)
   * at once: committing hover from one pointer's ray at a time — as an
   * earlier version of this method did — meant whichever pointer was
   * checked *last* silently overwrote every other pointer's own hover
   * result on every shared widget, each and every call. With two XR
   * controllers polled in a fixed loop every frame, that meant the
   * first-polled controller could never register as hovered (and
   * therefore, per `Button.onPressEnd`'s own hover-gated click contract,
   * could never actually click anything) for as long as the
   * second-polled controller kept being aimed anywhere else — which is
   * the ordinary case any time both controllers are tracked. Confirmed via
   * a regression test in tests/attachInteraction.test.ts before this was
   * fixed.
   */
  updateHover(raycasters: readonly Raycaster[]): void;
  /** If `raycaster` hits one of this node's own pressable zones, begins a press/drag there and returns a handle for continuing/ending it. Returns `null` otherwise. */
  tryPress(raycaster: Raycaster): PressHandle | null;
}

/** Duck-types whether `node` implements `Interactive` (`updateHover`/`tryPress` both present), since not every node kind does. */
function isInteractive(node: Node): node is Node & Interactive {
  const candidate = node as Partial<Interactive>;
  return typeof candidate.updateHover === 'function' && typeof candidate.tryPress === 'function';
}

/** `Container.childNodes`, duck-typed rather than imported directly — `Container` already imports from this module (`COLLISION_LAYER`), so importing `Container` back here would be circular. Every other node kind has no children of its own to recurse into. */
function childrenOf(node: Node): readonly Node[] {
  const candidate = node as Partial<{ childNodes: readonly Node[] }>;
  return candidate.childNodes ?? [];
}

/**
 * Updates hover state for every `Interactive` node in `root`'s subtree,
 * jointly considering every ray in `raycasters` at once (see
 * `Interactive.updateHover`'s own doc comment for why a single raycaster
 * isn't enough once more than one pointer can be active concurrently).
 * Accepts a single `Raycaster` too, for the common single-pointer case —
 * normalized to a one-element list internally, with identical behavior to
 * passing `[raycaster]` directly. Walk order doesn't matter here (unlike
 * `pickAndPress`) since every node's own hover check is unaffected by any
 * other's.
 *
 * @category Interaction
 */
export function updateHoverTree(root: Node, raycasters: Raycaster | readonly Raycaster[]): void {
  const list = Array.isArray(raycasters) ? raycasters : [raycasters as Raycaster];
  for (const child of childrenOf(root)) updateHoverTree(child, list);
  if (isInteractive(root)) root.updateHover(list);
}

/**
 * Finds and begins a press against the first `Interactive` node in `root`'s
 * subtree that claims `raycaster`, descendants before `root`'s own — so an
 * inner widget (a button, a slider thumb) always takes priority over an
 * outer `Container`'s own drag handle, the same "most specific target
 * first" priority order this library's interaction always had, now an
 * emergent property of post-order traversal instead of a hand-maintained
 * widget list. Returns `null` if nothing in the subtree claims it.
 *
 * @category Interaction
 */
export function pickAndPress(root: Node, raycaster: Raycaster): PressHandle | null {
  for (const child of childrenOf(root)) {
    const handle = pickAndPress(child, raycaster);
    if (handle) return handle;
  }
  return isInteractive(root) ? root.tryPress(raycaster) : null;
}

/**
 * One pointer's full interaction state against every `Interactive` node in
 * `root`'s subtree — press/select and whatever drag that press started.
 * Shared by the desktop mouse pointer and each XR controller (see
 * `attachInteraction`): only how each one's own `Raycaster` gets aimed each
 * frame differs; the dispatch logic itself is identical and lives here, not
 * duplicated per input kind or per consuming app.
 *
 * Deliberately owns *only* press/drag/release, not hover: hover has to be
 * computed jointly across every concurrently active pointer (see
 * `Interactive.updateHover`'s own doc comment for why one pointer's hover
 * pass can't just overwrite another's), so it isn't a per-`PointerInteraction`
 * concern — `hover()` below is a convenience for the common single-pointer
 * case only; a caller juggling more than one concurrent pointer (like
 * `attachInteraction`) calls `updateHoverTree` directly with every active
 * pointer's current ray together, and each pointer's own `continueDrag`
 * individually.
 *
 * @category Interaction
 */
export class PointerInteraction {
  private activePress: PressHandle | null = null;
  /** True from the start of `press()` until its handle is installed or cancelled, including while the previous press is being retired. */
  private acquiring = false;
  /** Set by an explicit `cancel()` during `press()`: the pending press must end cancelled, not be installed. */
  private cancelledWhileAcquiring = false;

  constructor(private readonly root: Node) {}

  /**
   * Single-pointer convenience: re-evaluates hover state for every widget
   * against `raycaster`'s current ray alone, and continues any in-progress
   * drag. Correct only when this is the *one and only* pointer ever active
   * against `root` — for more than one concurrent pointer, use
   * `updateHoverTree(root, allCurrentRaycasters)` plus each pointer's own
   * `continueDrag` instead (see this class's own doc comment).
   */
  hover(raycaster: Raycaster): void {
    updateHoverTree(this.root, raycaster);
    this.activePress?.onDragTo?.(raycaster);
  }

  /** Continues this pointer's own in-progress drag (if any) against `raycaster`'s current ray, without touching any widget's hover state — for a caller doing its own combined multi-pointer hover pass instead (see this class's own doc comment). */
  continueDrag(raycaster: Raycaster): void {
    this.activePress?.onDragTo?.(raycaster);
  }

  /** Begins a press/select against whichever widget `raycaster` currently hits, if any. A press still held by this pointer is cancelled first, never silently overwritten. */
  press(raycaster: Raycaster): void {
    // A press started from inside a callback of this very press (a widget's press-start, or the
    // previous press's end) would acquire a handle the outer call then overwrites, leaving that
    // widget held with nothing able to release it. Reject it before it touches any state.
    if (this.acquiring) return;
    this.acquiring = true;
    this.cancelledWhileAcquiring = false;
    try {
      // Retire the previous press directly (not through cancel()) so the normal replacement is not
      // mistaken for an explicit app cancel; an app cancel() from its callback still sets the flag.
      const previous = this.activePress;
      this.activePress = null;
      if (previous) this.endCancelled(previous);
      const handle = pickAndPress(this.root, raycaster);
      // A callback that cancelled this pointer while the new press was being acquired saw no active
      // press to cancel, so end the new handle here instead of installing it (a release would click).
      if (this.cancelledWhileAcquiring) handle?.onPressCancel();
      else this.activePress = handle;
    } finally {
      this.acquiring = false;
      this.cancelledWhileAcquiring = false;
    }
  }

  /**
   * Ends whatever this pointer had pressed/was dragging, if anything. Pass the pointer's own
   * freshly aimed `raycaster` so a release that is no longer over the pressed target cancels
   * instead of activating; without it the widget's own (shared-hover) check decides.
   */
  release(raycaster?: Raycaster): void {
    const press = this.activePress;
    this.activePress = null;
    if (!press) return;
    if (!raycaster) {
      press.onPressEnd();
    } else if (press.stillOver && !press.stillOver(raycaster)) {
      this.endCancelled(press);
    } else {
      // The release position is a last drag sample (a move that only happens at release counts),
      // and a checked release is authoritative for activation.
      try {
        press.onDragTo?.(raycaster);
      } catch (error) {
        // A throwing last sample must still release the widget's drag state before it propagates.
        this.endCancelled(press);
        throw error;
      }
      press.onPressEnd(press.stillOver !== undefined);
    }
  }

  /** Abandons whatever this pointer had pressed/was dragging without activating it; a no-op when idle. */
  cancel(): void {
    if (this.acquiring) this.cancelledWhileAcquiring = true; // see press(): nothing is installed yet
    const press = this.activePress;
    this.activePress = null;
    if (press) this.endCancelled(press);
  }

  /** Ends `press` as a cancellation: the widget returns to rest and never activates. */
  private endCancelled(press: PressHandle): void {
    press.onPressCancel();
  }
}
