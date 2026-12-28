/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Raycaster, Vector2, type Camera } from 'three';

import type { Container } from './Container.js';
import { COLLISION_LAYER, PointerInteraction, updateHoverTree } from './interact.js';

/**
 * An element's rectangle in client (CSS pixel) coordinates.
 *
 * @category Interaction
 */
export interface ClientRectangle {
  /** Left edge. */
  left: number;
  /** Top edge. */
  top: number;
  /** Width. */
  width: number;
  /** Height. */
  height: number;
}

/** The pointer events `createGooeyInput` listens for on the canvas; a DOM `HTMLElement` satisfies this.  *
 * @category Interaction
 */
export interface PointerEventTarget {
  /** The element's rectangle in client coordinates, used to turn a pointer position into a ray. */
  getBoundingClientRect(): ClientRectangle;
  /** Subscribes to pointer movement, press and leaving the element. */
  addEventListener(
    type: 'pointermove' | 'pointerdown' | 'pointerleave',
    fn: (event: PointerEvent) => void
  ): void;
  /** Removes a listener added with `addEventListener`. */
  removeEventListener(
    type: 'pointermove' | 'pointerdown' | 'pointerleave',
    fn: (event: PointerEvent) => void
  ): void;
}

/** Where release and loss of focus are heard: the window, so letting go off the canvas still ends the press.  *
 * @category Interaction
 */
export interface ReleaseTarget {
  /** Subscribes to a pointer release or cancellation anywhere in the window. */
  addEventListener(type: 'pointerup' | 'pointercancel', fn: (event: PointerEvent) => void): void;
  /** Subscribes to the window losing focus, which abandons a held press. */
  addEventListener(type: 'blur', fn: () => void): void;
  /** Removes a pointer release or cancellation listener. */
  removeEventListener(type: 'pointerup' | 'pointercancel', fn: (event: PointerEvent) => void): void;
  /** Removes a blur listener. */
  removeEventListener(type: 'blur', fn: () => void): void;
}

/** What the host that owns the XR stack supplies; Gooey needs rays and press/release, nothing else.  *
 * @category Interaction
 */
export interface GooeyInputOptions {
  /** The camera the mouse ray is cast through and billboards face. */
  camera: Camera;
  /** The element the mouse acts on. */
  canvas: PointerEventTarget;
  /** Where pointer release and window blur are heard. */
  releaseTarget: ReleaseTarget;
  /** How many XR pointers (controllers or hands) can be active; their indices are `0..count - 1`. */
  controllerCount: number;
  /** Whether an XR session is presenting; the mouse is ignored while it is. */
  isPresenting: () => boolean;
  /**
   * Aims `raycaster` along XR pointer `index`'s current ray in world space, and returns `false` when
   * that pointer has no valid pose right now (so a stale ray cannot hover or press anything, and a
   * press it held is abandoned).
   */
  aimController: (index: number, raycaster: Raycaster) => boolean;
}

/** The handle for one panel's input. After `dispose()` every method is a harmless no-op.  *
 * @category Interaction
 */
export interface GooeyInput {
  /** Call once per frame, from the host's loop, after panel ancestors' matrices are current and before rendering. Pass the frame's `deltaSeconds` so a `billboard: 'yaw'` root eases at a frame-rate-independent speed; this one call also applies the billboard, so the host must not call `Container.updateBillboards` itself. */
  update(deltaSeconds?: number): void;
  /** XR pointer `index` pressed (the host's `selectstart`); ignored outside a session or without a pose. */
  pressController(index: number): void;
  /** XR pointer `index` released (the host's `selectend`); activates only if its own ray is still on what it pressed. */
  releaseController(index: number): void;
  /**
   * Whether XR pointer `index`'s current ray is over one of this panel's hit-test proxies (a button,
   * a drag-handle strip, ...), so a host with another select consumer can decide a winner before
   * forwarding `pressController`. False when the pointer has no pose. Disabled widgets still count:
   * they are Gooey's to swallow the select. An event-time query that allocates; never call per frame.
   */
  isControllerOverPanel(index: number): boolean;
  /** Abandons pointer `index`'s press without activating it: call when its input source is removed, replaced or loses tracking. */
  cancelController(index: number): void;
  /** Abandons every press (mouse and controllers) without activating anything: call when a session starts or ends. */
  cancelAll(): void;
  /** Cancels every press, clears hover and removes every listener. */
  dispose(): void;
}

/**
 * Routes a host's mouse and XR rays into Gooey's own hover, press and drag dispatch
 * (`updateHoverTree` and `PointerInteraction`) for one panel root. Unlike `attachInteraction` it
 * adds no controller models, ray lines or XR event listeners, so it can sit beside an app that
 * already owns the XR stack: the host forwards select start/end and source loss, and says where each
 * ray points.
 *
 * Rules: a press activates only on a release whose own ray is still over the pressed target; every
 * other ending (cancel, blur, leaving the canvas, lost tracking, session change, a different
 * pointer's release) abandons it without activating. One desktop pointer is tracked by `pointerId`.
 *
 * The bridge itself keeps its raycasters and active list for the panel's lifetime. Gooey's dispatch
 * underneath (traversal, ray intersection) still allocates small temporaries; that is unmeasured.
 *
 * @category Interaction
 */
export function createGooeyInput(root: Container, options: GooeyInputOptions): GooeyInput {
  const { camera, canvas, releaseTarget, controllerCount, isPresenting, aimController } = options;

  /** Makes one pointer: its own ray (hit-test proxies only) and its own press/drag state. */
  const makePointer = (): { ray: Raycaster; pointer: PointerInteraction } => {
    const ray = new Raycaster();
    ray.layers.enable(COLLISION_LAYER);
    return { ray, pointer: new PointerInteraction(root) };
  };

  // Only the hit-test proxies, never the real render geometry the default layer holds.
  const probe = new Raycaster();
  probe.layers.set(COLLISION_LAYER);
  const mouse = makePointer();
  const controllers = Array.from({ length: controllerCount }, makePointer);
  const ndc = new Vector2();
  // Rebuilt in place each pass: hover must consider every active ray together, and an untracked
  // controller's old ray must not take part.
  const active: Raycaster[] = [];
  let mouseOver = false;
  let mousePointerId: number | null = null; // the one desktop pointer holding a press
  let wasPresenting = false;
  let disposed = false;

  /** Casts the mouse ray through `event`'s position within the canvas. */
  const aimMouse = (event: PointerEvent): void => {
    const rect = canvas.getBoundingClientRect();
    ndc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    mouse.ray.setFromCamera(ndc, camera);
  };

  /**
   * Recomputes hover across the mouse (outside XR) and every tracked controller. A controller that
   * has lost its pose has its press abandoned here: a later release must not activate it.
   */
  const refreshHover = (): void => {
    active.length = 0;
    const presenting = isPresenting();
    if (!presenting && mouseOver) active.push(mouse.ray);
    if (presenting) {
      for (let i = 0; i < controllers.length; i++) {
        const c = controllers[i]!;
        if (aimController(i, c.ray)) {
          c.pointer.continueDrag(c.ray);
          active.push(c.ray);
        } else {
          c.pointer.cancel();
        }
      }
    }
    updateHoverTree(root, active);
  };

  /**
   * Notices a session starting or ending and abandons everything held, since anything held belongs
   * to the other owner of input. Called from every entry point, so a select that arrives before the
   * first `update()` (or on a panel mounted while a session is already running) is judged against
   * the session as it is now, not as it was at construction.
   * @returns Whether a session is presenting.
   */
  const syncSession = (): boolean => {
    const presenting = isPresenting();
    if (presenting !== wasPresenting) {
      wasPresenting = presenting;
      cancelAll();
    }
    return presenting;
  };

  /** Abandons the desktop press, if any, without activating it. */
  const cancelMouse = (): void => {
    mousePointerId = null;
    mouse.pointer.cancel();
  };

  /** Abandons every press without clicking, then clears hover so nothing stays highlighted. */
  const cancelAll = (): void => {
    cancelMouse();
    for (const c of controllers) c.pointer.cancel();
    active.length = 0;
    updateHoverTree(root, active);
  };

  const onMove = (event: PointerEvent): void => {
    if (isPresenting()) return;
    // A different pointer (a second touch, a pen) must not steer or hover during another's press.
    if (mousePointerId !== null && event.pointerId !== mousePointerId) return;
    mouseOver = true;
    aimMouse(event);
    mouse.pointer.continueDrag(mouse.ray);
    refreshHover();
  };
  const onDown = (event: PointerEvent): void => {
    if (isPresenting() || event.button !== 0 || mousePointerId !== null) return;
    mouseOver = true;
    aimMouse(event); // aim at the press itself; touch and pen never send a move first
    refreshHover(); // a button only clicks while hovered, so hover must be current at the press
    mouse.pointer.press(mouse.ray);
    mousePointerId = event.pointerId;
  };
  const onLeave = (event: PointerEvent): void => {
    // Another pointer leaving must neither cancel the held press nor clear hover.
    if (mousePointerId !== null && event.pointerId !== mousePointerId) return;
    cancelMouse();
    mouseOver = false;
    refreshHover();
  };
  const onUp = (event: PointerEvent): void => {
    if (event.pointerId !== mousePointerId) return; // someone else's release is not ours
    if (event.button !== 0) return; // only the primary button that pressed may end the press
    mousePointerId = null;
    aimMouse(event); // the release position decides whether it still counts
    mouse.pointer.release(mouse.ray);
  };
  const onPointerCancel = (event: PointerEvent): void => {
    if (event.pointerId === mousePointerId) cancelMouse();
  };

  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointerleave', onLeave);
  releaseTarget.addEventListener('pointerup', onUp);
  releaseTarget.addEventListener('pointercancel', onPointerCancel);
  releaseTarget.addEventListener('blur', cancelMouse);

  return {
    update(deltaSeconds?: number): void {
      if (disposed) return;
      root.updateBillboards(camera, deltaSeconds); // hover and drag raycasts need this frame's transforms
      const presenting = syncSession();
      // Outside XR hover is event-driven; walking the tree every frame would be wasted work.
      if (presenting) refreshHover();
    },
    pressController(index: number): void {
      const c = controllers[index];
      if (disposed || !c) return;
      // Sync before acquiring, so a select before the first update is not cancelled by it.
      if (!syncSession() || !aimController(index, c.ray)) return;
      refreshHover(); // the select can arrive before this frame's update has set hover
      c.pointer.press(c.ray);
    },
    releaseController(index: number): void {
      const c = controllers[index];
      if (disposed || !c) return;
      // No session or no pose at release: the press cannot be confirmed, so it is abandoned.
      if (!syncSession() || !aimController(index, c.ray)) c.pointer.cancel();
      else c.pointer.release(c.ray);
    },
    isControllerOverPanel(index: number): boolean {
      const c = controllers[index];
      if (disposed || !c || !isPresenting() || !aimController(index, c.ray)) return false;
      probe.ray.copy(c.ray.ray);
      return probe.intersectObject(root.object3D, true).length > 0;
    },
    cancelController(index: number): void {
      controllers[index]?.pointer.cancel();
    },
    cancelAll(): void {
      if (!disposed) cancelAll();
    },
    dispose(): void {
      if (disposed) return;
      cancelAll();
      disposed = true;
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointerleave', onLeave);
      releaseTarget.removeEventListener('pointerup', onUp);
      releaseTarget.removeEventListener('pointercancel', onPointerCancel);
      releaseTarget.removeEventListener('blur', cancelMouse);
    },
  };
}
