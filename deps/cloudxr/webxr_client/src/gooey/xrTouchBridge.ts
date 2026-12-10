/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { type Mesh, type Object3D, type Raycaster, Vector3 } from 'three';

import { COLLISION_LAYER } from '../../gooeyxr/src/index';

/**
 * Lets the XR pointer stack (@react-three/xr) see the control panel, which hit-tests on its own.
 *
 * The XR stack only considers scene objects that have pointer listeners. Giving the panel's
 * hit-test proxies a listener makes the controller and hand rays hit them, so the stack draws its
 * reticle on the panel, and lets its fingertip pointer deliver direct touch. Ray selects keep going
 * through the panel's own `selectstart`/`selectend` path; this bridge acts on touch pointers only and
 * turns each one into a Gooey press on its own slot, aimed through the contact point.
 */

/** Pointer-event fields the bridge reads; the XR stack's event class has more. */
interface XRPointerEvent {
  pointerId: number;
  pointerType: string;
  object: Object3D;
  pointerPosition: Vector3;
  pointOnFace?: Vector3;
  point: Vector3;
  normal?: Vector3;
  face?: { normal: Vector3 } | null;
}

type PointerHandler = (event: XRPointerEvent) => void;

/** Object3D properties the pointer-events library reads, which three's typings do not declare. */
interface PointerTarget {
  pointerEventsType?: { allow: string | string[] } | { deny: string | string[] } | 'all';
  addEventListener(type: string, listener: PointerHandler): void;
  removeEventListener(type: string, listener: PointerHandler): void;
}

/** What the bridge needs from the panel's input. */
export interface TouchPressTarget {
  pressController(index: number): void;
  releaseController(index: number): void;
  cancelController(index: number): void;
}

export interface XRTouchBridgeOptions {
  /** The panel root whose hit-test proxies become pointer targets. */
  root: Object3D;
  /** The panel's input; resolved at event time because it is created after the bridge's owner. */
  getInput: () => TouchPressTarget | null;
  /** Gooey pointer index of this bridge's first slot (after the controllers). */
  firstIndex: number;
  /** How many fingertips can be tracked at once. */
  slotCount: number;
}

export interface XRTouchBridge {
  /** Gives any new hit-test proxy its listeners; call each frame before the XR pointer pass reads them. */
  sync(): void;
  /** Aims `raycaster` through slot `index`'s contact (a Gooey pointer index); false when it has none. */
  aim(index: number, raycaster: Raycaster): boolean;
  /** Abandons every touch press and forgets every fingertip: session boundaries and teardown. */
  reset(): void;
  /** Resets, then removes every listener the bridge added. */
  dispose(): void;
}

/** How far in front of the contact the aiming ray starts, in metres; clear of any proxy's thickness. */
const RAY_START_OFFSET_M = 0.1;
const FACE_FALLBACK_NORMAL = new Vector3(0, 0, 1);

interface Slot {
  pointerId: number | null;
  valid: boolean;
  pressed: boolean;
  origin: Vector3;
  direction: Vector3;
}

export function createXRTouchBridge(options: XRTouchBridgeOptions): XRTouchBridge {
  const { root, getInput, firstIndex, slotCount } = options;
  const slots: Slot[] = Array.from({ length: slotCount }, () => ({
    pointerId: null,
    valid: false,
    pressed: false,
    origin: new Vector3(),
    direction: new Vector3(),
  }));
  const attached = new Set<Object3D>();
  const seen = new Set<Object3D>();
  const normal = new Vector3();
  const toFingertip = new Vector3();
  let disposed = false;

  const slotFor = (pointerId: number, create: boolean): Slot | null => {
    let free: Slot | null = null;
    for (const slot of slots) {
      if (slot.pointerId === pointerId) return slot;
      if (free === null && slot.pointerId === null) free = slot;
    }
    if (!create || free === null) return null;
    free.pointerId = pointerId;
    return free;
  };
  const indexOf = (slot: Slot): number => firstIndex + slots.indexOf(slot);

  /** Aims the slot through the contact point, along the face's normal toward the fingertip. */
  const aimThroughContact = (slot: Slot, event: XRPointerEvent): void => {
    const contact = event.pointOnFace ?? event.point;
    normal.copy(event.face?.normal ?? event.normal ?? FACE_FALLBACK_NORMAL);
    normal.transformDirection(event.object.matrixWorld);
    // The normal must face the finger, whichever side the proxy's face points to.
    if (normal.dot(toFingertip.copy(event.pointerPosition).sub(contact)) < 0) normal.negate();
    slot.origin.copy(contact).addScaledVector(normal, RAY_START_OFFSET_M);
    slot.direction.copy(normal).negate();
    slot.valid = true;
  };

  const free = (slot: Slot): void => {
    if (slot.pressed) getInput()?.cancelController(indexOf(slot));
    slot.pressed = false;
    slot.valid = false;
    slot.pointerId = null;
  };

  const onMove: PointerHandler = event => {
    if (disposed || event.pointerType !== 'touch') return;
    const slot = slotFor(event.pointerId, true);
    if (slot) aimThroughContact(slot, event);
  };
  const onDown: PointerHandler = event => {
    if (disposed || event.pointerType !== 'touch') return;
    const slot = slotFor(event.pointerId, true);
    if (!slot || slot.pressed) return;
    aimThroughContact(slot, event);
    slot.pressed = true;
    getInput()?.pressController(indexOf(slot));
  };
  const onUp: PointerHandler = event => {
    if (disposed || event.pointerType !== 'touch') return;
    const slot = slotFor(event.pointerId, false);
    if (!slot || !slot.pressed) return;
    aimThroughContact(slot, event); // the withdrawal position decides whether it still counts
    slot.pressed = false;
    getInput()?.releaseController(indexOf(slot));
  };
  const onLeave: PointerHandler = event => {
    if (event.pointerType !== 'touch') return;
    const slot = slotFor(event.pointerId, false);
    if (slot) free(slot);
  };

  const listeners: [string, PointerHandler][] = [
    ['pointermove', onMove],
    ['pointerdown', onDown],
    ['pointerup', onUp],
    ['pointerleave', onLeave],
    ['pointercancel', onLeave],
  ];

  const attach = (mesh: Object3D): void => {
    const target = mesh as unknown as PointerTarget;
    // Grab pointers would otherwise hit the panel and take the controller's hit from a button.
    target.pointerEventsType = { deny: 'grab' };
    for (const [type, handler] of listeners) target.addEventListener(type, handler);
    attached.add(mesh);
  };
  const detach = (mesh: Object3D): void => {
    const target = mesh as unknown as PointerTarget;
    for (const [type, handler] of listeners) target.removeEventListener(type, handler);
    attached.delete(mesh);
  };

  const visit = (object: Object3D): void => {
    if ((object as Mesh).isMesh && object.layers.isEnabled(COLLISION_LAYER)) {
      seen.add(object);
      if (!attached.has(object)) attach(object);
    }
    for (const child of object.children) visit(child);
  };

  const bridge: XRTouchBridge = {
    sync(): void {
      if (disposed) return;
      seen.clear();
      visit(root);
      // A proxy a widget destroyed is gone from the tree; forget it so it can be collected.
      for (const mesh of attached) if (!seen.has(mesh)) attached.delete(mesh);
    },
    aim(index: number, raycaster: Raycaster): boolean {
      const slot = slots[index - firstIndex];
      if (disposed || !slot || !slot.valid) return false;
      raycaster.set(slot.origin, slot.direction);
      return true;
    },
    reset(): void {
      for (const slot of slots) free(slot);
    },
    dispose(): void {
      if (disposed) return;
      bridge.reset();
      disposed = true;
      for (const mesh of [...attached]) detach(mesh);
    },
  };
  return bridge;
}
