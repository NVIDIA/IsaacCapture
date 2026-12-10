/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type * as PointerEvents from '@pmndrs/pointer-events';
import * as fs from 'fs';
import * as path from 'path';
import {
  BoxGeometry,
  Mesh,
  MeshBasicMaterial,
  Object3D,
  PerspectiveCamera,
  Raycaster,
  Vector3,
} from 'three';
import * as ts from 'typescript';

import { COLLISION_LAYER } from '../../gooeyxr/src/index';
import { createXRTouchBridge, type XRTouchBridge } from './xrTouchBridge';

// Gooey's index re-exports through '.js' specifiers Jest cannot resolve and pulls in WebGL code, so
// only the layer constant is stubbed; it mirrors gooeyxr/src/interact.ts.
jest.mock('../../gooeyxr/src/index', () => ({ COLLISION_LAYER: 4 }));

// @pmndrs/pointer-events ships ESM only and the project's Jest config does not transform
// node_modules, so load its dist files through a small transpiling CommonJS loader. Its only bare
// import is 'three', which resolves to the same instance the tests use.
const moduleCache = new Map<string, unknown>();
function loadEsm(file: string): Record<string, unknown> {
  const cached = moduleCache.get(file);
  if (cached) return cached as Record<string, unknown>;
  const source = fs.readFileSync(file, 'utf8');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  });
  const module = { exports: {} as Record<string, unknown> };
  moduleCache.set(file, module.exports);
  const localRequire = (spec: string): unknown =>
    spec.startsWith('.') ? loadEsm(path.resolve(path.dirname(file), spec)) : require(spec);
  new Function('exports', 'require', 'module', outputText)(module.exports, localRequire, module);
  return module.exports;
}
const pointerEvents = loadEsm(
  path.join(path.dirname(require.resolve('@pmndrs/pointer-events/package.json')), 'dist/index.js')
) as unknown as typeof PointerEvents;
const { CombinedPointer, createRayPointer, createTouchPointer } = pointerEvents;

const FIRST_INDEX = 2;
const SLOT_COUNT = 4;

function makeProxy(): Mesh {
  const mesh = new Mesh(new BoxGeometry(0.2, 0.2, 0.01), new MeshBasicMaterial());
  mesh.layers.set(COLLISION_LAYER);
  return mesh;
}

function makeRenderMesh(): Mesh {
  return new Mesh(new BoxGeometry(0.2, 0.2, 0.01), new MeshBasicMaterial());
}

function makeInput() {
  return {
    pressController: jest.fn<void, [number]>(),
    releaseController: jest.fn<void, [number]>(),
    cancelController: jest.fn<void, [number]>(),
  };
}

type FakeInput = ReturnType<typeof makeInput>;

interface Fixture {
  root: Object3D;
  proxy: Mesh;
  input: FakeInput;
  bridge: XRTouchBridge;
}

function makeFixture(): Fixture {
  const root = new Object3D();
  const proxy = makeProxy();
  root.add(proxy);
  root.updateMatrixWorld(true);
  const input = makeInput();
  const bridge = createXRTouchBridge({
    root,
    getInput: () => input,
    firstIndex: FIRST_INDEX,
    slotCount: SLOT_COUNT,
  });
  return { root, proxy, input, bridge };
}

/** Dispatches a pointer event shaped like the XR stack's, with the fingertip at `finger`. */
function fire(
  mesh: Object3D,
  type: string,
  pointerId: number,
  finger: Vector3,
  opts: { pointerType?: string; contact?: Vector3 } = {}
): void {
  const contact = opts.contact ?? new Vector3(finger.x, finger.y, 0.005);
  mesh.dispatchEvent({
    type,
    pointerId,
    pointerType: opts.pointerType ?? 'touch',
    object: mesh,
    pointerPosition: finger.clone(),
    point: contact.clone(),
    pointOnFace: contact.clone(),
    normal: new Vector3(0, 0, 1),
    face: { normal: new Vector3(0, 0, 1) },
  } as never);
}

function aimed(bridge: XRTouchBridge, index: number): Raycaster | null {
  const raycaster = new Raycaster();
  return bridge.aim(index, raycaster) ? raycaster : null;
}

type Listening = Object3D & { _listeners?: Record<string, unknown[]> };

function listenerCount(mesh: Object3D): number {
  const listeners = (mesh as Listening)._listeners ?? {};
  return Object.values(listeners).reduce((n, list) => n + list.length, 0);
}

function hasPointerListener(mesh: Object3D): boolean {
  return listenerCount(mesh) > 0;
}

describe('xrTouchBridge sync and dispose', () => {
  it('attaches listeners to collision meshes only, not layer-0 render meshes', () => {
    const { root, proxy, bridge } = makeFixture();
    const render = makeRenderMesh();
    root.add(render);
    bridge.sync();
    expect(hasPointerListener(proxy)).toBe(true);
    expect(hasPointerListener(render)).toBe(false);
    expect(hasPointerListener(root)).toBe(false);
  });

  it('denies grab pointers on a proxy', () => {
    const { proxy, bridge } = makeFixture();
    bridge.sync();
    expect(proxy.pointerEventsType).toEqual({ deny: 'grab' });
  });

  it('is idempotent', () => {
    const { proxy, bridge, input } = makeFixture();
    bridge.sync();
    const count = listenerCount(proxy);
    bridge.sync();
    bridge.sync();
    expect(listenerCount(proxy)).toBe(count);
    fire(proxy, 'pointerdown', 1, new Vector3(0, 0, 0.02));
    expect(input.pressController).toHaveBeenCalledTimes(1);
  });

  it('picks up meshes added later, including nested ones', () => {
    const { root, bridge } = makeFixture();
    bridge.sync();
    const group = new Object3D();
    const late = makeProxy();
    group.add(late);
    root.add(group);
    expect(hasPointerListener(late)).toBe(false);
    bridge.sync();
    expect(hasPointerListener(late)).toBe(true);
  });

  it('forgets removed proxies so they are not re-attached or detached later', () => {
    const { root, proxy, bridge } = makeFixture();
    bridge.sync();
    root.remove(proxy);
    bridge.sync();
    // Re-adding re-attaches the forgotten mesh without doubling its listeners.
    const before = listenerCount(proxy);
    root.add(proxy);
    bridge.sync();
    expect(listenerCount(proxy)).toBe(before);
  });

  it('removes listeners on dispose and stops syncing', () => {
    const { root, proxy, bridge } = makeFixture();
    bridge.sync();
    bridge.dispose();
    expect(hasPointerListener(proxy)).toBe(false);
    const late = makeProxy();
    root.add(late);
    bridge.sync();
    expect(hasPointerListener(late)).toBe(false);
  });
});

describe('xrTouchBridge touch events', () => {
  let f: Fixture;
  beforeEach(() => {
    f = makeFixture();
    f.bridge.sync();
  });

  it('presses a slot aimed through the contact, in front of the face (+z finger)', () => {
    fire(f.proxy, 'pointerdown', 7, new Vector3(0.03, 0.02, 0.02));
    expect(f.input.pressController).toHaveBeenCalledTimes(1);
    expect(f.input.pressController).toHaveBeenCalledWith(FIRST_INDEX);
    const ray = aimed(f.bridge, FIRST_INDEX);
    expect(ray).not.toBeNull();
    expect(ray!.ray.origin.x).toBeCloseTo(0.03);
    expect(ray!.ray.origin.y).toBeCloseTo(0.02);
    expect(ray!.ray.origin.z).toBeCloseTo(0.105);
    expect(ray!.ray.direction.z).toBeCloseTo(-1);
  });

  it('flips the normal when the finger is behind the face (-z finger)', () => {
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, -0.02), {
      contact: new Vector3(0, 0, -0.005),
    });
    const ray = aimed(f.bridge, FIRST_INDEX)!;
    expect(ray.ray.origin.z).toBeCloseTo(-0.105);
    expect(ray.ray.direction.z).toBeCloseTo(1);
  });

  it('aims in world space for a transformed proxy', () => {
    f.root.rotation.y = Math.PI / 2;
    f.root.updateMatrixWorld(true);
    // Local +z is now world +x; the finger is on the +x side.
    fire(f.proxy, 'pointerdown', 3, new Vector3(0.02, 0, 0), {
      contact: new Vector3(0.005, 0, 0),
    });
    const ray = aimed(f.bridge, FIRST_INDEX)!;
    expect(ray.ray.direction.x).toBeCloseTo(-1);
    expect(ray.ray.origin.x).toBeCloseTo(0.105);
  });

  it('releases once, aimed at the withdrawal position', () => {
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    fire(f.proxy, 'pointerup', 7, new Vector3(0.05, 0.01, 0.06), {
      contact: new Vector3(0.05, 0.01, 0.005),
    });
    expect(f.input.releaseController).toHaveBeenCalledTimes(1);
    expect(f.input.releaseController).toHaveBeenCalledWith(FIRST_INDEX);
    expect(f.input.cancelController).not.toHaveBeenCalled();
    const ray = aimed(f.bridge, FIRST_INDEX)!;
    expect(ray.ray.origin.x).toBeCloseTo(0.05);
    expect(ray.ray.origin.y).toBeCloseTo(0.01);
  });

  it('ignores a repeated pointerdown while pressed and an up without a press', () => {
    fire(f.proxy, 'pointerup', 9, new Vector3(0, 0, 0.06));
    expect(f.input.releaseController).not.toHaveBeenCalled();
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    expect(f.input.pressController).toHaveBeenCalledTimes(1);
  });

  it.each(['pointerleave', 'pointercancel'])(
    '%s while pressed cancels and invalidates the slot',
    type => {
      fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
      fire(f.proxy, type, 7, new Vector3(0, 0, 0.5));
      expect(f.input.cancelController).toHaveBeenCalledTimes(1);
      expect(f.input.cancelController).toHaveBeenCalledWith(FIRST_INDEX);
      expect(aimed(f.bridge, FIRST_INDEX)).toBeNull();
      // The slot is free again: a new fingertip reuses it.
      fire(f.proxy, 'pointerdown', 8, new Vector3(0, 0, 0.02));
      expect(f.input.pressController).toHaveBeenLastCalledWith(FIRST_INDEX);
    }
  );

  it('pointerleave while only hovering invalidates the slot without a cancel', () => {
    fire(f.proxy, 'pointermove', 7, new Vector3(0, 0, 0.08));
    expect(aimed(f.bridge, FIRST_INDEX)).not.toBeNull();
    fire(f.proxy, 'pointerleave', 7, new Vector3(0, 0, 0.5));
    expect(f.input.cancelController).not.toHaveBeenCalled();
    expect(aimed(f.bridge, FIRST_INDEX)).toBeNull();
  });

  it.each(['ray', 'grab', 'screen-ray'])('ignores %s pointers entirely', pointerType => {
    const finger = new Vector3(0, 0, 0.02);
    fire(f.proxy, 'pointermove', 1, finger, { pointerType });
    fire(f.proxy, 'pointerdown', 1, finger, { pointerType });
    fire(f.proxy, 'pointerup', 1, finger, { pointerType });
    fire(f.proxy, 'pointerleave', 1, finger, { pointerType });
    expect(f.input.pressController).not.toHaveBeenCalled();
    expect(f.input.releaseController).not.toHaveBeenCalled();
    expect(f.input.cancelController).not.toHaveBeenCalled();
    expect(aimed(f.bridge, FIRST_INDEX)).toBeNull();
  });

  it('gives two fingertips two slots', () => {
    fire(f.proxy, 'pointerdown', 10, new Vector3(-0.05, 0, 0.02));
    fire(f.proxy, 'pointerdown', 11, new Vector3(0.05, 0, 0.02));
    expect(f.input.pressController).toHaveBeenNthCalledWith(1, FIRST_INDEX);
    expect(f.input.pressController).toHaveBeenNthCalledWith(2, FIRST_INDEX + 1);
    expect(aimed(f.bridge, FIRST_INDEX)!.ray.origin.x).toBeCloseTo(-0.05);
    expect(aimed(f.bridge, FIRST_INDEX + 1)!.ray.origin.x).toBeCloseTo(0.05);
    fire(f.proxy, 'pointerup', 10, new Vector3(-0.05, 0, 0.06));
    expect(f.input.releaseController).toHaveBeenCalledWith(FIRST_INDEX);
    expect(f.input.releaseController).toHaveBeenCalledTimes(1);
  });

  it('ignores a fingertip beyond slotCount', () => {
    for (let i = 0; i < SLOT_COUNT; i++) {
      fire(f.proxy, 'pointerdown', 20 + i, new Vector3(0, 0, 0.02));
    }
    expect(f.input.pressController).toHaveBeenCalledTimes(SLOT_COUNT);
    fire(f.proxy, 'pointerdown', 99, new Vector3(0, 0, 0.02));
    fire(f.proxy, 'pointerup', 99, new Vector3(0, 0, 0.06));
    expect(f.input.pressController).toHaveBeenCalledTimes(SLOT_COUNT);
    expect(f.input.releaseController).not.toHaveBeenCalled();
  });

  it('aim rejects indices outside the bridge slots', () => {
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    expect(aimed(f.bridge, 0)).toBeNull();
    expect(aimed(f.bridge, FIRST_INDEX + SLOT_COUNT)).toBeNull();
  });

  it('reset cancels pressed slots and forgets fingertips', () => {
    fire(f.proxy, 'pointerdown', 10, new Vector3(0, 0, 0.02));
    fire(f.proxy, 'pointerdown', 11, new Vector3(0.05, 0, 0.02));
    fire(f.proxy, 'pointermove', 12, new Vector3(0.1, 0, 0.08));
    f.bridge.reset();
    expect(f.input.cancelController).toHaveBeenCalledTimes(2);
    expect(aimed(f.bridge, FIRST_INDEX)).toBeNull();
    expect(aimed(f.bridge, FIRST_INDEX + 2)).toBeNull();
    // A later release from the old pointer id is stale.
    fire(f.proxy, 'pointerup', 10, new Vector3(0, 0, 0.06));
    expect(f.input.releaseController).not.toHaveBeenCalled();
  });

  it('presses nothing after dispose', () => {
    const { proxy, bridge, input } = f;
    bridge.dispose();
    fire(proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    expect(input.pressController).not.toHaveBeenCalled();
    expect(aimed(bridge, FIRST_INDEX)).toBeNull();
  });

  it('dispose cancels a pressed slot before detaching', () => {
    fire(f.proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
    f.bridge.dispose();
    expect(f.input.cancelController).toHaveBeenCalledWith(FIRST_INDEX);
  });

  it('tolerates an input that is not yet created', () => {
    const root = new Object3D();
    const proxy = makeProxy();
    root.add(proxy);
    const bridge = createXRTouchBridge({
      root,
      getInput: () => null,
      firstIndex: FIRST_INDEX,
      slotCount: SLOT_COUNT,
    });
    bridge.sync();
    expect(() => {
      fire(proxy, 'pointerdown', 7, new Vector3(0, 0, 0.02));
      fire(proxy, 'pointerup', 7, new Vector3(0, 0, 0.06));
    }).not.toThrow();
  });
});

describe('xrTouchBridge against the real XR pointer stack', () => {
  const camera = new PerspectiveCamera();
  const nativeEvent = () => ({ timeStamp: performance.now(), button: 0 });

  /** A pose source: an Object3D whose matrix a test writes, like the XR session does. */
  function poseSpace(x: number, y: number, z: number): { current: Object3D } {
    const space = new Object3D();
    space.position.set(x, y, z);
    space.updateMatrixWorld(true);
    return { current: space };
  }
  function moveSpace(space: { current: Object3D }, x: number, y: number, z: number): void {
    space.current.position.set(x, y, z);
    space.current.updateMatrixWorld(true);
  }

  let f: Fixture;
  beforeEach(() => {
    f = makeFixture();
  });

  it('a ray pointer hits a collision mesh only once the bridge has made it a target', () => {
    const before = createRayPointer(() => camera, poseSpace(0, 0, 1), {});
    before.move(f.root, nativeEvent());
    // With no target the stack reports its far-away void object, never the proxy.
    expect(before.getIntersection()?.object).not.toBe(f.proxy);

    f.bridge.sync();
    const after = createRayPointer(() => camera, poseSpace(0, 0, 1), {});
    after.move(f.root, nativeEvent());
    const hit = after.getIntersection();
    expect(hit).toBeTruthy();
    expect(hit!.object).toBe(f.proxy);
  });

  it('keeps grab pointers off the panel', () => {
    f.bridge.sync();
    const grab = createRayPointer(() => camera, poseSpace(0, 0, 1), {}, {}, 'grab');
    grab.move(f.root, nativeEvent());
    expect(grab.getIntersection()?.object).not.toBe(f.proxy);
  });

  it('a ray pointer produces no press, only a hit', () => {
    f.bridge.sync();
    const ray = createRayPointer(() => camera, poseSpace(0, 0, 1), {});
    ray.move(f.root, nativeEvent());
    ray.down(nativeEvent());
    ray.up(nativeEvent());
    expect(f.input.pressController).not.toHaveBeenCalled();
    expect(f.input.releaseController).not.toHaveBeenCalled();
  });

  it('a touch pointer within 0.03 m presses once, and withdrawing releases once', () => {
    f.bridge.sync();
    const space = poseSpace(0, 0, 0.06);
    const touch = createTouchPointer(() => camera, space, {});

    touch.move(f.root, nativeEvent());
    expect(f.input.pressController).not.toHaveBeenCalled();
    expect(aimed(f.bridge, FIRST_INDEX)).not.toBeNull(); // hover aims the slot

    moveSpace(space, 0.01, 0, 0.02);
    touch.move(f.root, nativeEvent());
    touch.move(f.root, nativeEvent());
    expect(f.input.pressController).toHaveBeenCalledTimes(1);
    expect(f.input.pressController).toHaveBeenCalledWith(FIRST_INDEX);
    const ray = aimed(f.bridge, FIRST_INDEX)!;
    expect(ray.ray.origin.x).toBeCloseTo(0.01);
    expect(ray.ray.direction.z).toBeCloseTo(-1);

    moveSpace(space, 0.01, 0, 0.06);
    touch.move(f.root, nativeEvent());
    expect(f.input.releaseController).toHaveBeenCalledTimes(1);
    expect(f.input.releaseController).toHaveBeenCalledWith(FIRST_INDEX);
    expect(f.input.cancelController).not.toHaveBeenCalled();
  });

  it('leaving the proxy while pressed cancels', () => {
    f.bridge.sync();
    const space = poseSpace(0, 0, 0.02);
    const touch = createTouchPointer(() => camera, space, {});
    touch.move(f.root, nativeEvent());
    expect(f.input.pressController).toHaveBeenCalledTimes(1);

    moveSpace(space, 0, 0, 0.8);
    touch.move(f.root, nativeEvent());
    expect(f.input.cancelController).toHaveBeenCalledTimes(1);
    expect(f.input.cancelController).toHaveBeenCalledWith(FIRST_INDEX);
    expect(f.input.releaseController).not.toHaveBeenCalled();
    expect(aimed(f.bridge, FIRST_INDEX)).toBeNull();
  });

  it('two touch pointers use two slots', () => {
    f.bridge.sync();
    const a = createTouchPointer(() => camera, poseSpace(-0.05, 0, 0.02), {});
    const b = createTouchPointer(() => camera, poseSpace(0.05, 0, 0.02), {});
    a.move(f.root, nativeEvent());
    b.move(f.root, nativeEvent());
    expect(f.input.pressController).toHaveBeenCalledWith(FIRST_INDEX);
    expect(f.input.pressController).toHaveBeenCalledWith(FIRST_INDEX + 1);
  });

  it('works through a CombinedPointer holding a ray and a touch pointer', () => {
    f.bridge.sync();
    const combined = new CombinedPointer(true);
    const rayPointer = createRayPointer(() => camera, poseSpace(0, 0, 1), {});
    const touchPointer = createTouchPointer(() => camera, poseSpace(0, 0, 0.02), {});
    combined.register(rayPointer, true);
    combined.register(touchPointer);
    combined.move(f.root, nativeEvent());
    expect(f.input.pressController).toHaveBeenCalledTimes(1);
  });
});
