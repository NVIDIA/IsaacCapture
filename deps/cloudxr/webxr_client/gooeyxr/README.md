<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GooeyXR

GooeyXR is a simple, high-performance GUI library based on [three.js](https://threejs.org), for
WebXR apps. You describe a panel of widgets once; GooeyXR lays it out in world-space meters and draws it
as batched meshes, so most widgets share draw calls instead of adding one each (exceptions under
[Rendering notes](#rendering-notes)). The same pointer code drives a desktop mouse and XR controllers.

This directory is the **runtime source** of the library: the TypeScript in `src/`, the bundled font,
and the licence notices. Apps import it directly; there is no separate build step and nothing is
published to npm.

## What is in this copy

- **Renderer-independent, WebGL only.** The library never creates a renderer, schedules a frame or
  adds an "Enter XR" button. Your app owns the `WebGLRenderer`, the render loop and the XR session.
- **Input is routed in by the host.** [`createGooeyInput`](#interaction) sends your mouse and XR
  rays into GooeyXR's own hover, press and drag handling. It adds nothing to the scene (no controller
  models, no ray lines, no XR event listeners), so it sits beside an app that already owns its XR
  stack.
- **Everything else is source.** Widgets, layout, batched fills and text, icons and the Inter font
  are all under `src/`. Inter is under the SIL Open Font License 1.1, see
  [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

The upstream library is developed against three.js 0.185. The web client that vendors this copy pins
`three` to `^0.184.0` and its lockfile resolves 0.184.0; that is the version it builds with. No
other version is claimed. Behaviour in a live headset session depends on the host's own XR wiring;
verify controller input, hand tracking and frame pacing on the device.

## Quick start

```ts
import { createContainer, createGooeyInput, loadFont, COLLISION_LAYER } from './src/index.js';

await loadFont(undefined, {}); // Regular only; text needs a font before any label is created

const root = createContainer(scene, { position: [0, 1.4, -1], billboard: 'yaw', handle: true });
const panel = root.addPanel({ padding: 0.03, gap: 0.02, backgroundColor: '#1e2230', borderRadius: 0.02 });
panel.addText('Hello, XR', { fontSize: 0.04, color: 'white' });
panel.addButton('Click me', { backgroundColor: '#2d6cdf', padding: 0.012 }, { onClick: () => console.log('clicked') });
root.render(); // compute layout once the tree is built

const input = createGooeyInput(root, {
  camera,
  canvas: renderer.domElement,
  releaseTarget: window,
  controllerCount: 2,
  isPresenting: () => renderer.xr.isPresenting,
  aimController: (index, raycaster) => {
    // Aim `raycaster` along XR pointer `index` in world space; return false with no valid pose.
    return aimFromYourXrStack(index, raycaster);
  },
});

// createGooeyInput installs no XR listeners: without these, rays give hover but never a press.
for (let i = 0; i < 2; i++) {
  const controller = renderer.xr.getController(i);
  controller.addEventListener('selectstart', () => input.pressController(i));
  controller.addEventListener('selectend', () => input.releaseController(i));
  // A source that disconnects, or whose slot another source takes, must not keep a press.
  controller.addEventListener('connected', () => input.cancelController(i));
  controller.addEventListener('disconnected', () => input.cancelController(i));
}

renderer.setAnimationLoop(() => {
  input.update(deltaSeconds); // also applies the billboard
  renderer.render(scene, camera);
});
```

Import from `./src/index.js` (or the path your bundler resolves it to). `loadFont` also accepts
your own font: `loadFont('/fonts/My.ttf', { 700: '/fonts/My-Bold.ttf' })`. A host that serves all
three bundled Inter assets can call `loadFont()` for Regular, Medium and Bold.

## Conventions

- **Units are meters**, the scene's world units. A font size of `0.03` is 3 cm.
- **Nodes are never constructed directly.** Build them with the `add*` methods on a `Container`;
  node classes are exported as types only, so you can name them but not call `new`.
- **Layout is explicit.** Call `render()` on the root after building or restructuring the tree. It
  recomputes the whole subtree. Content updates that do not change size (`DynamicText.set()`, a
  slider value, `setColor`) are cheap writes and need no `render()`.
- **The host owns the loop.** GooeyXR never schedules frames; call `input.update()` once per frame.
- **Colors are CSS strings** (`'#3a3a3a'`, `'white'`, `'rgba(255,255,255,0.7)'`).

## Entry points

| Export                                         | Purpose                                                                         |
| ---------------------------------------------- | ------------------------------------------------------------------------------- |
| `createContainer(parent, params)`              | Creates the root `Container` under any `Object3D`, normally your scene.         |
| `loadFont(url?, weights?)`                     | Loads the bundled Inter (Regular, Medium, Bold) or your own font; `loadFont(undefined, {})` loads Regular only. Await it first. |
| `createGooeyInput(root, options)`              | Routes mouse and XR pointers into the panel's hover, press and drag handling.   |
| `registerIcon(name, texture)` / `hasIcon(name)` | Registers a three.js texture under a name for `addIcon`.                        |
| `wrapText(text, fontSize, maxWidth)`           | The wrapping used by `addTextBlock`, if you only want the lines.                |
| `releaseUnusedBatches(group)`                  | Frees the GPU memory of empty batches when a host goes away (teardown only).    |

The lower-level interaction pieces `PointerInteraction`, `updateHoverTree`, `pickAndPress` and
`COLLISION_LAYER` are also exported for hosts that build their own integration.

## Nodes and widgets

Every node is created by an `add*` method on a `Container`, the only node that can have children.

| Method                                              | Node            | What it is                                                                |
| --------------------------------------------------- | --------------- | ------------------------------------------------------------------------- |
| `addContainer(params)` / `addPanel(params)`         | `Container`     | A layout box, optionally filled. `addPanel` is the same node, by name.    |
| `addText(text, params)`                             | `Text`          | A static label. `setColor` recolors it in place.                          |
| `addTextBlock(text, params)`                        | `TextBlock`     | Wrapped, multi-line text made of `Text` rows.                             |
| `addDynamicText(template, params)`                  | `DynamicText`   | A label with cheap, frequently updated slots (see below).                 |
| `addButton(text, params, callbacks)`                | `Button`        | Clickable, with hover, press and disabled colors.                         |
| `addCheckbox(label, params, callbacks)`             | `Checkbox`      | A togglable box with a label.                                             |
| `addSelect(options, params, callbacks)`             | `Select`        | A vertical list of selectable rows.                                       |
| `addSlider(params, callbacks)`                      | `Slider`        | A draggable value control with `min`, `max` and `step`.                   |
| `addIcon(name, params)`                             | `Icon`          | A static textured quad from a registered texture.                         |
| `addPolygon(vertices, params)`                      | `Polygon`       | A flat-filled convex shape given as vertices.                             |
| `addCanvasSurface(params)`                          | `CanvasSurface` | A 2D canvas shown as a textured quad; draw, then call `update()`.         |
| `addViews(builders, initial)`                       | `ViewSet`       | Named, switchable bodies of one container (see Views).                    |

Interactive widgets (`Button`, `Checkbox`, `Select`, `Slider`) take callbacks such as `onClick`,
`onChange`, `onHoverStart` and `onPressEnd`, and have `setEnabled(bool)`. A disabled widget stops
responding and repaints in its `disabledColor`. `node.destroy()` frees the node's batch capacity;
destroying a `Container` destroys its whole subtree, so rebuilding a panel is `old.destroy()`, a new
`addPanel(...)` and `root.render()`.

### Layout

A `Container` lays children out along one axis, with no wrapping:

```ts
const row = panel.addContainer({
  direction: 'row', // 'row' | 'column' (default 'column')
  gap: 0.02, // space between children, in meters
  padding: 0.05,
  alignItems: 'center', // 'start' | 'center' | 'end' | 'stretch'
  justifyContent: 'space-between', // 'start' | 'center' | 'end' | 'space-between'
  width: '100%', // meters, 'auto' (default) or '100%' of the parent
});
```

`align` is shorthand for whichever of `alignItems` and `justifyContent` is the horizontal axis for the
current `direction`.

### Dynamic text

`DynamicText` is for content that changes often, such as a counter, a readout or a status word.
`set()` needs no layout, no `render()` and no rebuild: it rewrites the slot's own vertex data, and a
numeric slot whose used width changes also moves the label's later runs and rewrites their static glyph
transforms.

| Template part          | Slot             | Accepts                                       |
| ---------------------- | ---------------- | --------------------------------------------- |
| a run of `~`           | digits           | `0`-`9`, fixed width                          |
| a run of `^`           | alphanumeric     | `a`-`z`, `A`-`Z`, `0`-`9`, fixed width        |
| `{ number: 'XX.YYY' }` | formatted number | a number, an exact decimal string or `null`   |
| `{ choices: [...] }`   | option           | exactly one of the listed options             |

```ts
const stats = panel.addDynamicText(['Latency (ms): ', { number: 'XXX.YYY' }]);
stats.set(0, 12.3456); // "12.346", rounded half away from zero
stats.set(0, null); // "-", no reading yet

const status = panel.addDynamicText(['State: ', { choices: ['started', 'stopped', 'error'] }]);
status.set(0, 'error'); // or status.setOption(0, 2)
```

Slots are numbered from 0 across all kinds in a label's template. A number slot that does not fit
shows a `#`-shaped marker rather than a wrong value. A choice slot reserves the width of its longest
option, so nothing around it moves. Prefer `DynamicText` to rebuilding a `Text` for anything that
updates every frame or every few frames.

### Billboards, handles and views

- **Billboards.** `billboard: true` faces the camera every frame. `billboard: 'yaw'` turns about the
  parent's Y axis only, so the panel stays upright, and `billboardDamping` eases the turn at a
  frame-rate-independent rate.
- **Handles.** `handle: true` adds a draggable border; only the border is a drag target, so
  widgets inside keep working. `handleDragMode: 'viewer-distance'` keeps the panel at the distance
  it was grabbed at, and `handleStyle: 'fade'` gives a softer ring. `onHandleMove(position)` reports
  the dragged position, and `root.setPosition(x, y, z)` moves a panel from your own loop without
  layout or batch writes.
- **Views.** `addViews({ full, compact, hidden }, 'full')` gives one container several named bodies.
  The container, its pose and handle stay; only the current body exists. `views.set(name)` swaps
  bodies and lays out once, and `views.rebuild()` refills the current one. Your code decides when to
  switch and how to show a hidden panel again.

## Interaction

`createGooeyInput(root, options)` takes:

| Option            | Meaning                                                                                  |
| ----------------- | ---------------------------------------------------------------------------------------- |
| `camera`          | The camera the mouse ray is cast through and billboards face.                            |
| `canvas`          | The element the mouse acts on (anything with `getBoundingClientRect` and pointer events). |
| `releaseTarget`   | Where pointer release, cancel and blur are heard, normally `window`.                     |
| `controllerCount` | How many XR pointers can be active; their indices are `0..count - 1`.                    |
| `isPresenting`    | Whether an XR session is presenting. The mouse is ignored while it is.                   |
| `aimController`   | Aims a `Raycaster` along pointer `index` in world space; returns `false` without a pose. |

The returned `GooeyInput` has:

- `update(deltaSeconds?)`: once per frame, before rendering. It also applies the root's billboard, so
  do not call `updateBillboards` yourself.
- `pressController(i)` / `releaseController(i)`: forward your select start and end.
- `isControllerOverPanel(i)`: whether pointer `i` is over a button or handle strip, so a host with
  another select consumer can decide a winner before forwarding the press. It allocates; call it
  at event time, not per frame.
- `cancelController(i)`: abandon pointer `i`'s press, for example when its input source is removed or
  loses tracking.
- `cancelAll()`: abandon every press when a session starts or ends.
- `dispose()`: cancel presses, clear hover and remove listeners. Every call is a no-op afterwards.

A press activates only when its own pointer releases over the same target; cancellation, blur,
leaving the canvas, lost tracking and session changes abandon it without activating anything. A widget
serves one pointer at a time, so a second pointer's press on a held widget is refused. Hover is the
union across all active pointers: a widget is hovered if any of them hits it.

Widgets' hit-test proxies live on `COLLISION_LAYER`, a `THREE.Layers` channel other than layer 0
(rendered by the camera) and layers 1 and 2 (used by three.js for the XR eyes). A `Raycaster` must
call `raycaster.layers.enable(COLLISION_LAYER)` to see them; `createGooeyInput` does this for its
own rays.

## Rendering notes

- **Batching.** Batches belong to the outermost object below the scene (the `root.object3D` of a
  root added directly to it), not to the scene itself. Container and button fills share one
  `BatchedMesh` there, static glyphs share one per font atlas, and polygons share another.
  Mutations such as `setColor`, `setVisible` and `DynamicText.set()` write per-instance data
  directly, with no geometry or material rebuild. Not batched together: each `DynamicText` slot is
  its own small mesh (one draw call per slot), and each `Icon` and `CanvasSurface` is its own draw
  call. A root's handle is likewise not part of the shared batches.
- **Translucent fills.** A fill with alpha below 1 goes to a second shared batch that exists only once
  a tree uses one, costing one more draw call plus blending. Text, icons and children stay opaque.
  Keep translucent fills to panels that sit behind their own content.
- **`CanvasSurface.update()` is not cheap.** It re-uploads the canvas as a texture, so call it only
  after you have redrawn, never unconditionally every frame.
- **Fonts.** `loadFont()` with no arguments fetches three Inter faces, so the host must serve all
  three assets or the awaited load can reject. A client that bundles only Regular, as this web
  client's webpack config does (it inlines Regular and does not emit Medium or Bold), calls
  `loadFont(undefined, {})`.
- **Lighting.** Every GooeyXR surface is unlit and needs no scene lights.
- **Sharing the context.** If another pass draws on the same WebGL context first (a video pass,
  for example), hand the renderer back using public three.js APIs only: save the render target
  (with its cube face and mip level), call `renderer.resetState()` afterwards, reapply the
  renderer's own clear color and alpha (`resetState()` resets the GL clear color), then rebind the
  saved target with `setRenderTarget`. Do not replay the renderer's viewport and scissor getters:
  they describe the canvas, while `setRenderTarget` restores the target's own boxes, so replaying
  them can overwrite an XR target's. The web client's
  [`helpers/rendererHandoff.ts`](../helpers/rendererHandoff.ts) is this sequence. Confirm both
  eyes in a headset; desktop results do not prove the XR framebuffer path.
- **Teardown.** `panel.destroy()` frees a panel's batch slots, but the shared batch meshes stay
  allocated. When the last panel in a group is gone, call `releaseUnusedBatches(group)` before
  removing the group from the scene. Pass the object the batches hang from: `root.object3D` for a
  root that is a direct child of the scene, as in the Quick start, or the enclosing group when
  several roots share one. Passing `scene` there frees nothing, because the batches belong to the
  object below it. It is for teardown, never per frame.

## License

GooeyXR is licensed under the [Apache License 2.0](./LICENSE); see [`NOTICE`](./NOTICE). The bundled
Inter font is under the SIL Open Font License 1.1, and other third-party components keep their own
licenses; see [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
