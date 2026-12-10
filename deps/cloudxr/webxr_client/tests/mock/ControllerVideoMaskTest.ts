// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PointerRayMaterial } from '@pmndrs/xr';
import {
  Mesh,
  MeshBasicMaterial,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import {
  CONTROLLER_POINTER_VIDEO_MASK,
  controllerVideoLayerSize,
  ControllerVideoMask,
} from '../../helpers/ControllerVideoMask';
import { bindGL } from '../../helpers/WebGLStateBinding';

async function loadController() {
  const positions = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0]);
  const data = btoa(String.fromCharCode(...new Uint8Array(positions.buffer)));
  const gltf = await new GLTFLoader().parseAsync(
    JSON.stringify({
      asset: { version: '2.0' },
      extensionsUsed: ['KHR_materials_unlit'],
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
      materials: [
        {
          extensions: { KHR_materials_unlit: {} },
          pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1] },
        },
      ],
      accessors: [
        {
          bufferView: 0,
          componentType: 5126,
          count: 6,
          type: 'VEC3',
          min: [-1, -1, 0],
          max: [1, 1, 0],
        },
      ],
      bufferViews: [{ buffer: 0, byteLength: positions.byteLength }],
      buffers: [
        { uri: `data:application/octet-stream;base64,${data}`, byteLength: positions.byteLength },
      ],
    }),
    ''
  );
  return gltf.scene.children[0] as Mesh<PlaneGeometry, MeshBasicMaterial>;
}

async function run(
  samples: number,
  gltfController: boolean | 'ray' = false,
  projectionLayer = false
) {
  const canvas = document.querySelector('canvas')!;
  const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: false });
  renderer.setSize(512, 192);
  renderer.autoClear = false;
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const tracked = bindGL(gl);
  const output = new WebGLRenderTarget(256, 96, { samples });
  const mask = new ControllerVideoMask();
  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 10);
  camera.position.z = 1;
  const controller =
    gltfController === true
      ? await loadController()
      : new Mesh(new PlaneGeometry(2, 2), new MeshBasicMaterial({ color: 0xff0000 }));
  if (gltfController === 'ray') {
    controller.material.dispose();
    controller.material = new PointerRayMaterial();
    controller.material.color.set(0xff0000);
    controller.material.userData[CONTROLLER_POINTER_VIDEO_MASK] = true;
    controller.geometry.translate(0, 0, 0.5); // full-strength end of the XR ray fade
  }
  const scene = new Scene();
  scene.add(controller);
  const results: Record<string, number[][] | number | boolean> = {};
  results.sameMeshConstructor = controller instanceof Mesh;
  const pixel = (x: number, y: number) => {
    const value = new Uint8Array(4);
    renderer.readRenderTargetPixels(output, x, y, 1, 1, value);
    return Array.from(value);
  };
  function frame(video: boolean, masked: boolean) {
    mask.reset();
    renderer.setRenderTarget(output);
    const framebuffer = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
    mask.clearVideoTarget(gl, tracked, framebuffer);
    if (video) {
      gl.enable(gl.SCISSOR_TEST);
      gl.clearColor(0, 0, 1, 1);
      // Different coverage and video depths in the two eyes; the controller is nearer.
      for (const [x, depth] of [
        [16, 0.7],
        [160, 0.95],
      ]) {
        gl.scissor(x, 8, 72, 80);
        gl.clearDepth(depth);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      }
      gl.scissor(40, 32, 16, 24);
      gl.clearColor(0, 0, 0, 0);
      gl.clearDepth(1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.SCISSOR_TEST);
    }
    if (masked) {
      const layer = projectionLayer
        ? ({ textureWidth: output.width, textureHeight: output.height } as XRProjectionLayer)
        : ({ framebufferWidth: output.width, framebufferHeight: output.height } as XRWebGLLayer);
      let videoFramebuffer = framebuffer;
      if (projectionLayer) {
        // Three resolves MSAA at the end of render(), not on a target switch.
        renderer.render(new Scene(), camera);
        renderer.setRenderTarget(null);
        const texture = (
          renderer.properties.get(output.texture) as { __webglTexture: WebGLTexture }
        ).__webglTexture;
        videoFramebuffer = mask.projectionFramebuffer(gl, texture);
      }
      mask.capture(renderer, videoFramebuffer, ...controllerVideoLayerSize(layer));
      renderer.setRenderTarget(output);
      // Resolving the simulated XR texture invalidates its multisample depth.
      // The local overlay pass needs fresh depth, as with a compositor-owned texture.
      if (projectionLayer) renderer.clearDepth();
    }
    renderer.render(scene, camera);
    renderer.setRenderTarget(null); // resolves MSAA for readback
    return [pixel(24, 48), pixel(4, 48), pixel(48, 48), pixel(170, 48), pixel(140, 48)];
  }
  results.before = frame(true, false);
  if (gltfController === 'ray') mask.setPointerScene(scene);
  else mask.setModels([controller]);
  results.after = frame(true, true);
  // A real local UI object keeps its normal visibility and shared original material.
  const ui = new Mesh(
    new PlaneGeometry(0.1, 0.1),
    new MeshBasicMaterial({ color: 0x00ff00, depthTest: false })
  );
  ui.position.set(-0.8, 0.6, 0);
  scene.add(ui);
  frame(true, true);
  results.ui = [pixel(26, 77)];
  scene.remove(ui);
  results.noVideoAfterVideo = frame(false, true);
  results.videoResumed = frame(true, true);
  output.setSize(320, 128);
  results.resize = frame(true, true);
  results.width = mask.target.width;
  mask.reset();
  results.reset = mask.uniforms.controllerVideoEnabled.value;
  results.error = gl.getError();
  // Leave the result visible for before/after screenshots.
  const display = new Scene();
  display.add(new Mesh(new PlaneGeometry(2, 2), new MeshBasicMaterial({ map: output.texture })));
  renderer.setRenderTarget(null);
  renderer.render(display, camera);
  mask.dispose();
  output.dispose();
  controller.geometry.dispose();
  controller.material.dispose();
  ui.geometry.dispose();
  ui.material.dispose();
  renderer.dispose();
  tracked.revert();
  return results;
}

Object.assign(window, { runControllerVideoMaskTest: run });
