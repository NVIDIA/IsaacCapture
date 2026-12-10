// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Group, Mesh, MeshBasicMaterial, PlaneGeometry } from 'three';

import {
  CONTROLLER_POINTER_VIDEO_MASK,
  controllerVideoLayerSize,
  ControllerVideoMask,
} from './ControllerVideoMask';

test('clones only the chosen models and restores shared materials on disconnect', () => {
  const material = new MeshBasicMaterial();
  const controller = new Group();
  const mesh = new Mesh(new PlaneGeometry(), material);
  const secondMesh = new Mesh(new PlaneGeometry(), [material, material]);
  controller.add(mesh, secondMesh);
  const unrelatedUI = new Mesh(new PlaneGeometry(), material);
  const mask = new ControllerVideoMask();
  mask.setModels([controller]);
  const cloned = mesh.material;
  expect(cloned).not.toBe(material);
  expect(secondMesh.material).toEqual([cloned, cloned]);
  expect(unrelatedUI.material).toBe(material);
  mask.setModels([controller]);
  expect(mesh.material).toBe(cloned);
  const dispose = jest.spyOn(cloned, 'dispose');
  mask.setModels([]);
  expect(mesh.material).toBe(material);
  expect(secondMesh.material).toEqual([material, material]);
  expect(dispose).toHaveBeenCalledTimes(1);
  mask.dispose();
  mask.dispose();
});

test('recompiled shaders share live mask uniforms and preserve existing customizations', () => {
  const material = new MeshBasicMaterial();
  material.onBeforeCompile = jest.fn();
  material.customProgramCacheKey = () => 'original';
  const mesh = new Mesh(new PlaneGeometry(), material);
  const mask = new ControllerVideoMask();
  mask.setModels([mesh]);
  for (let i = 0; i < 2; i++) {
    const shader = { uniforms: {}, fragmentShader: 'void main() { gl_FragColor = vec4(1.); }' };
    mesh.material.onBeforeCompile(shader as never, {} as never);
    expect(shader.fragmentShader).toContain('gl_FragCoord.xy / controllerVideoSize');
    expect(shader.uniforms).toEqual(mask.uniforms);
  }
  expect(material.onBeforeCompile).toHaveBeenCalledTimes(2);
  expect(mesh.material.customProgramCacheKey()).toBe('original:controller-video-mask-v1');
  mask.uniforms.controllerVideoEnabled.value = true;
  mask.reset();
  expect(mask.uniforms.controllerVideoEnabled.value).toBe(false);
  mask.dispose();
});

test('pointer masking preserves live material updates and restores hooks on removal', () => {
  const material = new MeshBasicMaterial();
  material.userData[CONTROLLER_POINTER_VIDEO_MASK] = true;
  const compile = material.onBeforeCompile;
  const key = material.customProgramCacheKey;
  const ray = new Mesh(new PlaneGeometry(), material);
  const scene = new Group();
  scene.add(ray);
  const mask = new ControllerVideoMask();
  mask.setPointerScene(scene);
  const patched = material.onBeforeCompile;
  expect(patched).not.toBe(compile);
  expect(ray.material).toBe(material);
  material.opacity = 0.25;
  mask.setPointerScene(scene);
  expect(material.onBeforeCompile).toBe(patched);
  expect(ray.material.opacity).toBe(0.25);
  scene.remove(ray);
  mask.setPointerScene(scene);
  expect(material.onBeforeCompile).toBe(compile);
  expect(material.customProgramCacheKey).toBe(key);
  scene.add(ray);
  mask.setPointerScene(scene);
  mask.dispose();
  expect(material.onBeforeCompile).toBe(compile);
});

test('uses projection texture dimensions and legacy WebGL framebuffer dimensions', () => {
  expect(
    controllerVideoLayerSize({ textureWidth: 3840, textureHeight: 1920 } as XRProjectionLayer)
  ).toEqual([3840, 1920]);
  expect(
    controllerVideoLayerSize({ framebufferWidth: 3200, framebufferHeight: 1600 } as XRWebGLLayer)
  ).toEqual([3200, 1600]);
});

test('invalid capture dimensions cannot enable an empty mask', () => {
  const mask = new ControllerVideoMask();
  for (const [width, height] of [
    [NaN, 100],
    [100, NaN],
    [undefined, undefined],
    [0, 100],
  ]) {
    mask.uniforms.controllerVideoEnabled.value = true;
    mask.capture({} as never, {} as never, width as number, height as number);
    expect(mask.uniforms.controllerVideoEnabled.value).toBe(false);
  }
  mask.dispose();
});
