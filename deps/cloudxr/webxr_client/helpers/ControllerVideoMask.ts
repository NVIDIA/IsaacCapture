// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Material, Mesh, Object3D, WebGLRenderer } from 'three';
import { NearestFilter, Vector2, WebGLRenderTarget } from 'three';

import type { BoundWebGLState } from './WebGLStateBinding';

/** PICO can expose a projection layer even when the app does not request layers. */
export function controllerVideoLayerSize(
  layer: XRWebGLLayer | XRProjectionLayer
): [number, number] {
  return 'textureWidth' in layer
    ? [layer.textureWidth, layer.textureHeight]
    : [layer.framebufferWidth, layer.framebufferHeight];
}

/** Marker for pointer visuals; targeting explicitly avoids masking unrelated UI. */
export const CONTROLLER_POINTER_VIDEO_MASK = 'controllerPointerVideoMask';

/** GPU coverage of the video pass for controller models and pointer visuals. */
export class ControllerVideoMask {
  readonly target = new WebGLRenderTarget(1, 1, {
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    depthBuffer: false,
    stencilBuffer: false,
  });
  readonly uniforms = {
    controllerVideoMask: { value: this.target.texture },
    controllerVideoSize: { value: new Vector2(1, 1) },
    controllerVideoEnabled: { value: false },
  };
  private models = new Map<Object3D, () => void>();

  private pointers = new Map<Material, () => void>();
  private projectionSource?: { gl: WebGL2RenderingContext; framebuffer: WebGLFramebuffer };

  /** Projection layers supply textures, not a portable layer.framebuffer. */
  projectionFramebuffer(gl: WebGL2RenderingContext, colorTexture: WebGLTexture): WebGLFramebuffer {
    if (!this.projectionSource) {
      const framebuffer = gl.createFramebuffer();
      if (!framebuffer) throw new Error('Cannot allocate the projection video mask framebuffer');
      this.projectionSource = { gl, framebuffer };
    }
    const { framebuffer } = this.projectionSource;
    const previous = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
    try {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
      // The XR swapchain can supply a different texture each frame.
      gl.framebufferTexture2D(
        gl.READ_FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        colorTexture,
        0
      );
      if (gl.checkFramebufferStatus(gl.READ_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw new Error('Projection video mask framebuffer is incomplete');
      }
    } finally {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, previous);
    }
    return framebuffer;
  }

  setPointerScene(scene: Object3D): void {
    const wanted = new Set<Material>();
    scene.traverse(object => {
      const mesh = object as Mesh;
      if (!mesh.isMesh) return;
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        if (material.userData[CONTROLLER_POINTER_VIDEO_MASK]) wanted.add(material);
      }
    });
    for (const [material, restore] of this.pointers) {
      if (!wanted.has(material)) {
        restore();
        this.pointers.delete(material);
      }
    }
    for (const material of wanted) {
      // XR updates the original pointer material's opacity/color every frame.
      // Patch it in place; swapping a clone would disconnect those updates.
      if (!this.pointers.has(material)) this.pointers.set(material, this.patchMaterial(material));
    }
  }

  private patchMaterial(material: Material, original = material): () => void {
    const previousCompile = original.onBeforeCompile;
    const previousCacheKey = original.customProgramCacheKey;
    const previousKey = original.customProgramCacheKey();
    material.onBeforeCompile = (shader, renderer) => {
      previousCompile.call(material, shader, renderer);
      Object.assign(shader.uniforms, this.uniforms);
      shader.fragmentShader =
        'uniform sampler2D controllerVideoMask;\n' +
        'uniform vec2 controllerVideoSize;\nuniform bool controllerVideoEnabled;\n' +
        shader.fragmentShader.replace(
          'void main() {',
          `void main() {
            if (controllerVideoEnabled && texture2D(controllerVideoMask,
                gl_FragCoord.xy / controllerVideoSize).a > 0.01) discard;`
        );
    };
    material.customProgramCacheKey = () => `${previousKey}:controller-video-mask-v1`;
    material.needsUpdate = true;
    return () => {
      material.onBeforeCompile = previousCompile;
      material.customProgramCacheKey = previousCacheKey;
      material.needsUpdate = true;
    };
  }

  reset(): void {
    this.uniforms.controllerVideoEnabled.value = false;
  }

  setModels(models: readonly (Object3D | undefined)[]): void {
    const wanted = new Set(models.filter((m): m is Object3D => m !== undefined));
    for (const [model, restore] of this.models) {
      if (!wanted.has(model)) {
        restore();
        this.models.delete(model);
      }
    }
    for (const model of wanted) {
      if (!this.models.has(model)) this.models.set(model, this.patchModel(model));
    }
  }

  private patchModel(model: Object3D): () => void {
    const originals = new Map<Mesh, Material | Material[]>();
    const clones = new Map<Material, Material>();
    const clone = (original: Material): Material => {
      const existing = clones.get(original);
      if (existing) return existing;
      const material = original.clone();
      this.patchMaterial(material, original);
      clones.set(original, material);
      return material;
    };
    model.traverse(object => {
      // XR's ESM GLTFLoader and our CommonJS imports can have different Mesh constructors.
      const mesh = object as Mesh;
      if (!mesh.isMesh) return;
      originals.set(mesh, mesh.material);
      mesh.material = Array.isArray(mesh.material)
        ? mesh.material.map(clone)
        : clone(mesh.material);
    });
    return () => {
      for (const [mesh, material] of originals) mesh.material = material;
      for (const material of clones.values()) material.dispose();
    };
  }

  /** CXR can return without drawing during warm-up; never capture last frame's local models. */
  clearVideoTarget(
    gl: WebGL2RenderingContext,
    tracked: BoundWebGLState,
    framebuffer: WebGLFramebuffer
  ): void {
    this.reset();
    tracked.save();
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.disable(gl.SCISSOR_TEST);
      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0);
      gl.clearDepth(1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    } finally {
      tracked.restore();
    }
  }

  capture(
    renderer: WebGLRenderer,
    framebuffer: WebGLFramebuffer,
    width: number,
    height: number
  ): void {
    this.reset();
    if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return;
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const previous = renderer.getRenderTarget();
    const face = renderer.getActiveCubeFace();
    const mip = renderer.getActiveMipmapLevel();
    const readFramebuffer = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
    const scissor = gl.isEnabled(gl.SCISSOR_TEST);
    this.target.setSize(width, height);
    try {
      renderer.setRenderTarget(this.target);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
      gl.disable(gl.SCISSOR_TEST);
      // A blit also resolves multisampled XR buffers. No readPixels / CPU transfer.
      gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      this.uniforms.controllerVideoSize.value.set(width, height);
      this.uniforms.controllerVideoEnabled.value = true;
    } finally {
      renderer.setRenderTarget(previous, face, mip);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, readFramebuffer);
      if (scissor) gl.enable(gl.SCISSOR_TEST);
      else gl.disable(gl.SCISSOR_TEST);
    }
  }

  dispose(): void {
    this.reset();
    this.setModels([]);
    for (const restore of this.pointers.values()) restore();
    this.pointers.clear();
    if (this.projectionSource) {
      this.projectionSource.gl.deleteFramebuffer(this.projectionSource.framebuffer);
      this.projectionSource = undefined;
    }
    this.target.dispose();
  }
}
