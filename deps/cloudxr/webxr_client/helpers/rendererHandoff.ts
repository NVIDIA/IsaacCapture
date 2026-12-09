/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { Color, type WebGLRenderer, type WebGLRenderTarget } from 'three';

/** Begin/end hooks for CloudXR's `onWebGLStateChangeBegin` / `onWebGLStateChangeEnd`. */
export interface RendererHandoff {
  /** Call before CloudXR draws: remembers the render target three.js has bound. */
  begin(): void;
  /** Call after CloudXR draws: resets three.js's GL state and re-binds the remembered target. */
  end(): void;
}

/**
 * Hands a three.js renderer back after CloudXR's raw WebGL drawing into the shared context.
 *
 * `resetState()` restores default GL state and clears three.js's cached bindings and current
 * target, so the target (in a session, the XR render target) is bound again afterwards;
 * `setRenderTarget` re-applies that target's own viewport, scissor and scissor test. Do not feed
 * the renderer's viewport/scissor getters back: they return canvas-level values and would
 * overwrite the XR target's boxes.
 *
 * `resetState()` also resets the GL clear color, so the renderer's own clear color and alpha are applied
 * again (the headless marker is drawn by `renderer.clear()`).
 *
 * Boundaries: `resetState()` does not restore indexed uniform-buffer bindings (CloudXR uses points
 * 0 and 1; no `UniformsGroup` here uses them), and no depth is cleared, so local UI is
 * depth-tested against whatever depth the streamed pass left.
 *
 * @param renderer - The three.js renderer that shares its GL context with CloudXR.
 * @returns The begin/end hooks. Neither allocates in this module; `resetState()` itself recreates several
 * three.js containers and a `Color` each time `end()` runs.
 */
export function createRendererHandoff(renderer: WebGLRenderer): RendererHandoff {
  let target: WebGLRenderTarget | null = null;
  let cubeFace = 0;
  let mipLevel = 0;
  const clearColor = new Color(); // private to `end()`; allocated once
  return {
    begin(): void {
      target = renderer.getRenderTarget();
      cubeFace = renderer.getActiveCubeFace();
      mipLevel = renderer.getActiveMipmapLevel();
    },
    end(): void {
      renderer.resetState();
      renderer.setClearColor(renderer.getClearColor(clearColor), renderer.getClearAlpha());
      renderer.setRenderTarget(target, cubeFace, mipLevel);
    },
  };
}
