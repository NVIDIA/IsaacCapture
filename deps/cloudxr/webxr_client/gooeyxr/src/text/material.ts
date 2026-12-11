/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The WebGL-only material entry. The runtime-only export (scripts/export-minimal.mjs) ships this
// file as `material.ts`, so every call site keeps importing './material.js' and gets the GLSL
// factories directly, with no backend selector and no WebGPU code in the graph. The full repository
// keeps the dual-backend `material.ts` and never imports this file.
export {
  createBatchedTextMaterialGL as createBatchedTextMaterial,
  createDynamicGlyphMaterialGL as createDynamicGlyphMaterial,
  createTextMaterialGL as createTextMaterial,
} from './materialGL.js';
