/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The renderer-independent public API. `index.ts` re-exports all of it and adds the helpers that
// create or drive a renderer; the runtime-only export (see scripts/export-minimal.mjs) ships this
// file as its own index.ts, so a host that owns its WebGLRenderer never imports those helpers.
export { createContainer } from './createContainer.js';
export { loadFont } from './text/index.js';
export { wrapText } from './text/wrapText.js';
export { COLLISION_LAYER, PointerInteraction, updateHoverTree, pickAndPress } from './interact.js';
export { createGooeyInput } from './gooeyInput.js';
export type {
  ClientRectangle,
  GooeyInput,
  GooeyInputOptions,
  PointerEventTarget,
  ReleaseTarget,
} from './gooeyInput.js';
export type { Interactive, PressHandle } from './interact.js';
export { registerIcon, hasIcon } from './icon/index.js';
export { releaseUnusedBatches } from './render/batchRegistry.js';
// Every node kind below is exported as a type only, never as a constructible value: apps never
// call `new Text(...)`/`new Button(...)`/etc. themselves (see docs/guide/02-core-concepts.md) —
// every node is built via an `add*` method on a `Container`, and `createContainer` is the one
// entry point for the root. These type-only exports exist purely so an app can *name* the type of
// a value it already has (a stored `Button` reference on a class field, a function parameter typed
// "any GooeyXR node"), without the public API implying a second, unsupported way to construct one.
export type { Node } from './Node.js';
export type { ViewSet, ViewBuilder } from './ViewSet.js';
export type { Container } from './Container.js';
export type { Text } from './Text.js';
export type { TextBlock } from './TextBlock.js';
export type { Icon } from './Icon.js';
export type { Button } from './Button.js';
export type { DynamicText } from './DynamicText.js';
export type { Slider } from './Slider.js';
export type { Checkbox } from './Checkbox.js';
export type { Select } from './Select.js';
export type { Polygon } from './Polygon.js';
export type { CanvasSurface } from './CanvasSurface.js';
export type {
  Size,
  Direction,
  Align,
  AlignItems,
  JustifyContent,
  ContainerParams,
  FontWeight,
  TextParams,
  TextBlockParams,
  IconParams,
  ButtonParams,
  ButtonCallbacks,
  SliderParams,
  SliderCallbacks,
  CheckboxParams,
  CheckboxCallbacks,
  SelectParams,
  SelectCallbacks,
  PolygonParams,
  CanvasSurfaceParams,
  DynamicTextChoice,
  DynamicTextNumber,
  DynamicTextPart,
  DynamicTextTemplate,
} from './types.js';
