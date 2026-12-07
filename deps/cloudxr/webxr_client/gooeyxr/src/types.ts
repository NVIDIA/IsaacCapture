/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Vector3 } from 'three';

/**
 * A layout dimension: a fixed size in meters, the content's natural size (`'auto'`), or the
 * full size of the parent (`'100%'`).
 *
 * @category Layout
 */
export type Size = number | 'auto' | '100%';

/**
 * The axis children are stacked along: `'column'` stacks top to bottom, `'row'` left to right.
 *
 * @category Layout
 */
export type Direction = 'row' | 'column';

/**
 * Cross-axis alignment of children within a Container (horizontal for `'column'`, vertical for
 * `'row'`).
 *
 * @category Layout
 */
export type AlignItems = 'start' | 'center' | 'end' | 'stretch';

/**
 * Main-axis distribution of children within a Container (vertical for `'column'`, horizontal
 * for `'row'`).
 *
 * @category Layout
 */
export type JustifyContent = 'start' | 'center' | 'end' | 'space-between';

/**
 * Horizontal alignment of children within a Container — screen-relative, independent of
 * `direction`.
 *
 * @category Layout
 */
export type Align = 'left' | 'center' | 'right';

/**
 * Construction params shared by every Container (and, by extension, panels and buttons).
 * Every length is in meters, the scene's world units. Colors are CSS color strings — hex
 * (`'#3a3a3a'`), a name (`'white'`), or `rgb()`/`hsl()`.
 *
 * @example
 * ```ts
 * const panel = root.addPanel({
 *   direction: 'column',
 *   gap: 0.02,
 *   padding: 0.03,
 *   backgroundColor: '#1e2230',
 *   borderRadius: 0.02,
 * });
 * ```
 *
 * @category Params
 */
export interface ContainerParams {
  /**
   * Position relative to the parent, as `[x, y, z]` in meters. Only meaningful on a root
   * Container, whose placement the app controls; a nested Container is positioned by its
   * parent's layout. Defaults to the parent's origin.
   */
  position?: [number, number, number];
  /**
   * Called after each genuine handle-drag movement, once the Container's transforms are current,
   * with its new position in the parent's space (the same space as `position`). The argument is the
   * Container's own live position vector: read it inside the callback, do not keep or modify it.
   * Fires from the pointer event that moved the handle, so a final move and release that happen
   * between frames are never missed, and never fires for `Container.setPosition`. Only meaningful
   * with `handle: true`.
   */
  onHandleMove?: (position: Readonly<Vector3>) => void;
  /**
   * Whether this Container rotates to face the camera each time `Container.updateBillboards`
   * runs (which `attachInteraction`'s and `createGooeyInput`'s `update()` call for you). `true`
   * is a full look-at; `'yaw'` turns about the parent's Y axis only and stays upright (see
   * `billboardDamping`). Defaults to `true` for a root made with `createContainer`, and `false`
   * for nested Containers.
   */
  billboard?: boolean | 'yaw';
  /**
   * How quickly `billboard: 'yaw'` eases toward the camera, as a rate in 1/seconds: each frame
   * covers `1 - exp(-billboardDamping * deltaSeconds)` of the remaining turn, so it looks the
   * same at any frame rate (`8` settles in roughly a third of a second). Needs the frame delta
   * passed to `update`; `0`, unset, or no delta snaps. Ignored for other billboard modes.
   */
  billboardDamping?: number;
  /**
   * Adds a visible, draggable border around this Container — two concentric rounded-rect rings
   * (an outer band, the real drag target, plus a thin inner accent line), with the Container's
   * own content automatically given enough padding to never overlap either ring — see
   * `Container`'s own doc comment for exactly what is/isn't draggable. Defaults to `false`.
   */
  handle?: boolean;
  /**
   * Drag constraint. Defaults to 'plane' (the panel plane captured at press).
   * 'viewer-distance' keeps the center at its grab-time world distance from the current viewer
   * while held; after release it remains world-anchored. Call updateBillboards (or the input
   * bridge's update) with the current viewer camera before pressing and on each drag frame.
   * The viewer camera and target rays must use the same world coordinates. Cancel the gesture
   * before a tracking-origin reset, reparenting, or an external position override.
   */
  handleDragMode?: 'plane' | 'viewer-distance';
  /**
   * The handle's look. `'solid'` (the default) is the outer band plus the thin inner accent line.
   * `'fade'` is one ring with no inner line: a ridge of `handleColor` just inside the outer edge
   * that fades smoothly inward into this Container's `backgroundColor`, so a handled, filled panel
   * reads as one rounded surface whose edge is the grab area. Needs `backgroundColor` to blend
   * into (a dark grey is assumed without one); `handleInnerColor` is ignored. Drawn as one
   * vertex-colored mesh: no texture, and nothing per frame. Only meaningful with `handle: true`.
   */
  handleStyle?: 'solid' | 'fade';
  /** The outer band's own thickness in meters (the real drag target's own size — hovering/pressing anywhere across the outer band OR the inner line counts). Only meaningful with `handle: true`. Defaults to `0.03`. */
  handleBorderWidth?: number;
  /** The outer band's default (unhovered, not dragging) color. Only meaningful with `handle: true`. Defaults to a visible dark grey (`'#3a3a3a'`) — a clear, obviously clickable/draggable affordance at rest, not something that blends invisibly into the panel. */
  handleColor?: string;
  /** The outer band's color while hovered OR while actively being dragged (the whole band, one uniform color, for the entire drag regardless of transient hover misses). Only meaningful with `handle: true`. Defaults to `'yellow'`. */
  handleHoverColor?: string;
  /** The thin inner accent line's own color — constant, never affected by hover/drag state. Only meaningful with `handle: true`. Defaults to white. */
  handleInnerColor?: string;
  /** The Container's width. Defaults to `'auto'` (wrap the content). */
  width?: Size;
  /** The Container's height. Defaults to `'auto'` (wrap the content). */
  height?: Size;
  /** The axis children are stacked along. Defaults to `'column'`. */
  direction?: Direction;
  /** Space between consecutive children along the main axis, in meters. Defaults to `0`. */
  gap?: number;
  /** Uniform inset between the Container's edge and its children, in meters. Defaults to `0`. With `handle: true` it is raised, if needed, to clear the border. */
  padding?: number;
  /**
   * Horizontal alignment of children, regardless of `direction` — defaults to `'center'`.
   * Sugar over `alignItems`/`justifyContent`: for `direction: 'column'` (the default), horizontal
   * is the cross axis, so `align` sets `alignItems`; for `direction: 'row'`, horizontal is the
   * main axis, so `align` sets `justifyContent`. An explicit `alignItems`/`justifyContent` for
   * that same axis always wins over `align`.
   */
  align?: Align;
  /** Cross-axis alignment of children. Defaults to whatever `align` implies for a column, and `'start'` for a row. */
  alignItems?: AlignItems;
  /** Main-axis distribution of children. Defaults to whatever `align` implies for a row, and `'start'` for a column. */
  justifyContent?: JustifyContent;
  /** Fill color. Omit it for a transparent layout-only wrapper, which costs nothing to render. An alpha channel (`rgba()`/`hsla()`) makes the fill translucent: it is blended over what is behind it, and only the fill is affected, so text and children stay opaque. Earlier versions ignored the alpha and drew the fill opaque, so an existing `rgba()` color now shows through. An alpha of 1 (or none) draws in the opaque batch exactly as before; translucent fills draw in one extra batch, created on first use. */
  backgroundColor?: string;
  /** Corner radius of the fill (and of the `handle` border) in meters. Defaults to `0` (square corners). */
  borderRadius?: number;
}

/**
 * A supported font weight: 400 (regular), 500 (medium) or 700 (bold).
 *
 * @category Params
 */
export type FontWeight = 400 | 500 | 700;

/**
 * Construction params for a line of text (`Container.addText`).
 *
 * @category Params
 */
export interface TextParams {
  /** Font size in meters. Defaults to `0.03`. */
  fontSize?: number;
  /** Text color, as a CSS color string. Defaults to `'white'`. */
  color?: string;
  /**
   * Font weight: 400 (regular), 500 (medium) or 700 (bold). Defaults to `400`. With the bundled Inter
   * all three are real faces; with a custom `loadFont` font a weight you didn't supply uses the 400 face.
   */
  fontWeight?: FontWeight;
}

/**
 * Construction params for a wrapped, multi-line message (`Container.addTextBlock`).
 *
 * @category Params
 */
export interface TextBlockParams extends TextParams {
  /** The widest a line may be, in meters; longer lines wrap at spaces, and an unbreakable word splits by character. */
  width: number;
  /** Extra space between consecutive lines in meters, added to each line's height (the font size). Defaults to `0`. */
  lineSpacing?: number;
  /** Horizontal alignment of the lines within the block. Defaults to `'left'`. */
  align?: Align;
}

/**
 * Construction params for an icon (`Container.addIcon`).
 *
 * @category Params
 */
export interface IconParams {
  /** Displayed width in meters. Defaults to `0.05`, roughly one line of text. */
  width?: number;
  /** Displayed height in meters. Defaults to `0.05`. */
  height?: number;
}

/**
 * Construction params for a canvas surface (`Container.addCanvasSurface`).
 *
 * @category Params
 */
export interface CanvasSurfaceParams {
  /** Displayed width, in meters. Defaults to `0.2`. */
  width?: number;
  /** Displayed height, in meters. Independent of `width` — same default rule. */
  height?: number;
  /**
   * The canvas's backing-store width, in pixels — independent of `width`
   * (meters). Fixed at construction; there is no way to resize it
   * afterward (see the class doc comment for why: a HUD/gauge wants a
   * stable pixel resolution regardless of how it's laid out). Defaults to
   * `256`, generous enough for legible small text/gauge strokes.
   */
  resolutionWidth?: number;
  /** The canvas's backing-store height, in pixels — independent of `height` (meters), same default/fixed-at-construction rule as `resolutionWidth`. */
  resolutionHeight?: number;
}

/**
 * Construction params for a polygon (`Container.addPolygon`).
 *
 * @category Params
 */
export interface PolygonParams {
  /** Initial fill color — parsed the same way as `ContainerParams.backgroundColor` (accepts an alpha channel via `rgba()`/`hsla()`). Defaults to opaque white. */
  color?: string;
  /** Initial visibility. Defaults to `true`. */
  visible?: boolean;
}

/**
 * Construction params for a Button — a Container plus interaction, so it takes the same layout/fill params, plus its own press/hover feedback colors.
 *
 * @example
 * ```ts
 * panel.addButton(
 *   'Start',
 *   { backgroundColor: '#2d6cdf', borderRadius: 0.01, padding: 0.015 },
 *   { onClick: () => console.log('clicked') },
 * );
 * ```
 *
 * @category Params
 */
export interface ButtonParams extends ContainerParams {
  /** Fill color while pressed. Only meaningful with `backgroundColor` set (there's no fill to repaint otherwise). Defaults to a flat yellow, independent of `backgroundColor`. */
  pressColor?: string;
  /** Fill color while hovered. Only meaningful with `backgroundColor` set. Defaults to `backgroundColor` lightened toward white. */
  hoverColor?: string;
  /** Fill color while disabled (see `Button.setEnabled`). Only meaningful with `backgroundColor` set. Defaults to a neutral, muted gray. */
  disabledColor?: string;
  /** Whether the button starts out able to be interacted with. Defaults to `true` — see `Button.setEnabled` to toggle it afterward. */
  enabled?: boolean;
  /** The label's text params (`fontSize` in meters, `color`), as for `addText`. Defaults to white at the library's default font size. `Button.label.setColor` recolors it later without a rebuild. */
  labelParams?: TextParams;
  /**
   * The name of an icon registered with `registerIcon`, drawn before the label on one row inside
   * the same button (one hit target, one hover/press fill). The row defaults to `direction: 'row'`,
   * `alignItems: 'center'` and a `0.01` m `gap`; explicit params override them. Construction throws
   * if no icon is registered under this name.
   */
  icon?: string;
  /** The icon's displayed size, as for `addIcon`. Defaults to a `0.05` m square. Ignored without `icon`. */
  iconParams?: IconParams;
}

/**
 * Event callbacks a Button can be constructed with.
 *
 * @category Callbacks
 */
export interface ButtonCallbacks {
  /** Fired when a press ends while the pointer is still over the button. A drag that leaves the button before release never fires it. */
  onClick?: () => void;
  /** Fired when a pointer starts hovering the button. Not fired while the button is disabled. */
  onHoverStart?: () => void;
  /** Fired when no pointer hovers the button any more. Not fired while the button is disabled. */
  onHoverEnd?: () => void;
  /** Fired when a press begins on the button. */
  onPressStart?: () => void;
  /** Fired when the press ends, wherever the pointer is at release. `onClick` follows it if the pointer is still over the button. */
  onPressEnd?: () => void;
}

/**
 * Construction params for a Slider.
 *
 * @example
 * ```ts
 * panel.addSlider(
 *   { min: 0, max: 100, step: 5, value: 50, width: 0.3 },
 *   { onChange: (value) => console.log(value) },
 * );
 * ```
 *
 * @category Params
 */
export interface SliderParams {
  /** The lowest value. Required, and must be less than `max`. */
  min: number;
  /** The highest value. Required, and must be greater than `min`. */
  max: number;
  /** The increment the value snaps to while dragging. Defaults to `1`. */
  step?: number;
  /** The initial value, clamped to `[min, max]`. Defaults to `min`. */
  value?: number;
  /** The track's width in meters. Defaults to `0.3`. */
  width?: number;
  /** The track's height in meters. Defaults to `0.02`. */
  height?: number;
  /** The track's own base fill color (the unfilled remainder behind the progress fill below). Defaults to a neutral dark gray. */
  trackColor?: string;
  /** The filled portion of the track, from its start up to the thumb's current position — a distinct accent color layered over `trackColor`, not a second copy of it. Defaults to a teal accent. */
  fillColor?: string;
  /** The thumb's resting fill color. Defaults to a warm gold accent. */
  thumbColor?: string;
  /** The thumb's fill color while hovered (not dragging). Defaults to a blue accent. */
  thumbHoverColor?: string;
  /** The thumb's fill color while being dragged. Defaults to a flat yellow, matching Button's own default press color — a consistent "yellow means actively interacting" convention across the library. */
  thumbPressColor?: string;
  /** The thumb's fill color while disabled (see `Slider.setEnabled`). Defaults to a neutral, muted gray. */
  disabledColor?: string;
  /** Whether the slider starts out able to be interacted with. Defaults to `true` — see `Slider.setEnabled` to toggle it afterward. */
  enabled?: boolean;
}

/**
 * Event callbacks a Slider can be constructed with.
 *
 * @category Callbacks
 */
export interface SliderCallbacks {
  /** Fired with the new value each time the user's dragging (or clicking the track) actually changes it. Never fired by setting `Slider.value` in code. */
  onChange?: (value: number) => void;
}

/**
 * Construction params for a Checkbox.
 *
 * @category Params
 */
export interface CheckboxParams {
  /** Whether the box starts checked. Defaults to `false`. */
  checked?: boolean;
  /** The indicator box's width in meters. Defaults to `0.03`. */
  width?: number;
  /** The indicator box's height in meters. Defaults to `0.03`. */
  height?: number;
  /** Fill color while disabled (see `Checkbox.setEnabled`). Defaults to a neutral, muted gray. */
  disabledColor?: string;
  /** Whether the checkbox starts out able to be interacted with. Defaults to `true` — see `Checkbox.setEnabled` to toggle it afterward. */
  enabled?: boolean;
  /** The indicator box's resting fill color; hover and press shades derive from it. Defaults to a dark slate. */
  boxColor?: string;
  /** The checkmark's color. Defaults to a teal accent. */
  checkColor?: string;
  /** The label's text params (`fontSize` in meters, `color`), as for `addText`. Defaults to the library's default font size and text color. */
  labelParams?: TextParams;
}

/**
 * Event callbacks a Checkbox can be constructed with.
 *
 * @category Callbacks
 */
export interface CheckboxCallbacks {
  /** Fired with the new checked state each time the user toggles the box. Never fired by setting `Checkbox.checked` in code. */
  onChange?: (checked: boolean) => void;
}

/**
 * Construction params for a Select (a column of mutually-exclusive, checkbox-shaped rows).
 *
 * @category Params
 */
export interface SelectParams {
  /** Index of the initially selected option, clamped to the valid range. Defaults to `0`. */
  selectedIndex?: number;
  /** Space between rows in meters. Defaults to half of `boxSize`. */
  gap?: number;
  /** Each row's own square indicator box size. Defaults to the same size `Checkbox` defaults to, so the two read as visually consistent when used together. */
  boxSize?: number;
  /** Every row's fill color while disabled (see `Select.setEnabled`). Defaults to a neutral, muted gray. */
  disabledColor?: string;
  /** Whether the select starts out able to be interacted with. Defaults to `true` — see `Select.setEnabled` to toggle it afterward. */
  enabled?: boolean;
}

/**
 * Event callbacks a Select can be constructed with.
 *
 * @category Callbacks
 */
export interface SelectCallbacks {
  /** Fired with the new index and its option text each time the user picks a different row. Never fired by setting `Select.selectedIndex` in code. */
  onChange?: (index: number, option: string) => void;
}

/**
 * A fixed set of text options one dynamic-label slot can switch between, such as
 * `{ choices: ['started', 'stopped', 'running', 'error'] }`. The slot reserves the width of the
 * widest option, and each option keeps the same proportional spacing as `Text`, so switching
 * between them never moves the surrounding text and rebuilds nothing.
 *
 * Options are literal strings: `~`, `^`, braces and pipes inside one are ordinary characters,
 * never template syntax. They must be distinct and printable ASCII (an option may be empty).
 *
 * @category Params
 */
export interface DynamicTextChoice {
  /** The options, in selection-index order. Must be non-empty. The first one is shown initially. */
  choices: readonly string[];
}

/**
 * A numeric slot of a structured `DynamicText` template. `number` is a mask: `X`s for the
 * integer digit capacity, then optionally a point and `Y`s for the exact number of fractional
 * digits. `'XX.YYY'` shows 3 as `3.000` and 12.3456 as `12.346`; `'XXXXX'` shows whole numbers.
 * Set it with `DynamicText.set(slot, number | exactDecimalString | null)`; the library does the
 * rounding, zero padding and spacing. See `DynamicText`.
 *
 * @category Params
 */
export interface DynamicTextNumber {
  /** The mask, `X+` or `X+.Y+`, at most 64 characters. */
  number: string;
}

/**
 * One piece of a structured `DynamicText` template: literal text (which may contain `~`/`^`
 * marker runs), a {@link DynamicTextChoice} slot or a {@link DynamicTextNumber} slot.
 *
 * @category Params
 */
export type DynamicTextPart = string | DynamicTextChoice | DynamicTextNumber;

/**
 * What `Container.addDynamicText` accepts: a plain template string with `~`/`^` marker runs, or
 * an array of {@link DynamicTextPart}s that can also contain choice slots. Slots are numbered in
 * the order they appear, across both kinds.
 *
 * @example
 * ```ts
 * panel.addDynamicText(['State: ', { choices: ['started', 'stopped', 'running', 'error'] }, '  Count: ~~~~']);
 * ```
 *
 * @category Params
 */
export type DynamicTextTemplate = string | readonly DynamicTextPart[];
