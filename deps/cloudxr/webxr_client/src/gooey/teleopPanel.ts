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

import { Color, type Object3D, type Vector3 } from 'three';

import type {
  Button,
  Checkbox,
  Container,
  DynamicText,
  Text,
  TextBlock,
} from '../../gooeyxr/src/index';
import { createContainer } from '../../gooeyxr/src/index';

/** Which body is built: the full control panel, the compact controls, or just a Show button. */
export type PanelView = 'full' | 'compact' | 'hidden';
/** The recorder's phase. */
export type RecorderMode = 'idle' | 'recording' | 'replaying';
/** Notice palette selector. */
export type NoticeLevel = 'warning' | 'info';

/** Everything that changes occasionally. Changes to the structural fields rebuild the (small) active body. */
export interface TeleopState {
  view: PanelView;
  serverAddress: string;
  sessionStatus: string;
  playLabel: string;
  playInProgress: boolean;
  countdownSeconds: number;
  countdownDisabled: boolean;
  minimizeOnPlay: boolean;
  showRecordingControls: boolean;
  recorderMode: RecorderMode;
  recordingInterrupted: boolean;
  savedRecording: boolean;
  notice: { visible: boolean; level: NoticeLevel; title: string; body: string };
}

/** Live values shown in fixed-size slots; `null` is "no sample". Writing them never rebuilds or lays out. */
export interface TeleopMetrics {
  renderFps: number | null;
  poseSendFps: number | null;
  streamingFps: number | null;
  poseToRenderMs: number | null;
  /** Session quality 0-4; 0 is no data. */
  sessionQuality: number;
  recordedFrames: number;
  streamTestText: string;
  streamTestColor: string;
}

/** The application's actions, resolved at click time so replacing them never rebuilds anything. */
export interface TeleopActions {
  onStartTeleop(): void;
  onResetTeleop(): void;
  onDisconnect(): void;
  onCountdownIncrease(): void;
  onCountdownDecrease(): void;
  onToggleMinimize(): void;
  onHide(): void;
  onShow(): void;
  onStartRecord(): void;
  onStopRecord(): void;
  onStartReplay(): void;
  onStopReplay(): void;
  onSaveRecording(): void;
  onDismissNotice(): void;
}

/** What `createTeleopPanel` needs from its host. */
export interface TeleopPanelOptions {
  /** The scene object the one movement root is parented under. */
  parent: Object3D;
  getActions: () => TeleopActions;
  initial: TeleopState;
  /** Called after each user drag movement with the root's live position. */
  onMove?: (position: Readonly<Vector3>) => void;
}

/** The imperative handle for one panel. */
export interface TeleopPanel {
  /** The one persistent movement root; never replaced when the body changes. */
  readonly root: Container;
  /** Applies changed state in place; rebuilds the body only when a structural field changed. */
  setState(patch: Partial<TeleopState>): void;
  /** Writes changed values into their slots. */
  setMetrics(metrics: TeleopMetrics): void;
  /** Destroys the root and its whole subtree; safe to call twice. */
  destroy(): void;
}

/** Meters per design pixel: the layout is specified in pixels, so a 1900 px panel is 1.52 m wide. */
const PX = 0.0008;
const px = (pixels: number): number => pixels * PX;

// Panels, cards and buttons are deliberately opaque rounded fills in regular-weight text: the
// reference's translucent colors composited over a mid-grey background. Gooey's alpha and
// fontWeight APIs exist but this panel does not depend on them.
const COLORS = {
  panel: '#747474',
  handle: '#73869f',
  handleHover: '#5ad2f0',
  play: '#7fd4e6',
  playHover: '#a8e6f2',
  neutral: '#d6d6d6',
  card: '#3a3a3a',
  light: '#d6d6d6',
  hover: '#6496ff',
  hide: '#464b5a',
  hideHover: '#5a5f73',
  destructive: '#ff9696',
  destructiveHover: '#ff3232',
  record: '#dc3c3c',
  show: '#4a6aa8',
  label: '#b4b4b4',
  text: '#c8c8c8',
  notice: {
    warning: { fill: '#503c00', title: '#ffd54f' },
    info: { fill: '#0a2d50', title: '#90caf9' },
  },
};
const VALUE_COLORS = ['#64ff64', '#b4ff8c', '#64c8ff', '#ffc864'];
const QUALITY_COLORS = ['#787878', '#dc3232', '#dca01e', '#50c850', '#00ff80'];
const QUALITY_DIM = '#5a5a5a';
const QUALITY_HEIGHTS = [50, 80, 115, 160];
/** Width of the label column in a metric card, in design pixels: wide enough for the longest label. */
const METRIC_LABEL_WIDTH = 470;
const MASKS = { fps: 'XXX.Y', latency: 'XXXXX.Y', frames: 'XXXXXXXXX', countdown: 'X' };

/** Per-body widget references; replaced on every build. */
interface Body {
  container: Container;
  startButtons: Button[];
  countdownButtons: Button[];
  replayButton: Button | null;
  minimize: Checkbox | null;
  server: Text | null;
  status: Text | null;
  streamTest: Text | null;
  countdown: DynamicText | null;
  frames: DynamicText | null;
  cards: DynamicText[];
  bars: Container[];
  /** Holds the notice in the compact and hidden bodies, so it comes and goes without rebuilding the buttons. */
  noticeSlot: Container | null;
  noticeBanner: Container | null;
  noticeLevel: NoticeLevel | null;
  noticeTitle: TextBlock | null;
  noticeBody: TextBlock | null;
}

/** The primary action's colors: a muted cyan with dark text, so Play outranks Reset and the warm Disconnect. */
const PRIMARY = { color: COLORS.play, hover: COLORS.playHover, textColor: '#10242a' };

/** Styling for one button. */
interface ButtonStyle {
  width: number;
  height: number;
  font: number;
  color?: string;
  hover?: string;
  radius?: number;
  textColor?: string;
  icon?: string;
}

/**
 * Builds the teleop control panel as plain imperative Gooey nodes under one persistent movement
 * root. It carries no React and no application logic: a host feeds it state and metrics and
 * receives action callbacks. Only the active body exists, so switching view destroys the old
 * body's nodes (and their batch slots and hit targets) and builds the new one under the same
 * root, leaving the pose and the user's drag untouched.
 */
export function createTeleopPanel(options: TeleopPanelOptions): TeleopPanel {
  const { getActions, parent } = options;
  const root = createContainer(parent, {
    handle: true,
    handleDragMode: 'viewer-distance',
    // One rounded silhouette: the root owns the grey surface, and a 50 mm band of it, with a
    // 40 mm outer corner radius, is the grab area, fading from a muted ridge into the surface.
    handleStyle: 'fade',
    handleBorderWidth: 0.05,
    handleColor: COLORS.handle,
    handleHoverColor: COLORS.handleHover,
    backgroundColor: COLORS.panel,
    borderRadius: 0.04,
    billboard: 'yaw',
    billboardDamping: 10,
    onHandleMove: position => options.onMove?.(position),
  });
  let state: TeleopState = { ...options.initial };
  let metrics: TeleopMetrics | null = null;
  let body: Body | null = null;
  let built: TeleopState | null = null;
  let destroyed = false;
  // What the quality bars and the network-test line currently show, so unchanged values cost nothing.
  let shownQuality = -1;
  let shownStreamText = '';
  let shownStreamColor = '';

  /** Recomputes layout; called after a structural edit, never per frame. */
  function layout(): void {
    root.render();
    repaint();
  }

  /** A layout repaints every fill from its params, which would undo the bar and notice colors. */
  function repaint(): void {
    applyBars(true);
    applyNoticePalette();
  }

  /** Paints the notice banner and title with the current level's palette. */
  function applyNoticePalette(): void {
    if (!body?.noticeBanner) return;
    const palette = COLORS.notice[state.notice.level];
    body.noticeBanner.setFillColor(new Color(palette.fill));
    body.noticeTitle?.setColor(palette.title);
    body.noticeLevel = state.notice.level;
  }

  /**
   * Whether `a` and `b` need the same nodes in the current view. Only fields that change which
   * nodes exist count: text, enabled flags and numbers are applied in place, and a field a view does
   * not show (the recorder, in compact or hidden) never rebuilds it, so a held Show button survives.
   */
  function sameNodes(a: TeleopState, b: TeleopState): boolean {
    // The level only recolors the banner and, in the compact and hidden bodies, the notice is added or
    // removed inside its slot: both happen in place so a held button survives them.
    if (a.view === 'hidden') return true;
    const sameIcon = (a.playLabel === 'Play') === (b.playLabel === 'Play');
    if (a.view === 'compact') return sameIcon;
    if (
      a.notice.visible !== b.notice.visible ||
      !sameIcon ||
      a.showRecordingControls !== b.showRecordingControls
    ) {
      return false;
    }
    // Recorder state only changes nodes when its controls are shown, so an invisible transition
    // never rebuilds the body under a held pointer.
    return (
      !a.showRecordingControls ||
      (a.recorderMode === b.recorderMode &&
        a.recordingInterrupted === b.recordingInterrupted &&
        a.savedRecording === b.savedRecording)
    );
  }

  /** Adds a styled button whose click resolves the action at click time. */
  function button(
    box: Container,
    label: string,
    style: ButtonStyle,
    action: (actions: TeleopActions) => void
  ): Button {
    const added = box.addButton(
      label,
      {
        width: px(style.width),
        height: px(style.height),
        borderRadius: px(style.radius ?? style.height / 3),
        backgroundColor: style.color ?? COLORS.light,
        hoverColor: style.hover ?? COLORS.hover,
        labelParams: { fontSize: px(style.font), color: style.textColor ?? '#000000' },
        icon: style.icon,
        iconParams: style.icon
          ? { width: px(style.font * 1.2), height: px(style.font * 1.2) }
          : undefined,
      },
      { onClick: () => action(getActions()) }
    );
    return added;
  }

  /** The dismissible notice: colored box, title, wrapped body with explicit lines, X button. */
  function addNotice(box: Container, b: Body, width: number): void {
    const { level, title, body: text } = state.notice;
    const palette = COLORS.notice[level];
    const banner = box.addPanel({
      width: px(width),
      direction: 'row',
      justifyContent: 'space-between',
      gap: px(16),
      padding: px(16),
      backgroundColor: palette.fill,
      borderRadius: px(12),
    });
    b.noticeBanner = banner;
    b.noticeLevel = level;
    const copy = banner.addContainer({ direction: 'column', gap: px(6), align: 'left' });
    const copyWidth = px(width - 16 * 3 - 80);
    b.noticeTitle = copy.addTextBlock(title, {
      width: copyWidth,
      fontSize: px(34),
      color: palette.title,
      lineSpacing: px(8),
    });
    b.noticeBody = copy.addTextBlock(text, {
      width: copyWidth,
      fontSize: px(28),
      color: '#f0f0f0',
      lineSpacing: px(8),
    });
    button(banner, 'X', { width: 80, height: 64, font: 32, radius: 16 }, a => a.onDismissNotice());
  }

  /** The show-only body: just a round Show button, with the notice above it when there is one. */
  function buildHidden(b: Body): void {
    b.noticeSlot = b.container.addContainer({ direction: 'column' });
    if (state.notice.visible) addNotice(b.noticeSlot, b, 560);
    button(
      b.container,
      'Show',
      { width: 112, height: 112, font: 26, radius: 56, color: COLORS.show, textColor: '#ffffff' },
      a => a.onShow()
    );
  }

  /** The compact body: Start, Reset and Hide, with the notice above them when there is one. */
  function buildCompact(b: Body): void {
    b.noticeSlot = b.container.addContainer({ direction: 'column' });
    if (state.notice.visible) addNotice(b.noticeSlot, b, 560);
    const box = b.container.addContainer({ direction: 'column', gap: px(16) });
    b.startButtons.push(
      button(
        box,
        state.playLabel,
        { ...PRIMARY, width: 400, height: 80, font: 36, radius: 24, icon: playIcon() },
        a => a.onStartTeleop()
      )
    );
    const row = box.addContainer({ direction: 'row', gap: px(14) });
    button(
      row,
      'Reset',
      { width: 292, height: 80, font: 36, radius: 24, icon: 'arrow-uturn-left' },
      a => a.onResetTeleop()
    );
    button(
      row,
      'Hide',
      {
        width: 94,
        height: 80,
        font: 26,
        radius: 20,
        color: COLORS.hide,
        hover: COLORS.hideHover,
        textColor: '#ffffff',
      },
      a => a.onHide()
    );
  }

  /** The Play icon appears only on the 'Play' label. */
  const playIcon = (): string | undefined =>
    state.playLabel === 'Play' ? 'play-circle' : undefined;

  /** A grey label plus a colored number in one fixed-size slot. */
  function metricCard(box: Container, b: Body, label: string, mask: string, color: string): void {
    const card = box.addPanel({
      width: px(628),
      padding: px(22),
      direction: 'row',
      align: 'left',
      backgroundColor: COLORS.card,
      borderRadius: px(18),
    });
    // The label sits in a fixed-width column so all four values start at the same x.
    const labelBox = card.addContainer({ width: px(METRIC_LABEL_WIDTH), align: 'left' });
    labelBox.addText(label, { fontSize: px(44), color: COLORS.label });
    const text = card.addDynamicText([{ number: mask }], { fontSize: px(44), color });
    b.cards.push(text);
  }

  /** The session-quality card: four bars of rising height, lit up to the current level. */
  function qualityCard(box: Container, b: Body): void {
    const card = box.addPanel({
      width: px(628),
      padding: px(16),
      direction: 'row',
      alignItems: 'end',
      justifyContent: 'center',
      gap: px(50),
      backgroundColor: COLORS.card,
      borderRadius: px(18),
    });
    for (const height of QUALITY_HEIGHTS) {
      b.bars.push(
        card.addPanel({
          width: px(100),
          height: px(height),
          backgroundColor: QUALITY_DIM,
          borderRadius: px(8),
        })
      );
    }
  }

  /** The recorder block: status line, interruption text, then Rec/Stop, Play/Stop and Save. */
  function recordingBlock(box: Container, b: Body): void {
    const block = box.addContainer({ direction: 'column', gap: px(18) });
    if (state.recorderMode === 'recording') {
      b.frames = block.addDynamicText(['REC ', { number: MASKS.frames }, ' frames'], {
        fontSize: px(36),
        color: COLORS.text,
      });
    } else {
      block.addText(state.recorderMode === 'replaying' ? 'Replaying' : 'Recording', {
        fontSize: px(36),
        color: COLORS.text,
      });
    }
    if (state.recorderMode === 'idle' && state.recordingInterrupted) {
      block.addTextBlock(
        'Recording stopped because the tracking origin changed. Save it or start a new recording.',
        { width: px(628), fontSize: px(24), color: '#ffffff', align: 'center' }
      );
    }
    const row = block.addContainer({ direction: 'row', gap: px(18) });
    const small = { width: 140, height: 72, font: 30, radius: 20 };
    if (state.recorderMode !== 'replaying') {
      const recording = state.recorderMode === 'recording';
      button(
        row,
        recording ? 'Stop' : 'Rec',
        { ...small, color: recording ? COLORS.record : COLORS.light },
        a => (recording ? a.onStopRecord() : a.onStartRecord())
      );
    }
    if (state.recorderMode !== 'recording') {
      const replaying = state.recorderMode === 'replaying';
      b.replayButton = button(row, replaying ? 'Stop' : 'Replay', small, a =>
        replaying ? a.onStopReplay() : a.onStartReplay()
      );
    }
    if (state.recorderMode === 'idle' && state.savedRecording) {
      button(row, 'Save', small, a => a.onSaveRecording());
    }
  }

  /** The full body: performance and recorder on the left, controls on the right. */
  function buildFull(b: Body): void {
    const panel = b.container.addContainer({
      direction: 'row',
      gap: px(64),
      padding: px(44),
      alignItems: 'center',
    });
    const left = panel.addContainer({ direction: 'column', gap: px(32), width: px(700) });
    const perf = left.addPanel({
      direction: 'column',
      gap: px(28),
      padding: px(44),
      backgroundColor: '#5a5a5a',
      borderRadius: px(20),
    });
    perf.addText('Performance', { fontSize: px(52), color: '#ffffff' });
    qualityCard(perf, b);
    metricCard(perf, b, 'Render FPS  ', MASKS.fps, VALUE_COLORS[0]!);
    metricCard(perf, b, 'Pose Send FPS  ', MASKS.fps, VALUE_COLORS[1]!);
    metricCard(perf, b, 'Streaming FPS  ', MASKS.fps, VALUE_COLORS[2]!);
    metricCard(perf, b, 'Pose-to-Render (ms)  ', MASKS.latency, VALUE_COLORS[3]!);
    // A 34 px label, so the row fits inside the 700 px column instead of
    // spilling past the panel edge at the library's default label size.
    b.minimize = left.addCheckbox(
      'Minimize on play (compact controls)',
      {
        checked: state.minimizeOnPlay,
        width: px(48),
        height: px(48),
        boxColor: '#262626',
        checkColor: '#64ff64',
        labelParams: { fontSize: px(34), color: '#ffffff' },
      },
      { onChange: () => getActions().onToggleMinimize() }
    );
    if (state.showRecordingControls) recordingBlock(left, b);

    const right = panel.addContainer({ direction: 'column', gap: px(30), width: px(1064) });
    right.addText('Controls', { fontSize: px(72), color: '#ffffff' });
    if (state.notice.visible) addNotice(right, b, 1064);
    b.server = right.addText(`Server: ${state.serverAddress}`, {
      fontSize: px(38),
      color: COLORS.text,
    });
    b.status = right.addText(`Status: ${state.sessionStatus}`, {
      fontSize: px(38),
      color: COLORS.text,
    });
    // Built with the cached text and color, so applying cached metrics right after does not lay out again.
    shownStreamText = metrics?.streamTestText || ' ';
    shownStreamColor = metrics?.streamTestColor || COLORS.text;
    b.streamTest = right.addText(shownStreamText, { fontSize: px(34), color: shownStreamColor });

    const countdown = right.addContainer({ direction: 'row', gap: px(24), alignItems: 'center' });
    countdown.addText('Countdown', { fontSize: px(36), color: '#ffffff' });
    const round = { width: 90, height: 90, font: 44, radius: 45 };
    b.countdownButtons.push(button(countdown, '-', round, a => a.onCountdownDecrease()));
    const value = countdown.addPanel({
      width: px(140),
      height: px(90),
      backgroundColor: '#f2f2f2',
      borderRadius: px(12),
      alignItems: 'center',
      justifyContent: 'center',
    });
    b.countdown = value.addDynamicText([{ number: MASKS.countdown }, 's'], {
      fontSize: px(48),
      color: '#000000',
    });
    b.countdownButtons.push(button(countdown, '+', round, a => a.onCountdownIncrease()));

    const top = right.addContainer({ direction: 'row', gap: px(32) });
    b.startButtons.push(
      button(
        top,
        state.playLabel,
        { ...PRIMARY, width: 420, height: 100, font: 42, radius: 32, icon: playIcon() },
        a => a.onStartTeleop()
      )
    );
    button(
      top,
      'Reset',
      { width: 420, height: 100, font: 42, radius: 32, icon: 'arrow-uturn-left' },
      a => a.onResetTeleop()
    );
    const bottom = right.addContainer({ direction: 'row', gap: px(26) });
    button(
      bottom,
      'Disconnect',
      {
        width: 320,
        height: 90,
        font: 38,
        radius: 28,
        color: COLORS.destructive,
        hover: COLORS.destructiveHover,
        icon: 'arrow-left-start-on-rectangle',
      },
      a => a.onDisconnect()
    );
    button(
      bottom,
      'Hide',
      {
        width: 100,
        height: 90,
        font: 28,
        radius: 22,
        color: COLORS.hide,
        hover: COLORS.hideHover,
        textColor: '#ffffff',
      },
      a => a.onHide()
    );
  }

  /** Writes the occasional, size-stable state into the existing nodes. */
  function applyInPlace(): void {
    if (!body) return;
    for (const start of body.startButtons) start.setEnabled(!state.playInProgress);
    for (const step of body.countdownButtons) step.setEnabled(!state.countdownDisabled);
    if (body.replayButton && state.recorderMode === 'idle') {
      body.replayButton.setEnabled(state.savedRecording);
    }
    if (body.minimize) body.minimize.checked = state.minimizeOnPlay;
    let relayout = false;
    for (const start of body.startButtons) {
      if (start.label.text !== state.playLabel) {
        start.label.text = state.playLabel;
        relayout = true;
      }
    }
    if (body.noticeSlot) {
      if (state.notice.visible && !body.noticeBanner) {
        addNotice(body.noticeSlot, body, 560);
        relayout = true;
      } else if (!state.notice.visible && body.noticeBanner) {
        body.noticeBanner.destroy();
        body.noticeBanner = null;
        body.noticeLevel = null;
        body.noticeTitle = null;
        body.noticeBody = null;
        relayout = true;
      }
    }
    if (body.noticeBanner && body.noticeLevel !== state.notice.level) applyNoticePalette();
    if (body.noticeTitle && body.noticeTitle.text !== state.notice.title) {
      body.noticeTitle.setText(state.notice.title);
      relayout = true;
    }
    if (body.noticeBody && body.noticeBody.text !== state.notice.body) {
      body.noticeBody.setText(state.notice.body);
      relayout = true;
    }
    if (body.server && body.server.text !== `Server: ${state.serverAddress}`) {
      body.server.text = `Server: ${state.serverAddress}`;
      relayout = true;
    }
    if (body.status && body.status.text !== `Status: ${state.sessionStatus}`) {
      body.status.text = `Status: ${state.sessionStatus}`;
      relayout = true;
    }
    body.countdown?.set(0, state.countdownSeconds);
    if (relayout) layout();
  }

  /** Writes a numeric slot; the slot itself decides whether its displayed text changed. */
  function writeSlot(slot: DynamicText | null | undefined, value: number | null): void {
    slot?.set(0, value === null || !Number.isFinite(value) ? null : value);
  }

  /** Lights the quality bars up to the current level, recoloring only when the level changed. */
  function applyBars(force = false): void {
    if (!body || !metrics || body.bars.length === 0) return;
    const level = Math.max(0, Math.min(4, Math.round(metrics.sessionQuality)));
    if (!force && shownQuality === level) return;
    shownQuality = level;
    body.bars.forEach((bar, i) =>
      bar.setFillColor(new Color(level > 0 && i < level ? QUALITY_COLORS[level] : QUALITY_DIM))
    );
  }

  /** Pushes the current metrics into the existing body's slots and bars. */
  function applyMetrics(): void {
    if (!body || !metrics) return;
    const [render, send, streaming, latency] = body.cards;
    writeSlot(render, metrics.renderFps);
    writeSlot(send, metrics.poseSendFps);
    writeSlot(streaming, metrics.streamingFps);
    writeSlot(latency, metrics.poseToRenderMs);
    writeSlot(body.frames, metrics.recordedFrames);
    applyBars();
    const test = body.streamTest;
    if (test) {
      const text = metrics.streamTestText || ' ';
      const color = metrics.streamTestColor || COLORS.text;
      if (color !== shownStreamColor) {
        shownStreamColor = color;
        test.setColor(color); // a color change needs no layout
      }
      if (text !== shownStreamText) {
        shownStreamText = text;
        test.text = text;
        layout();
      }
    }
  }

  /** A fresh set of widget references for one body. */
  function emptyBody(container: Container): Body {
    return {
      container,
      startButtons: [],
      countdownButtons: [],
      replayButton: null,
      minimize: null,
      server: null,
      status: null,
      streamTest: null,
      countdown: null,
      frames: null,
      cards: [],
      bars: [],
      noticeSlot: null,
      noticeBanner: null,
      noticeLevel: null,
      noticeTitle: null,
      noticeBody: null,
    };
  }

  /** The builder for one view: it fills the body and applies the state and metrics the body should show. */
  function viewBuilder(fill: (b: Body) => void): (container: Container) => void {
    return container => {
      shownQuality = -1;
      shownStreamText = '';
      shownStreamColor = '';
      const b = emptyBody(container);
      body = b;
      fill(b);
      built = state;
      applyInPlace();
      applyMetrics();
    };
  }

  const views = root.addViews(
    {
      full: viewBuilder(buildFull),
      compact: viewBuilder(buildCompact),
      hidden: viewBuilder(buildHidden),
    },
    state.view
  );
  repaint(); // the view set's layout repainted every fill from its params

  return {
    root,
    setState(patch) {
      if (destroyed) return;
      state = { ...state, ...patch, notice: { ...state.notice, ...patch.notice } };
      if (state.view !== views.current) {
        views.set(state.view);
        repaint();
      } else if (built && !sameNodes(state, built)) {
        views.rebuild();
        repaint();
      } else {
        applyInPlace();
      }
    },
    setMetrics(next) {
      if (destroyed) return;
      metrics = next;
      applyMetrics();
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      views.destroy();
      root.destroy();
    },
  };
}
