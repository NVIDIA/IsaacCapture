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

/**
 * CloudXRUI.tsx - CloudXR in-headset control panel.
 *
 * One GooeyXR panel (see ./gooey/teleopPanel.ts) parented under the R3F scene. The component owns
 * everything the panel does not know about: head-relative placement and following, the drag offset,
 * the "minimize on play" and hidden views, keyboard shortcuts, XR controller rays and the select
 * events that feed GooeyXR's input, and teardown. It renders no React tree; per-frame data goes
 * from signals into the panel's fixed-size slots without a React render.
 *
 * Input is forwarded from three's XR controllers (renderer.xr.getController), so the panel works
 * beside the @react-three/xr stack without taking over rendering or its pointer events.
 */

import { ReadonlySignal } from '@preact/signals-react';
import { useFrame, useThree } from '@react-three/fiber';
import { useEffect, useRef, useState } from 'react';
import { Camera, Raycaster, Vector3 } from 'three';

import {
  ControlPanelLayoutOptions,
  ControlPanelPosition,
  getControlPanelPositionVector,
} from '@helpers/react/utils';

import { createGooeyInput, type GooeyInput, releaseUnusedBatches } from '../gooeyxr/src/index';
import { registerPanelIcons } from './gooey/icons';
import { loadGooeyFont } from './gooey/loadFont';
import {
  createTeleopPanel,
  type NoticeLevel,
  type TeleopActions,
  type TeleopMetrics,
  type TeleopPanel,
  type TeleopState,
} from './gooey/teleopPanel';
import { createXRTouchBridge, type XRTouchBridge } from './gooey/xrTouchBridge';
import { isEditableKeyboardTarget, useRecorder, useTeleopShortcutHandler } from './RecorderContext';

const WORLD_FORWARD = new Vector3(0, 0, -1);
// Synthesized via CDP by oob_teleop_adb.py's _cdp_send_reset_panel_key - keep in sync.
const RESET_PANEL_KEY = 'r'; // compared against event.key.toLowerCase()
const MINIMIZE_ON_PLAY_KEY = 'cxr.isaac.minimizeOnPlay';

/** XR pointers forwarded to the panel: the two controllers (or hands) three exposes. */
const CONTROLLER_COUNT = 2;
/** Fingertip touch pointers the panel tracks at once, after the controllers' pointer indices. */
const TOUCH_POINTER_COUNT = 4;

// Minimum panel movement (metres) before continuous head-tracking emits another pose log line -
// large enough to skip per-frame jitter, small enough that a real reposition is still caught.
const TRACKING_LOG_EPSILON_M = 0.02;

interface CloudXRUIProps {
  onStartTeleop?: () => void;
  onDisconnect?: () => void;
  onResetTeleop?: () => void;
  serverAddress?: string;
  sessionStatus?: string;
  playLabel?: string;
  playInProgress?: boolean;
  countdownSeconds?: number;
  onCountdownIncrease?: () => void;
  onCountdownDecrease?: () => void;
  countdownDisabled?: boolean;
  /** Fixed room position used until the first head-relative placement. */
  position?: [number, number, number];
  /** Same setting used for the initial world-space `position` above - reused by
   * resetPanelRelativeToHead so a reset reproduces the same left/center/right choice. */
  controlPanelPosition?: ControlPanelPosition;
  /** Same layout constants used to compute `position` above. */
  controlPanelLayout?: ControlPanelLayoutOptions;
  /** When true, the panel follows the headset every frame instead of staying at a fixed room
   * position. A drag still works: the dragged position becomes the new head-relative offset. */
  trackHeadset?: boolean;
  /** Raw metric signals; reading them never causes a React render. */
  renderFps?: ReadonlySignal<number | null>;
  /** The rate operator intent reaches the robot. */
  poseSendFps?: ReadonlySignal<number | null>;
  streamingFps?: ReadonlySignal<number | null>;
  poseToRenderMs?: ReadonlySignal<number | null>;
  /** Live session quality 0-4 ({@link CloudXR.QualityScore}); drives the HUD quality bars. */
  sessionQuality?: ReadonlySignal<number>;
  /** Network test status line; empty when no test is running or configured. */
  streamTestText?: ReadonlySignal<string>;
  /** Traffic-light color for {@link streamTestText}. */
  streamTestColor?: ReadonlySignal<string>;
  /** From settings: hide control panel when immersive XR begins. */
  panelHiddenAtStart?: boolean;
  /** Immersive XR active; used to apply panelHiddenAtStart on session enter. */
  isXRMode?: boolean;
  /** Show input recording controls in the XR panel. */
  showRecordingControls?: boolean;
  /** Workstation notice title; empty when no notice is active. */
  systemNoticeTitleText?: ReadonlySignal<string>;
  /** Workstation notice body (one unmet requirement per line). */
  systemNoticeBodyText?: ReadonlySignal<string>;
  /** Whether a workstation notice is currently active. */
  systemNoticeVisible?: boolean;
  /** Severity of the active notice; selects the banner palette. */
  systemNoticeLevel?: NoticeLevel;
  /** Dismiss the workstation notice. */
  onDismissSystemNotice?: () => void;
  /** Reports an asynchronous panel setup failure (font or icon load, panel creation). */
  onError?: (message: string) => void;
  /** Reports that panel setup finished, so a failure reported earlier by `onError` no longer applies. */
  onPanelReady?: () => void;
}

// Scratch objects for the head-yaw math (no allocation per frame while tracking or dragging).
const headYawForward = new Vector3();
const headYawHorizontal = new Vector3();
const headOffsetWorld = new Vector3();

/** The camera's horizontal facing angle, ignoring pitch so the panel never lands above or below eye level. */
function headYaw(cam: Camera): number {
  headYawForward.copy(WORLD_FORWARD).applyQuaternion(cam.quaternion);
  headYawForward.y = 0;
  if (headYawForward.lengthSq() < 1e-8) {
    return 0;
  }
  return Math.atan2(-headYawForward.x, -headYawForward.z);
}

/**
 * Projects a head-relative `offset` into world space: X/Z rotate with the head's yaw, Y is an
 * absolute world height. Returns a shared vector; use it before the next call. Only call with a
 * camera whose transform is current for this frame.
 */
function worldPositionFromHeadOffset(cam: Camera, offset: Vector3): Vector3 {
  const yaw = headYaw(cam);
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  headYawHorizontal.set(offset.x * cos + offset.z * sin, 0, -offset.x * sin + offset.z * cos);
  return headOffsetWorld.set(
    cam.position.x + headYawHorizontal.x,
    offset.y,
    cam.position.z + headYawHorizontal.z
  );
}

/** The inverse of {@link worldPositionFromHeadOffset}: writes the head-relative offset of `world` into `target`. */
function headOffsetFromWorld(cam: Camera, world: Vector3, target: Vector3): Vector3 {
  const yaw = headYaw(cam);
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  const dx = world.x - cam.position.x;
  const dz = world.z - cam.position.z;
  return target.set(dx * cos - dz * sin, world.y, dx * sin + dz * cos);
}

/** Logs all three poses in one line so a test or operator can confirm the panel lands near the headset. */
function logPanelPose(cam: Camera, offset: Vector3, target: Vector3): void {
  console.debug(
    `[CloudXRUI] headset=(${cam.position.x.toFixed(2)}, ${cam.position.y.toFixed(2)}, ${cam.position.z.toFixed(2)}) ` +
      `relative=(${offset.x.toFixed(2)}, ${offset.y.toFixed(2)}, ${offset.z.toFixed(2)}) ` +
      `world=(${target.x.toFixed(2)}, ${target.y.toFixed(2)}, ${target.z.toFixed(2)})`
  );
}

/** The persisted "minimize on play" setting; storage may be unavailable. */
function loadMinimizeOnPlay(): boolean {
  try {
    return localStorage.getItem(MINIMIZE_ON_PLAY_KEY) === 'true';
  } catch {
    return false;
  }
}

export default function CloudXR3DUI(props: CloudXRUIProps): null {
  const { gl, scene, camera } = useThree();
  const recorder = useRecorder();
  const latest = useRef(props);
  latest.current = props;
  const latestRecorder = useRef(recorder);
  latestRecorder.current = recorder;

  const [minimizeOnPlay, setMinimizeOnPlay] = useState(loadMinimizeOnPlay);
  /** Control panel hidden: only a small Show control remains (see settings to hide on XR enter). */
  const [panelHidden, setPanelHidden] = useState(false);
  const latestView = useRef({ minimizeOnPlay, panelHidden });
  latestView.current = { minimizeOnPlay, panelHidden };

  const panelRef = useRef<TeleopPanel | null>(null);
  const inputRef = useRef<GooeyInput | null>(null);
  const touchBridgeRef = useRef<XRTouchBridge | null>(null);
  /**
   * The head-relative offset applied every frame while trackHeadset is on: X/Z rotate with the
   * head's yaw, Y is an absolute world height. Starts at the config-derived default and is
   * overwritten by a drag, so tracking continues from the dragged spot for the rest of the session.
   */
  const headOffset = useRef(new Vector3());
  const lastLoggedWorld = useRef<Vector3 | null>(null);
  const needsInitialPlacement = useRef(false);
  const previousXRMode = useRef(false);
  const shownNotice = useRef({ title: '', body: '' });
  /**
   * The last metrics handed to the panel, so unchanged samples cost no object and no slot writes.
   * Null until a panel exists and has received its first full-view frame of samples.
   */
  const sentMetrics = useRef<TeleopMetrics | null>(null);

  const handleTeleopShortcut = useTeleopShortcutHandler({
    recordingEnabled: props.showRecordingControls ?? false,
    startTeleop: props.onStartTeleop,
    teleopStartDisabled: props.playInProgress ?? false,
    resetTeleop: props.onResetTeleop,
  });
  const latestShortcut = useRef(handleTeleopShortcut);
  latestShortcut.current = handleTeleopShortcut;

  /** The state the panel shows, derived from the latest props and the local view state. */
  function currentState(): TeleopState {
    const p = latest.current;
    const r = latestRecorder.current;
    const { minimizeOnPlay: minimize, panelHidden: hidden } = latestView.current;
    const compact = minimize && (p.playInProgress ?? false);
    return {
      view: hidden ? 'hidden' : compact ? 'compact' : 'full',
      serverAddress: p.serverAddress ?? '127.0.0.1',
      sessionStatus: p.sessionStatus ?? 'Disconnected',
      playLabel: p.playLabel ?? 'Play',
      playInProgress: p.playInProgress ?? false,
      countdownSeconds: p.countdownSeconds ?? 0,
      countdownDisabled: p.countdownDisabled ?? false,
      minimizeOnPlay: minimize,
      showRecordingControls: p.showRecordingControls ?? false,
      recorderMode: r.mode,
      recordingInterrupted: r.recordingInterrupted,
      savedRecording: r.savedRecording != null,
      notice: {
        visible: p.systemNoticeVisible ?? false,
        level: p.systemNoticeLevel ?? 'warning',
        title: p.systemNoticeTitleText?.value ?? '',
        body: p.systemNoticeBodyText?.value ?? '',
      },
    };
  }

  /** The config-derived head-relative default for the current settings. */
  function configuredOffset(target: Vector3): Vector3 {
    const p = latest.current;
    const [x, y, z] = getControlPanelPositionVector(
      p.controlPanelPosition ?? 'center',
      p.controlPanelLayout ?? { distance: 1.8, height: 1.85, angleDegrees: 70 }
    );
    return target.set(x, y, z);
  }

  /** Whether the current frame has a real viewer pose (always true outside XR). */
  function hasViewerPose(): boolean {
    if (!gl.xr.isPresenting) {
      return true;
    }
    const frame = gl.xr.getFrame() as XRFrame | null;
    const space = gl.xr.getReferenceSpace();
    return !!frame && !!space && frame.getViewerPose(space) != null;
  }

  /**
   * Resets the offset to the configured default (discarding a drag-derived one) and moves the panel
   * there. `unhide` is true for an explicit reset - the fix for a panel hidden or dragged out of
   * reach - and false for initial placement, which must not override panelHiddenAtStart.
   */
  function resetPanelRelativeToHead(unhide: boolean): void {
    const panel = panelRef.current;
    if (!panel) {
      return;
    }
    configuredOffset(headOffset.current);
    const target = worldPositionFromHeadOffset(camera, headOffset.current);
    panel.root.setPosition(target.x, target.y, target.z);
    logPanelPose(camera, headOffset.current, target);
    lastLoggedWorld.current = target.clone();
    if (unhide) {
      setPanelHidden(false);
    }
  }
  const resetRef = useRef(resetPanelRelativeToHead);
  resetRef.current = resetPanelRelativeToHead;

  // Mount: one panel, one input, three controller listeners; safe against unmount during font load.
  useEffect(() => {
    let cancelled = false;
    let input: GooeyInput | null = null;
    let panel: TeleopPanel | null = null;
    let touchBridge: XRTouchBridge | null = null;
    const owner = scene; // captured now: refs may be cleared before cleanup runs

    const rayOrigin = new Vector3();
    const rayDirection = new Vector3();
    /** Aims `raycaster` along controller `index`'s current -Z; false until three has posed it. */
    const aimController = (index: number, raycaster: Raycaster): boolean => {
      if (index >= CONTROLLER_COUNT) {
        return touchBridge?.aim(index, raycaster) ?? false; // a fingertip, aimed through its contact
      }
      const controller = gl.xr.getController(index);
      if (!controller.visible) {
        return false; // three hides a controller that is not tracked
      }
      controller.updateMatrixWorld(true); // the pose lands just before render; matrixWorld is stale
      rayOrigin.setFromMatrixPosition(controller.matrixWorld);
      rayDirection.set(0, 0, -1).transformDirection(controller.matrixWorld);
      raycaster.set(rayOrigin, rayDirection);
      return true;
    };

    const controllerListeners = Array.from({ length: CONTROLLER_COUNT }, (_, index) => {
      const controller = gl.xr.getController(index);
      const onStart = () => input?.pressController(index);
      const onEnd = () => input?.releaseController(index);
      // A controller that disconnects, or whose slot another source later takes, must not keep a press.
      const onSourceChange = () => input?.cancelController(index);
      controller.addEventListener('selectstart', onStart);
      controller.addEventListener('selectend', onEnd);
      controller.addEventListener('connected', onSourceChange);
      controller.addEventListener('disconnected', onSourceChange);
      return { controller, onStart, onEnd, onSourceChange };
    });
    // Presses from before a session boundary must not carry across it (a select-end may never arrive).
    const onSessionBoundary = () => {
      touchBridge?.reset();
      input?.cancelAll();
    };
    gl.xr.addEventListener('sessionstart', onSessionBoundary);
    gl.xr.addEventListener('sessionend', onSessionBoundary);

    const setup = async () => {
      await Promise.all([loadGooeyFont(), registerPanelIcons()]);
      if (cancelled) {
        return;
      }
      const actions = (): TeleopActions => {
        const p = latest.current;
        const r = latestRecorder.current;
        return {
          onStartTeleop: () => p.onStartTeleop?.(),
          onResetTeleop: () => p.onResetTeleop?.(),
          onDisconnect: () => p.onDisconnect?.(),
          onCountdownIncrease: () => p.onCountdownIncrease?.(),
          onCountdownDecrease: () => p.onCountdownDecrease?.(),
          onToggleMinimize: () => setMinimizeOnPlay(value => !value),
          onHide: () => setPanelHidden(true),
          onShow: () => setPanelHidden(false),
          onStartRecord: r.startRecord,
          onStopRecord: r.stopRecord,
          onStartReplay: r.startReplay,
          onStopReplay: r.stopReplay,
          onSaveRecording: r.onSaveRecording,
          onDismissNotice: () => p.onDismissSystemNotice?.(),
        };
      };
      panel = createTeleopPanel({
        parent: owner,
        getActions: actions,
        initial: currentState(),
        // A genuine drag becomes the head-relative offset while following; programmatic moves never come here.
        onMove: position => {
          if (latest.current.trackHeadset) {
            headOffsetFromWorld(camera, position as Vector3, headOffset.current);
          }
        },
      });
      const [x, y, z] = latest.current.position ?? [0, 1.5, -1];
      panel.root.setPosition(x, y, z);
      panelRef.current = panel;
      sentMetrics.current = null;
      touchBridge = createXRTouchBridge({
        root: panel.root.object3D,
        getInput: () => input,
        firstIndex: CONTROLLER_COUNT,
        slotCount: TOUCH_POINTER_COUNT,
      });
      touchBridgeRef.current = touchBridge;
      input = createGooeyInput(panel.root, {
        camera,
        canvas: gl.domElement,
        releaseTarget: window,
        controllerCount: CONTROLLER_COUNT + TOUCH_POINTER_COUNT,
        isPresenting: () => gl.xr.isPresenting,
        aimController,
      });
      inputRef.current = input;
      latest.current.onPanelReady?.();
    };
    setup().catch((error: unknown) => {
      if (!cancelled) {
        latest.current.onError?.(
          `Failed to initialize the control panel: ${error instanceof Error ? error.message : String(error)}`
        );
      }
    });

    return () => {
      cancelled = true;
      gl.xr.removeEventListener('sessionstart', onSessionBoundary);
      gl.xr.removeEventListener('sessionend', onSessionBoundary);
      for (const { controller, onStart, onEnd, onSourceChange } of controllerListeners) {
        controller.removeEventListener('selectstart', onStart);
        controller.removeEventListener('selectend', onEnd);
        controller.removeEventListener('connected', onSourceChange);
        controller.removeEventListener('disconnected', onSourceChange);
      }
      touchBridge?.dispose(); // before the input, so its cancels still reach a live input
      touchBridgeRef.current = null;
      input?.dispose(); // input first, so no press can reach a destroyed panel
      panel?.destroy(); // then the panel, then the batches of the captured owner
      releaseUnusedBatches(owner);
      panelRef.current = null;
      inputRef.current = null;
    };
  }, [gl, scene, camera]);

  // Entering XR hides the panel per the setting and re-arms placement; the placement itself waits for a pose.
  useEffect(() => {
    const entered = (props.isXRMode ?? false) && !previousXRMode.current;
    if (entered) {
      setPanelHidden(props.panelHiddenAtStart ?? false);
      needsInitialPlacement.current = true;
    }
    previousXRMode.current = props.isXRMode ?? false;
  }, [props.isXRMode, props.panelHiddenAtStart]);

  // Only host-observable signal for the in-headset panel's visibility (a world-anchored WebXR
  // scene object, not a DOM element) - lets a host-side watchdog/test tell "panel hidden" apart
  // from "panel missing" instead of both looking like silence.
  useEffect(() => {
    console.debug(`[CloudXRUI] panel visibility: ${panelHidden ? 'hidden' : 'visible'}`);
  }, [panelHidden]);

  // Keep localStorage in sync when the user toggles the option.
  useEffect(() => {
    try {
      localStorage.setItem(MINIMIZE_ON_PLAY_KEY, String(minimizeOnPlay));
    } catch {
      /* storage unavailable: the setting just does not persist */
    }
  }, [minimizeOnPlay]);

  // A settings change refreshes the head-relative default quietly; only an explicit reset moves the panel.
  const layoutDistance = props.controlPanelLayout?.distance;
  const layoutHeight = props.controlPanelLayout?.height;
  const layoutAngle = props.controlPanelLayout?.angleDegrees;
  useEffect(() => {
    configuredOffset(headOffset.current);
  }, [props.controlPanelPosition, layoutDistance, layoutHeight, layoutAngle]);

  // The room-anchored position follows the `position` prop.
  const [roomX, roomY, roomZ] = props.position ?? [0, 1.5, -1];
  useEffect(() => {
    panelRef.current?.root.setPosition(roomX, roomY, roomZ);
  }, [roomX, roomY, roomZ]);

  // Occasional prop changes become in-place updates, or one body rebuild for a structural change.
  useEffect(() => {
    panelRef.current?.setState(currentState());
  });

  // Keyboard: recorder shortcuts (only with recording controls) and R to reset the panel.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      // Unlike a function key, a plain letter can be typed into any of the 2D settings form's
      // text inputs - don't reset the panel out from under someone typing a server IP. A held
      // key or a browser chord (Ctrl+R to reload) is not a shortcut press either.
      if (
        event.repeat ||
        event.ctrlKey ||
        event.altKey ||
        event.metaKey ||
        isEditableKeyboardTarget(event.target)
      ) {
        return;
      }
      // The recorder keys get first refusal, then the panel key; one listener, so the
      // two sets cannot both fire on the same press.
      if (latestShortcut.current(event)) {
        return;
      }
      if (event.key.toLowerCase() !== RESET_PANEL_KEY) {
        return;
      }
      inputRef.current?.cancelAll(); // no held press or drag survives the jump
      resetRef.current(true);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Runs after the recorder (-1001) and CloudXR (-1000) frame callbacks, before R3F renders.
  useFrame((_state, dt) => {
    const panel = panelRef.current;
    if (!panel) {
      return;
    }
    // three refreshes the XR camera only inside render(); do it now so placement sees this
    // frame's head pose. Idempotent per frame.
    if (gl.xr.isPresenting) {
      gl.xr.updateCamera(camera as Parameters<typeof gl.xr.updateCamera>[0]);
    }
    const p = latest.current;
    if (needsInitialPlacement.current) {
      // getViewerPose() may be null for the first frame(s) while tracking initializes; placing from
      // a stale camera and clearing the flag would be permanent, so wait for a real pose.
      if (hasViewerPose()) {
        resetRef.current(false);
        needsInitialPlacement.current = false;
      }
    } else if (p.trackHeadset) {
      const target = worldPositionFromHeadOffset(camera, headOffset.current);
      panel.root.setPosition(target.x, target.y, target.z);
      // Log only once the panel has actually moved a visible amount since the last log line.
      if (
        !lastLoggedWorld.current ||
        lastLoggedWorld.current.distanceTo(target) > TRACKING_LOG_EPSILON_M
      ) {
        logPanelPose(camera, headOffset.current, target);
        lastLoggedWorld.current = target.clone();
      }
    }
    touchBridgeRef.current?.sync(); // new hit-test proxies become XR pointer targets
    inputRef.current?.update(dt);

    // Compact and hidden bodies show no readouts, so skip reading them; a full body refreshes from
    // the current values the next time it is built.
    const { minimizeOnPlay: minimize, panelHidden: hidden } = latestView.current;
    if (!hidden && !(minimize && (p.playInProgress ?? false))) {
      // Compare raw samples first: an unchanged HUD then allocates no metrics object and reaches
      // no slot. Samples that changed while the HUD was hidden differ from the last ones sent, so
      // the first full frame after reopening refreshes them.
      const sent = sentMetrics.current;
      const renderFps = p.renderFps?.value ?? null;
      const poseSendFps = p.poseSendFps?.value ?? null;
      const streamingFps = p.streamingFps?.value ?? null;
      const poseToRenderMs = p.poseToRenderMs?.value ?? null;
      const sessionQuality = p.sessionQuality?.value ?? 0;
      const recordedFrames = latestRecorder.current.recordedFrameCount;
      const streamTestText = p.streamTestText?.value ?? '';
      const streamTestColor = p.streamTestColor?.value ?? '';
      if (
        !sent ||
        !Object.is(renderFps, sent.renderFps) ||
        !Object.is(poseSendFps, sent.poseSendFps) ||
        !Object.is(streamingFps, sent.streamingFps) ||
        !Object.is(poseToRenderMs, sent.poseToRenderMs) ||
        !Object.is(sessionQuality, sent.sessionQuality) ||
        !Object.is(recordedFrames, sent.recordedFrames) ||
        streamTestText !== sent.streamTestText ||
        streamTestColor !== sent.streamTestColor
      ) {
        const next: TeleopMetrics = {
          renderFps,
          poseSendFps,
          streamingFps,
          poseToRenderMs,
          sessionQuality,
          recordedFrames,
          streamTestText,
          streamTestColor,
        };
        sentMetrics.current = next;
        panel.setMetrics(next);
      }
    }
    // The notice text comes from signals; touch the panel only when a string actually changed.
    const title = p.systemNoticeTitleText?.value ?? '';
    const noticeBody = p.systemNoticeBodyText?.value ?? '';
    if (title !== shownNotice.current.title || noticeBody !== shownNotice.current.body) {
      shownNotice.current = { title, body: noticeBody };
      panel.setState({ notice: { ...currentState().notice, title, body: noticeBody } });
    }
  });

  return null;
}
