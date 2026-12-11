/** @jest-environment jsdom */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { act } from 'react';
import { createRoot, Root } from 'react-dom/client';

// Everything that needs WebGL, WebXR or the CloudXR runtime is replaced by a stub; the stubs capture the
// callbacks App passes down so a test can drive the panel and the stream directly.
const mockCaptured: {
  onStatusChange?: (connected: boolean, status: string) => void;
  onError?: (message: string) => void;
  onPanelReady?: () => void;
  onStreamError?: (message: string) => void;
} = {};

jest.mock('@preact/signals-react', () => ({
  signal: <T,>(value: T) => ({ value }),
  computed: <T,>(fn: () => T) => ({
    get value() {
      return fn();
    },
  }),
}));
jest.mock('uuid', () => ({ v5: () => 'test-uuid' }));
jest.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children?: unknown }) => children ?? null,
  useFrame: () => {},
  useThree: () => ({}),
}));
jest.mock('@react-three/xr', () => ({
  createXRStore: () => ({
    getState: () => ({ mode: null, session: null, error: null }),
    subscribe: () => () => {},
    setController: () => {},
    enterAR: async () => {},
    enterVR: async () => {},
  }),
  noEvents: {},
  PointerEvents: () => null,
  XR: ({ children }: { children?: unknown }) => children ?? null,
  XROrigin: () => null,
  useXR: () => null,
}));
jest.mock('@helpers/react/CloudXRComponent', () => ({
  __esModule: true,
  default: (props: {
    onStatusChange: (connected: boolean, status: string) => void;
    onError: (message: string) => void;
  }) => {
    mockCaptured.onStatusChange = props.onStatusChange;
    mockCaptured.onStreamError = props.onError;
    return null;
  },
}));
jest.mock('./CloudXRUI', () => ({
  __esModule: true,
  default: (props: { onError: (message: string) => void; onPanelReady: () => void }) => {
    mockCaptured.onError = props.onError;
    mockCaptured.onPanelReady = props.onPanelReady;
    return null;
  },
}));
jest.mock('@helpers/react/SimpleEnvironment', () => ({ SimpleEnvironment: () => null }));
jest.mock('./RecorderComponent', () => ({ RecorderComponent: () => null }));
jest.mock('./TraceVisualization', () => ({ TraceVisualization: () => null }));
jest.mock('./SuppressWebGLRendererWhenHeadless', () => ({
  SuppressWebGLRendererWhenHeadless: () => null,
}));
jest.mock('./syntheticXR/SyntheticXRPanel', () => ({
  SyntheticXRPanel: () => null,
  SyntheticXRFrameObserver: () => null,
}));
jest.mock('./RecorderContext', () => ({
  RecorderProvider: ({ children }: { children?: unknown }) => children ?? null,
  useRecorder: () => ({
    recorder: { mode: 'idle', adaptTrackingFrame: (frame: unknown) => frame },
    onLoadRecording: () => {},
    setReplayPacing: () => {},
  }),
}));
jest.mock('@helpers/LoadIWER', () => ({
  loadIWERIfNeeded: async () => ({ supportsImmersive: true, iwerLoaded: false }),
}));
jest.mock('@helpers/BrowserCapabilities', () => ({
  ...jest.requireActual('@helpers/BrowserCapabilities'),
  checkCapabilities: async () => ({ success: true, failures: [], warnings: [] }),
}));

import App from './App';
import { CloudXR2DUI } from './CloudXR2DUI';

const sessionKey = 'cxr.isaac.lastSessionError';
const panelKey = 'cxr.isaac.panelSetupError';
const panelFailure = 'Teleop panel setup failed: font could not be loaded';
const streamFailure = 'CloudXR session stopped: Connection failed (Error code: 0xC0F2220F)';

describe('App panel error handling', () => {
  let root: Root;
  const text = () => document.getElementById('errorMessageText')!.textContent;
  const shown = () => document.getElementById('errorMessageBox')!.classList.contains('show');

  async function mount() {
    root = createRoot(document.createElement('div'));
    await act(async () => {
      root.render(<App />);
    });
    expect(mockCaptured.onError).toBeDefined();
    expect(mockCaptured.onStatusChange).toBeDefined();
  }

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    jest.spyOn(console, 'info').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    jest.spyOn(console, 'error').mockImplementation(() => {});
    document.documentElement.innerHTML = readFileSync(join(__dirname, 'index.html'), 'utf8');
    for (const key of Object.keys(mockCaptured)) {
      delete mockCaptured[key as keyof typeof mockCaptured];
    }
  });

  afterEach(() => {
    act(() => root.unmount());
    sessionStorage.clear();
    localStorage.clear();
    jest.restoreAllMocks();
  });

  test('selects Space Pro from the browser model hint during startup', async () => {
    jest
      .spyOn(navigator, 'userAgent', 'get')
      .mockReturnValue('Mozilla/5.0 (Linux; Android 14; K) Chrome/125.0.0.0 PicoBrowser/4.0');
    Object.defineProperty(navigator, 'userAgentData', {
      configurable: true,
      value: { getHighEntropyValues: async () => ({ model: 'PICO Space Pro' }) },
    });

    try {
      await mount();
      expect((document.getElementById('deviceProfile') as HTMLSelectElement).value).toBe(
        'picospacepro'
      );
    } finally {
      Reflect.deleteProperty(navigator, 'userAgentData');
    }
  });

  test('a recovered panel clears the restored panel error and its stored key after a reload', async () => {
    sessionStorage.setItem(sessionKey, panelFailure);
    sessionStorage.setItem(panelKey, panelFailure);
    await mount();
    expect(text()).toBe(panelFailure);
    expect(shown()).toBe(true);

    act(() => mockCaptured.onPanelReady!());

    expect(shown()).toBe(false);
    expect(sessionStorage.getItem(sessionKey)).toBeNull();
    expect(sessionStorage.getItem(panelKey)).toBeNull();
  });

  test('a restored stream error is kept when a panel error arrives and the panel error shows once Connected', async () => {
    sessionStorage.setItem(sessionKey, streamFailure);
    await mount();
    expect(text()).toBe(streamFailure);

    act(() => mockCaptured.onError!(panelFailure));

    expect(text()).toBe(streamFailure);
    expect(shown()).toBe(true);
    expect(sessionStorage.getItem(sessionKey)).toBe(streamFailure);
    expect(sessionStorage.getItem(panelKey)).toBe(panelFailure);

    act(() => mockCaptured.onStatusChange!(true, 'Connecting'));
    expect(text()).toBe(streamFailure);

    act(() => mockCaptured.onStatusChange!(true, 'Connected'));
    expect(text()).toBe(panelFailure);
    expect(shown()).toBe(true);
    expect(sessionStorage.getItem(sessionKey)).toBe(panelFailure);
  });

  test('panel ready does not clear a stream error that is showing', async () => {
    sessionStorage.setItem(sessionKey, streamFailure);
    await mount();
    act(() => mockCaptured.onError!(panelFailure));

    act(() => mockCaptured.onPanelReady!());

    expect(text()).toBe(streamFailure);
    expect(shown()).toBe(true);
    expect(sessionStorage.getItem(sessionKey)).toBe(streamFailure);
    expect(sessionStorage.getItem(panelKey)).toBeNull();
  });

  describe('after a panel setup failure and a switch to headless', () => {
    // Headless hides the panel, so the panel can only have failed while the flag was still off:
    // each test mounts with it off, lets the panel fail, then flips it before Connected.
    let headless = false;
    beforeEach(() => {
      headless = false;
      const real = CloudXR2DUI.prototype.getConfiguration;
      jest.spyOn(CloudXR2DUI.prototype, 'getConfiguration').mockImplementation(function (
        this: CloudXR2DUI
      ) {
        return { ...real.call(this), headless };
      });
    });

    test('headless does not restore the panel error to the banner or storage on Connected', async () => {
      await mount();
      act(() => mockCaptured.onError!(panelFailure));
      headless = true;
      expect(sessionStorage.getItem(panelKey)).toBe(panelFailure);

      act(() => mockCaptured.onStatusChange!(true, 'Connecting'));
      act(() => mockCaptured.onStatusChange!(true, 'Connected'));

      expect(shown()).toBe(false);
      expect(sessionStorage.getItem(sessionKey)).toBeNull();
      expect(sessionStorage.getItem(panelKey)).toBeNull();
    });

    test('headless leaves stream error reporting unaffected', async () => {
      await mount();
      act(() => mockCaptured.onError!(panelFailure));
      headless = true;
      act(() => mockCaptured.onStatusChange!(true, 'Connected'));

      act(() => mockCaptured.onStreamError!(streamFailure));

      expect(text()).toBe(streamFailure);
      expect(shown()).toBe(true);
      expect(sessionStorage.getItem(sessionKey)).toBe(streamFailure);
      expect(sessionStorage.getItem(panelKey)).toBeNull();
    });

    test('not headless still shows the panel error once Connected', async () => {
      await mount();
      act(() => mockCaptured.onError!(panelFailure));
      act(() => mockCaptured.onStatusChange!(true, 'Connected'));

      expect(text()).toBe(panelFailure);
      expect(shown()).toBe(true);
      expect(sessionStorage.getItem(sessionKey)).toBe(panelFailure);
      expect(sessionStorage.getItem(panelKey)).toBe(panelFailure);
    });
  });
});
