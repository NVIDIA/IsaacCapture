/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Gooey needs WebGL, so the container tree is replaced by a recording fake. Only the calls the panel makes
// are modelled: every add* returns a node that remembers its kind and the label or text it was given.
class FakeNode {
  static all: FakeNode[] = [];
  text = '';
  label = { text: '' };
  // Creation params, which a layout repaints from; setFillColor/setColor override them until then.
  readonly createdFill: unknown;
  readonly createdColor: unknown;
  fill: unknown;
  color: unknown;
  parent: FakeNode | null = null;
  children: FakeNode[] = [];
  destroyed = false;
  setFillColor = jest.fn((c: unknown) => {
    this.fill = c;
  });
  setColor = jest.fn((c: unknown) => {
    this.color = c;
  });
  setText = jest.fn((t: string) => {
    this.text = t;
  });
  setEnabled = jest.fn();
  set = jest.fn();
  // A layout resets every live node's fill and color to its creation params, as Gooey's does.
  render = jest.fn(() => {
    for (const n of FakeNode.all) {
      if (n.destroyed) continue;
      n.fill = n.createdFill;
      n.color = n.createdColor;
    }
  });
  checked = false;

  constructor(
    readonly kind: string,
    text = '',
    params?: { backgroundColor?: unknown; color?: unknown }
  ) {
    this.text = text;
    this.label = { text };
    this.createdFill = this.fill = params?.backgroundColor ?? null;
    this.createdColor = this.color = params?.color ?? null;
    FakeNode.all.push(this);
  }

  private add(kind: string, text?: unknown, params?: unknown): FakeNode {
    const node = new FakeNode(
      kind,
      typeof text === 'string' ? text : '',
      (params ?? (typeof text === 'object' ? text : undefined)) as never
    );
    node.parent = this;
    this.children.push(node);
    return node;
  }
  addContainer(params?: unknown) {
    return this.add('container', params);
  }
  addPanel(params?: unknown) {
    return this.add('panel', params);
  }
  addText(t: string, params?: unknown) {
    return this.add('text', t, params);
  }
  addTextBlock(t: string, params?: unknown) {
    return this.add('textBlock', t, params);
  }
  addDynamicText() {
    return this.add('dynamicText');
  }
  addButton(t: string, params?: unknown) {
    return this.add('button', t, params);
  }
  addCheckbox(t: string) {
    return this.add('checkbox', t);
  }
  destroy() {
    this.destroyed = true;
    this.parent?.children.splice(this.parent.children.indexOf(this), 1);
    this.parent = null;
  }

  addViews(builders: Record<string, (c: FakeNode) => void>, initial: string) {
    const views: {
      current: string;
      set: jest.Mock;
      rebuild: jest.Mock;
      destroy: jest.Mock;
    } = {
      current: initial,
      set: jest.fn((name: string) => {
        views.current = name;
        builders[name]!(new FakeNode('container'));
      }),
      rebuild: jest.fn((): void => builders[views.current]!(new FakeNode('container'))),
      destroy: jest.fn(),
    };
    builders[initial]!(new FakeNode('container'));
    return views;
  }
}

jest.mock('../../gooeyxr/src/index', () => ({
  createContainer: () => new FakeNode('root'),
}));

import { createTeleopPanel, type TeleopActions, type TeleopState } from './teleopPanel';

const initial: TeleopState = {
  view: 'compact',
  serverAddress: '10.0.0.1',
  sessionStatus: 'Connected',
  playLabel: 'Play',
  playInProgress: false,
  countdownSeconds: 3,
  countdownDisabled: false,
  minimizeOnPlay: false,
  showRecordingControls: false,
  recorderMode: 'idle',
  recordingInterrupted: false,
  savedRecording: false,
  notice: { visible: true, level: 'warning', title: 'Heads up', body: 'Something happened' },
};

describe('teleop panel notice updates', () => {
  const nodes = (kind: string, text?: string) =>
    FakeNode.all.filter(n => n.kind === kind && (text === undefined || n.label.text === text));

  function make(state: TeleopState = initial) {
    const actions = {} as TeleopActions;
    const panel = createTeleopPanel({
      parent: {} as never,
      getActions: () => actions,
      initial: state,
    });
    return panel;
  }

  beforeEach(() => {
    FakeNode.all = [];
  });

  const hex = (c: unknown) =>
    (typeof c === 'string' ? c : (c as { getHexString(): string }).getHexString()).replace('#', '');
  const live = (kind: string, text?: string) => nodes(kind, text).filter(n => !n.destroyed);
  // Banners are the panels created with a notice palette fill; the full view has other panels.
  const banners = () =>
    live('panel').filter(n => ['503c00', '0a2d50'].includes(hex(n.createdFill)));
  const slotOf = (n: FakeNode) => n.parent!;
  const clearCalls = () => {
    for (const n of FakeNode.all) {
      n.setFillColor.mockClear();
      n.setColor.mockClear();
    }
  };

  test('a notice level change in compact view recolors in place and keeps the held Reset button', () => {
    const panel = make();
    const reset = nodes('button', 'Reset');
    expect(reset).toHaveLength(1);
    const banner = banners()[0]!;
    const title = nodes('textBlock', 'Heads up')[0]!;
    const built = FakeNode.all.length;
    clearCalls();

    panel.setState({ notice: { ...initial.notice, level: 'info' } });

    expect(FakeNode.all).toHaveLength(built);
    expect(nodes('button', 'Reset')).toEqual(reset);
    expect(banner.setFillColor).toHaveBeenCalledTimes(1);
    expect((banner.fill as { getHexString(): string }).getHexString()).toBe('0a2d50');
    expect(title.setColor).toHaveBeenCalledWith('#90caf9');
  });

  test('a body-only notice update leaves the banner on its current palette', () => {
    const panel = make();
    const banner = banners()[0]!;
    panel.setState({ notice: { ...initial.notice, body: 'Updated body' } });
    expect(hex(banner.fill)).toBe('503c00');
  });

  test('a notice level change survives a later layout', () => {
    const panel = make();
    const banner = banners()[0]!;
    const title = nodes('textBlock', 'Heads up')[0]!;
    panel.setState({ notice: { ...initial.notice, level: 'info' } });
    expect(hex(banner.fill)).toBe('0a2d50');

    // A new title relayouts; the layout resets fills to their creation params (the warning palette).
    clearCalls();
    panel.setState({ notice: { ...initial.notice, level: 'info', title: 'Later title' } });

    expect(hex(banner.fill)).toBe('0a2d50');
    expect(banner.setFillColor).toHaveBeenCalled();
    expect(hex(banner.setFillColor.mock.calls.at(-1)![0])).toBe('0a2d50');
    expect(title.setColor).toHaveBeenLastCalledWith('#90caf9');
    expect(title.color).toBe('#90caf9');
  });

  test('a notice level change survives a later layout in the full view', () => {
    const panel = make({ ...initial, view: 'full' });
    const banner = banners()[0]!;
    const title = nodes('textBlock', 'Heads up')[0]!;
    panel.setState({ notice: { ...initial.notice, level: 'info' } });

    panel.setState({ sessionStatus: 'Reconnecting' });
    panel.setState({ notice: { ...initial.notice, level: 'info', title: 'Later title' } });

    expect(hex(banner.fill)).toBe('0a2d50');
    expect(title.color).toBe('#90caf9');
  });

  test('toggling notice.visible rebuilds the full body', () => {
    const panel = make({ ...initial, view: 'full' });
    const built = FakeNode.all.length;
    expect(banners()).toHaveLength(1);

    panel.setState({ notice: { ...initial.notice, visible: false } });

    expect(FakeNode.all.length).toBeGreaterThan(built);
    // The fake rebuild builds a fresh body without destroying the old nodes: the old banner is
    // still there and the new body has none, so a banner count of one means no new banner.
    expect(banners()).toHaveLength(1);
  });

  describe.each([
    ['compact', 'Reset'],
    ['hidden', 'Show'],
  ] as const)('notice visibility in the %s view', (view, label) => {
    test('hiding the notice removes the banner from its slot and keeps the button node', () => {
      const panel = make({ ...initial, view });
      const button = nodes('button', label)[0]!;
      const banner = banners()[0]!;
      const slot = slotOf(banner);
      const built = FakeNode.all.length;

      panel.setState({ notice: { ...initial.notice, visible: false } });

      expect(FakeNode.all).toHaveLength(built);
      expect(nodes('button', label)).toEqual([button]);
      expect(button.destroyed).toBe(false);
      expect(button.setEnabled).not.toHaveBeenCalledWith(false);
      expect(banner.destroyed).toBe(true);
      expect(slot.children).not.toContain(banner);
      expect(banners()).toHaveLength(0);
    });

    test('showing the notice again adds a banner in the slot with the current palette', () => {
      const panel = make({ ...initial, view });
      const button = nodes('button', label)[0]!;
      const slot = slotOf(banners()[0]!);
      panel.setState({ notice: { ...initial.notice, visible: false } });

      panel.setState({
        notice: { ...initial.notice, visible: true, level: 'info', title: 'Back' },
      });

      const [banner] = banners();
      expect(banners()).toHaveLength(1);
      expect(slotOf(banner!)).toBe(slot);
      expect(nodes('button', label)).toEqual([button]);
      expect(button.destroyed).toBe(false);
      expect(hex(banner!.fill)).toBe('0a2d50');
      expect(live('textBlock', 'Back')[0]!.color).toBe('#90caf9');
    });
  });
});
