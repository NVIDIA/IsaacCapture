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
  fill: unknown = null;
  color: unknown = null;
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
  render = jest.fn();
  checked = false;

  constructor(
    readonly kind: string,
    text = ''
  ) {
    this.text = text;
    this.label = { text };
    FakeNode.all.push(this);
  }

  private add(kind: string, text?: unknown): FakeNode {
    return new FakeNode(kind, typeof text === 'string' ? text : '');
  }
  addContainer() {
    return this.add('container');
  }
  addPanel() {
    return this.add('panel');
  }
  addText(t: string) {
    return this.add('text', t);
  }
  addTextBlock(t: string) {
    return this.add('textBlock', t);
  }
  addDynamicText() {
    return this.add('dynamicText');
  }
  addButton(t: string) {
    return this.add('button', t);
  }
  addCheckbox(t: string) {
    return this.add('checkbox', t);
  }
  destroy() {}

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

  test('a notice level change in compact view recolors in place and keeps the held Reset button', () => {
    const panel = make();
    const reset = nodes('button', 'Reset');
    expect(reset).toHaveLength(1);
    const banner = nodes('panel')[0]!;
    const title = nodes('textBlock', 'Heads up')[0]!;
    const built = FakeNode.all.length;

    panel.setState({ notice: { ...initial.notice, level: 'info' } });

    expect(FakeNode.all).toHaveLength(built);
    expect(nodes('button', 'Reset')).toEqual(reset);
    expect(banner.setFillColor).toHaveBeenCalledTimes(1);
    expect((banner.fill as { getHexString(): string }).getHexString()).toBe('0a2d50');
    expect(title.setColor).toHaveBeenCalledWith('#90caf9');
  });

  test('a notice level change does not touch the banner when the level is unchanged', () => {
    const panel = make();
    const banner = nodes('panel')[0]!;
    panel.setState({ notice: { ...initial.notice, body: 'Updated body' } });
    expect(banner.setFillColor).not.toHaveBeenCalled();
  });

  test('toggling notice.visible rebuilds the body', () => {
    const panel = make();
    const reset = nodes('button', 'Reset');
    const built = FakeNode.all.length;

    panel.setState({ notice: { ...initial.notice, visible: false } });

    expect(FakeNode.all.length).toBeGreaterThan(built);
    expect(nodes('button', 'Reset')).toHaveLength(2);
    expect(nodes('button', 'Reset')[0]).toBe(reset[0]);
    // The rebuilt compact body has no banner.
    expect(nodes('button', 'X')).toHaveLength(1);
  });
});
