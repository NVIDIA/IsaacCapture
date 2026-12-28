/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Container } from './Container.js';

/**
 * Fills one view's body. It runs on each switch to that view, with an empty body Container to add
 * nodes to; keep references to those nodes in the caller and replace them at the start of the
 * builder, since the previous body (and everything in it) is gone by then.
 */
export type ViewBuilder = (body: Container) => void;

/**
 * A set of named views (for example `full`, `compact` and `hidden`) that share one Container, so
 * the Container's own pose, fill and drag handle stay put while the content swaps. Only the
 * current view's nodes exist: switching destroys the old body, which frees its batch slots and
 * hit targets and abandons any press still held on it, then builds the new one.
 *
 * @category Nodes
 */
export class ViewSet<Name extends string = string> {
  private body: Container | null = null;
  private currentName: Name;
  private destroyed = false;

  /** @internal Built by `Container.addViews`, not directly. */
  constructor(
    private readonly host: Container,
    private readonly builders: Readonly<Record<string, ViewBuilder>>,
    initial: Name
  ) {
    ViewSet.requireBuilder(builders, initial);
    this.currentName = initial;
    this.build();
  }

  /** Throws unless `name` is one of the builders' own keys (inherited names such as `toString` are not views). */
  private static requireBuilder(
    builders: Readonly<Record<string, ViewBuilder>>,
    name: string
  ): void {
    // Own-property check so prototype members cannot pass as views.
    if (!Object.hasOwn(builders, name) || typeof builders[name] !== 'function') {
      throw new Error(`Unknown view "${name}".`);
    }
  }

  /** The name of the view currently shown. */
  get current(): Name {
    return this.currentName;
  }

  /**
   * Switches to `name`. Selecting the view that is already current does nothing (unless a failed
   * switch left no body, in which case it rebuilds), so it is free to call every frame or from derived state.
   *
   * @param name - A key of the builders passed to `addViews`.
   * @throws If `name` has no builder.
   */
  set(name: Name): void {
    // A failed switch leaves no body, so the same name is only a no-op while a body is live.
    if (this.destroyed || (name === this.currentName && this.body)) return;
    ViewSet.requireBuilder(this.builders, name);
    this.build(name);
    this.currentName = name;
  }

  /** Rebuilds the current view from its builder, for a change in what it should contain. */
  rebuild(): void {
    if (!this.destroyed) this.build();
  }

  /** Destroys the current body; later calls do nothing. The host Container is left alone. */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.body?.destroy();
    this.body = null;
  }

  /**
   * Replaces the body with a fresh one filled by `name`'s builder (default: the current view), then
   * lays the host out once. If the builder throws, the partial body is destroyed and the error
   * rethrown, leaving no body and the previous current name so the same call can be retried.
   */
  private build(name: Name = this.currentName): void {
    // Destroy first so the old nodes' slots, hit targets and presses are gone before new ones exist.
    this.body?.destroy();
    this.body = null;
    const body = this.host.addContainer({ direction: 'column', align: 'center' });
    try {
      this.builders[name](body);
    } catch (error) {
      // A half-built body must not stay attached or hittable.
      body.destroy();
      this.host.render();
      throw error;
    }
    this.body = body;
    this.host.render();
  }
}
