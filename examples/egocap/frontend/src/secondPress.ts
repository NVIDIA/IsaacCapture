// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The rule of starting by key: S pressed twice in quick succession.
 *
 * A start, of a take or of a glove calibration or one of its steps, is what a stray key must not do: a take that
 * starts by accident has to be discarded, and a calibration that starts pauses the cameras and tracking. So the
 * key that starts is pressed twice, the second press soon after the first. Stopping and discarding stay one
 * press, and so does a click on the button. The recording page and the calibration tools both go by this one
 * rule, so the two cannot come to differ.
 */
import { useCallback, useEffect, useRef, useState } from "react";

/**
 * What stands where the start key is shown: the key is drawn once, like every other, so the two presses it takes
 * are said in words. `to` is what the pair of presses does.
 */
export function pressTwiceWords(to: string): string {
  return `Press S twice ${to}`;
}

/** What is said at a start button while a first press waits for its second; `to` is what the second press does. */
export function pressAgainWords(to: string): string {
  return `Press S again ${to}`;
}

/** How long after a first press of the start key a second one still counts as its pair. */
export const SECOND_PRESS_MS = 600;

/** What a caller is given to apply the rule to its own start key. */
export interface SecondPress {
  /** Whether a first press is waiting for its second: said beside the start button while it is. */
  waiting: boolean;
  /**
   * Take one press of the start key that passed every guard of the caller's. True when it is the second of a
   * pair, and the caller starts; false for a first press, which starts nothing and begins the wait, and for a
   * press that counts as neither: a held key repeating, or one made while the start is not available.
   */
  press: (event: { repeat: boolean }) => boolean;
}

/**
 * The state of the rule for one start key. `available` is whether the start could be made now, as its button is
 * enabled or not; `of` names what the key would start, where that can change under it. A first press is
 * forgotten when its time runs out, when the start stops being available and when what it would start changes:
 * the second press must find what the first found.
 */
export function useSecondPress(available: boolean, of = ""): SecondPress {
  const [waiting, setWaiting] = useState(false);
  // The same fact for the key listener, which outlives the render that added it, and the timer that ends the wait.
  const first = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const able = useRef(available);
  useEffect(() => {
    able.current = available;
  });
  /** Forget a first press. */
  const forget = useCallback(() => {
    clearTimeout(timer.current);
    first.current = false;
    setWaiting(false);
  }, []);
  // Whatever changes what a second press would do cancels the first; so does leaving the page.
  useEffect(() => forget, [available, of, forget]);
  const press = useCallback(
    (event: { repeat: boolean }) => {
      // A key held down sends presses of its own: none of them is the operator's second press.
      if (event.repeat || !able.current) return false;
      if (first.current) {
        forget();
        return true;
      }
      first.current = true;
      setWaiting(true);
      timer.current = setTimeout(forget, SECOND_PRESS_MS);
      return false;
    },
    [forget],
  );
  return { waiting, press };
}
