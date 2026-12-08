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

import { CanvasTexture } from 'three';

import { registerIcon } from '../../gooeyxr/src/index';
import arrowLeftStartOnRectangleSvg from '../icons/arrow-left-start-on-rectangle.svg';
import arrowUturnLeftSvg from '../icons/arrow-uturn-left.svg';
import playCircleSvg from '../icons/play-circle.svg';

/** Pixel size of each icon texture. */
const ICON_PIXELS = 128;

/** Registered names, as referenced by the panel's buttons. */
const ICONS: Record<string, string> = {
  'play-circle': playCircleSvg,
  'arrow-uturn-left': arrowUturnLeftSvg,
  'arrow-left-start-on-rectangle': arrowLeftStartOnRectangleSvg,
};

/** Rasterizes one SVG data URL at a fixed size; the SVGs carry only a viewBox, so size it explicitly. */
function rasterize(url: string): Promise<CanvasTexture> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = ICON_PIXELS;
        const context = canvas.getContext('2d');
        if (!context) {
          throw new Error('No 2D canvas context to rasterize a panel icon.');
        }
        context.drawImage(image, 0, 0, ICON_PIXELS, ICON_PIXELS);
        resolve(new CanvasTexture(canvas));
      } catch (error) {
        reject(error);
      }
    };
    image.onerror = () => reject(new Error('Failed to decode a panel icon.'));
    image.src = url;
  });
}

let registration: Promise<void> | null = null;

/** Registers the panel's icons once, before any control that names one is built. */
export function registerPanelIcons(): Promise<void> {
  registration ??= (async () => {
    // Decode the whole set first; register only when every icon decoded, so a failed attempt
    // registers nothing and a retry cannot overwrite (and leak) earlier registrations.
    const settled = await Promise.allSettled(Object.values(ICONS).map(rasterize));
    const textures = settled.flatMap(result =>
      result.status === 'fulfilled' ? [result.value] : []
    );
    const failed = settled.find(result => result.status === 'rejected');
    if (failed) {
      for (const texture of textures) {
        texture.dispose();
      }
      throw (failed as PromiseRejectedResult).reason;
    }
    Object.keys(ICONS).forEach((name, index) => registerIcon(name, textures[index]!));
  })().catch((error: unknown) => {
    registration = null;
    throw error;
  });
  return registration;
}
