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

import {
  detectBrowserDeviceProfileId,
  DEVICE_PROFILES,
  getDeviceProfile,
  resolveDeviceProfileId,
} from './DeviceProfiles';

describe('device profile defaults', () => {
  it('enables automatic refresh only for the PICO 4 Ultra profile', () => {
    for (const profile of Object.values(DEVICE_PROFILES)) {
      expect(profile.autoRefreshMode ?? 'never').toBe(
        profile.id === 'pico4ultra' ? 'any' : 'never'
      );
    }
  });

  it('loads the saved PICO Space Pro profile with HTTPS and 90 FPS streaming', () => {
    const profile = getDeviceProfile(resolveDeviceProfileId('picospacepro'));

    expect(profile.id).toBe('picospacepro');
    expect(profile.connection?.httpsRequired).toBe(true);
    expect(profile.web).toEqual(DEVICE_PROFILES.pico4ultra.web);
    expect(profile.cloudxr?.deviceFrameRate).toBe(90);
  });

  it('defaults the PICO 4 Ultra to 72 FPS', () => {
    expect(getDeviceProfile('pico4ultra').cloudxr?.deviceFrameRate).toBe(72);
  });

  it('keeps every profile bitrate within the 100 Mbps StreamSDK ceiling', () => {
    for (const profile of Object.values(DEVICE_PROFILES)) {
      const kbps = profile.cloudxr?.maxStreamingBitrateKbps;
      if (kbps !== undefined) {
        expect(kbps).toBeLessThanOrEqual(100000);
      }
    }
  });
});

describe('PICO browser profile detection', () => {
  const userAgent = 'Mozilla/5.0 (Linux; Android 14; K) Chrome/125.0.0.0 PicoBrowser/4.0';

  it.each([
    ['PICO Space Pro', 'picospacepro'],
    ['PICO 4 Ultra', 'pico4ultra'],
    ['', 'pico4ultra'],
  ])('uses the browser model hint %j to select %s', async (model, expected) => {
    const getHighEntropyValues = jest.fn().mockResolvedValue({ model });

    await expect(
      detectBrowserDeviceProfileId({ userAgent, userAgentData: { getHighEntropyValues } })
    ).resolves.toBe(expected);
    expect(getHighEntropyValues).toHaveBeenCalledWith(['model']);
  });

  it('keeps the 4 Ultra fallback when the browser withholds its model', async () => {
    const getHighEntropyValues = jest.fn().mockRejectedValue(new Error('Model unavailable'));

    await expect(
      detectBrowserDeviceProfileId({ userAgent, userAgentData: { getHighEntropyValues } })
    ).resolves.toBe('pico4ultra');
    await expect(detectBrowserDeviceProfileId({ userAgent })).resolves.toBe('pico4ultra');
  });
});
