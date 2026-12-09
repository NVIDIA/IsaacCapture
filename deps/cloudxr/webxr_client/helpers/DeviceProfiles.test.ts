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

import { DEVICE_PROFILES, getDeviceProfile, resolveDeviceProfileId } from './DeviceProfiles';

describe('device profile defaults', () => {
  it('refreshes every PICO session, including errors, and leaves other profiles off', () => {
    for (const profile of Object.values(DEVICE_PROFILES)) {
      expect(profile.autoRefreshMode ?? 'never').toBe(
        profile.id === 'pico4ultra' || profile.id === 'picospacepro' ? 'any' : 'never'
      );
    }
  });

  it('loads the saved PICO Space Pro profile with the PICO connection and streaming defaults', () => {
    const profile = getDeviceProfile(resolveDeviceProfileId('picospacepro'));

    expect(profile.id).toBe('picospacepro');
    expect(profile.connection?.httpsRequired).toBe(true);
    expect(profile.web).toEqual(DEVICE_PROFILES.pico4ultra.web);
    expect(profile.cloudxr).toEqual(DEVICE_PROFILES.pico4ultra.cloudxr);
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
