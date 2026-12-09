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

const fs = require('fs');
const path = require('path');
const webpack = require('webpack');
const { merge } = require('webpack-merge');
const common = require('./webpack.common.js');
const { chunkFilename, chunkOptimization } = require('./webpack.chunkNames.js');

// Third-party software inlined into bundle.js whose licenses require the notice to travel with it
// (Inter: OFL 1.1; opentype.js: MIT). Added at the report stage so minification cannot strip it.
const openTypeDir = path.dirname(require.resolve('opentype.js/package.json'));
const bundledNotices = [
  ['Bundled font: Inter', 'gooeyxr/src/text/fontAssets/OFL.txt'],
  ['Bundled library: opentype.js', path.join(openTypeDir, 'LICENSE')],
].map(([title, file]) => {
  const text = fs.readFileSync(path.resolve(__dirname, file), 'utf8');
  return `${title}\n\n${text.trim()}`;
});

module.exports = merge(common, {
  mode: 'production',
  // Remove stale chunks when dependency graph changes between builds.
  output: { clean: true, chunkFilename },
  optimization: chunkOptimization,
  plugins: [
    new webpack.BannerPlugin({
      banner: bundledNotices.join('\n\n'),
      test: /^bundle\.js$/,
      raw: false,
      stage: webpack.Compilation.PROCESS_ASSETS_STAGE_REPORT,
    }),
  ],
});
