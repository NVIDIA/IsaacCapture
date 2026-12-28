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

// Licenses and notices that must travel with the code inlined into bundle.js, the only file the host-client
// sync copies: GooeyXR (Apache-2.0 with NOTICE), Inter (OFL 1.1), opentype.js (MIT) and the tiny-inflate
// decompressor that opentype.js's distribution embeds (MIT). Added at the report stage so minification
// cannot strip them.
const openTypeDir = path.dirname(require.resolve('opentype.js/package.json'));

// opentype.js's distribution embeds tiny-inflate@1.0.3 without its notice, and the package is not installed
// here to read it from, so the notice is kept verbatim.
const tinyInflateNotice = `MIT License

Copyright (c) 2015-present Devon Govett

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;

const readNotice = file => fs.readFileSync(path.resolve(__dirname, file), 'utf8').trim();
const bundledNotices = [
  ['GooeyXR', `${readNotice('gooeyxr/NOTICE')}\n\n${readNotice('gooeyxr/LICENSE')}`],
  ['Bundled font: Inter', readNotice('gooeyxr/src/text/fontAssets/OFL.txt')],
  ['Bundled library: opentype.js', readNotice(path.join(openTypeDir, 'LICENSE'))],
  ['Bundled library: tiny-inflate (inside opentype.js)', tinyInflateNotice],
].map(([title, text]) => `${title}\n\n${text}`);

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
