// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const { test, expect } = require('@playwright/test');
const fs = require('fs');
const os = require('os');
const path = require('path');
const webpack = require('webpack');

let output;
test.beforeAll(async () => {
  output = fs.mkdtempSync(path.join(os.tmpdir(), 'controller-video-mask-'));
  await new Promise((resolve, reject) => {
    const compiler = webpack({
      mode: 'development',
      entry: path.resolve(__dirname, '../mock/ControllerVideoMaskTest.ts'),
      // Inline test scripts have no URL for webpack's automatic publicPath discovery.
      output: { path: output, filename: 'test.js', publicPath: '' },
      resolve: { extensions: ['.ts', '.js'] },
      module: {
        rules: [{ test: /\.ts$/, use: { loader: 'ts-loader', options: { transpileOnly: true } } }],
      },
    });
    compiler.run((error, stats) => {
      compiler.close(() => {});
      if (error || stats.hasErrors()) reject(error || new Error(stats.toString()));
      else resolve();
    });
  });
});
test.afterAll(() => fs.rmSync(output, { recursive: true, force: true }));

for (const projectionLayer of [false, true]) {
  for (const samples of [0, 4]) {
    for (const gltfController of [false, true, 'ray']) {
      test(`video masks controllers per pixel in both eyes (${samples} samples, GLTF=${gltfController}, projection=${projectionLayer})`, async ({
        page,
      }) => {
        page.on('pageerror', error => console.error(error));
        await page.setContent('<canvas></canvas>');
        await page.addScriptTag({ path: path.join(output, 'test.js') });
        const result = await page.evaluate(
          ({ samples, gltfController, projectionLayer }) =>
            window.runControllerVideoMaskTest(samples, gltfController, projectionLayer),
          { samples, gltfController, projectionLayer }
        );
        const red = [255, 0, 0, 255];
        const blue = [0, 0, 255, 255];
        expect(result.before).toEqual([red, red, red, red, red]);
        expect(result.sameMeshConstructor).toBe(gltfController !== true);
        expect(result.after).toEqual([blue, red, red, blue, red]);
        expect(result.ui).toEqual([[0, 255, 0, 255]]);
        expect(result.noVideoAfterVideo).toEqual([red, red, red, red, red]);
        expect(result.videoResumed).toEqual(result.after);
        expect(result.resize).toEqual(result.after);
        expect(result.width).toBe(320);
        expect(result.reset).toBe(false);
        expect(result.error).toBe(0);
      });
    }
  }
}
