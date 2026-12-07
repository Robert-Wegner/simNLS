import { mkdir, copyFile } from 'node:fs/promises';

await mkdir('spinor/dist', { recursive: true });

for (const file of [
  'index.html',
  'style.css',
  'app.js',
  'model.js',
  'initial.js',
  'gpu.js',
  'shaders.js',
  'h24-shaders.js',
  'h30-shaders.js',
  'c28-shaders.js',
  'c36-shaders.js',
  'c44p-model.js',
  'c44p-shaders.js'
]) {
  await copyFile(`spinor/${file}`, `spinor/dist/${file}`);
}

console.log('Spinor NLS production files written to spinor/dist/');
