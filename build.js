import { mkdir, copyFile } from 'node:fs/promises';
await mkdir('dist', { recursive: true });
for (const file of ['index.html','style.css','noise.js','visualization.js','app.js','model.js','worker.js','gpu.js','reaction-model.js','reaction-gpu.js']) await copyFile(file, `dist/${file}`);
console.log('Static production files written to dist/');
