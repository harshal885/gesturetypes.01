/* GestureType service worker: makes the app installable and usable offline.
   Stale-while-revalidate for everything except /api/. After one online visit (or after running
   setup_offline.py) the whole app, MediaPipe wasm and hand model work without internet. */
const V = 'gt-v2';
const SHELL = ['./', 'index.html', 'loader.js', 'classifier.js', 'app.js', 'manifest.webmanifest', 'logo.svg', 'icons/icon-192.png', 'icons/icon-512.png'];
// Optional heavy files: cached in the background so the app also works offline after the first online visit.
const MPB = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const EXTRA = ['https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js', 'https://cdn.jsdelivr.net/npm/react-dom@18.3.1/umd/react-dom.production.min.js',
  'https://cdn.jsdelivr.net/npm/htm@3.1.1/dist/htm.js', 'https://cdn.tailwindcss.com/3.4.17', MPB + '/vision_bundle.mjs', MPB + '/wasm/vision_wasm_internal.js', MPB + '/wasm/vision_wasm_internal.wasm',
  MPB + '/wasm/vision_wasm_nosimd_internal.js', MPB + '/wasm/vision_wasm_nosimd_internal.wasm',
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  'vendor/react.production.min.js', 'vendor/react-dom.production.min.js', 'vendor/htm.js', 'vendor/tailwind.js', 'vendor/mediapipe/vision_bundle.mjs',
  'vendor/mediapipe/wasm/vision_wasm_internal.js', 'vendor/mediapipe/wasm/vision_wasm_internal.wasm', 'vendor/mediapipe/wasm/vision_wasm_nosimd_internal.js',
  'vendor/mediapipe/wasm/vision_wasm_nosimd_internal.wasm', 'vendor/mediapipe/hand_landmarker.task'];
self.addEventListener('install', e => e.waitUntil(caches.open(V).then(async c => {
  await c.addAll(SHELL);
  await Promise.all(EXTRA.map(u => c.add(u).catch(() => {}))); // missing/blocked files are simply skipped
}).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const r = e.request;
  if (r.method !== 'GET' || new URL(r.url).pathname.startsWith('/api/')) return;
  e.respondWith(caches.match(r).then(hit => {
    const net = fetch(r).then(res => {
      if (res && res.ok && res.status === 200) { const cp = res.clone(); caches.open(V).then(c => c.put(r, cp)).catch(() => {}); }
      return res;
    }).catch(() => hit || new Response('Offline and not cached yet. Connect once to download the app files.', { status: 503 }));
    return hit || net;
  }));
});
