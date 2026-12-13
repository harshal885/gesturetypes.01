/* Loads libraries from ./vendor (offline build) and falls back to CDN (online build). */
const LIBS = [
  ['vendor/react.production.min.js', 'https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js'],
  ['vendor/react-dom.production.min.js', 'https://cdn.jsdelivr.net/npm/react-dom@18.3.1/umd/react-dom.production.min.js'],
  ['vendor/htm.js', 'https://cdn.jsdelivr.net/npm/htm@3.1.1/dist/htm.js'],
  ['vendor/tailwind.js', 'https://cdn.tailwindcss.com/3.4.17'],
  ['classifier.js', null],
];
const load = src => new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error(src)); document.head.appendChild(s); });
(async () => {
  try {
    for (const [local, cdn] of LIBS) { try { await load(local); } catch (e) { if (!cdn) throw e; await load(cdn); } }
    await import('./app.js');
  } catch (e) {
    document.getElementById('root').innerHTML = '<p style="padding:2rem;color:#f88;font-family:sans-serif">Could not load ' + e.message + '.<br>Connect to the internet once, or run <code>python setup_offline.py</code> for the offline build.</p>';
  }
})();
if ('serviceWorker' in navigator && location.protocol !== 'file:') navigator.serviceWorker.register('sw.js').catch(() => {});
