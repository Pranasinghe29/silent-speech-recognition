const CACHE_NAME = 'ssr-app-shell-v6';
const APP_SHELL = [
  '/', '/manifest.webmanifest', '/icons/ssr-192.png', '/icons/ssr-512.png',
  '/samples/phrase_11_see_you_tomorrow.jpg',
  '/samples/phrase_13_can_you_help_me.jpg',
  '/samples/phrase_14_thank_you.jpg',
  '/samples/phrase_20_good_morning.jpg',
  '/samples/phrase_21_i_need_water.jpg'
];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)));
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(
      keys.filter((key) => key.startsWith('ssr-app-shell-') && key !== CACHE_NAME)
        .map((key) => caches.delete(key))
    ))
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== self.location.origin) return;
  // Predictions, accounts, contacts, and history must always reach Flask.
  if (url.pathname.startsWith('/api/') || url.pathname === '/predict' || url.pathname === '/health') return;

  if (request.mode === 'navigate') {
    event.respondWith(fetch(request).then((response) => {
      if (response.ok) caches.open(CACHE_NAME).then((cache) => cache.put('/', response.clone()));
      return response;
    }).catch(() => caches.match('/')));
  }
});
