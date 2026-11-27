// What the page sent, byte for byte, so a test can prove the video never left.
//
// Two layers, because neither sees everything. Chromium's request events (and
// so route.request().postDataBuffer() in mock-service.js) leave out the file
// parts of a multipart FormData body: a FormData holding a 120 KB file shows
// up as 190 bytes of part headers. So the page's own fetch, XMLHttpRequest
// and sendBeacon are wrapped too, and each body is read as the page hands it
// over, files included. Workers are not wrapped; their requests reach the
// network layer, which sees any body they build from bytes.

// Install before page.goto. Returns the list it fills: { via, url, body }.
export async function recordSentBodies(page) {
  const sent = [];
  await page.exposeFunction('__recordSentBody', (via, url, base64, readable) => {
    sent.push({ via, url, body: Buffer.from(base64, 'base64'), readable });
  });
  page.context().on('request', (request) => {
    sent.push({ via: 'network', url: request.url(), body: request.postDataBuffer() ?? Buffer.alloc(0), readable: true });
  });
  await page.addInitScript(() => {
    const pending = new Set();
    window.__sentBodiesSettled = () => Promise.all([...pending]);

    async function bytesOf(body) {
      if (body == null) return new Uint8Array(0);
      if (typeof body === 'string') return new TextEncoder().encode(body);
      if (body instanceof Blob) return new Uint8Array(await body.arrayBuffer());
      if (body instanceof ArrayBuffer) return new Uint8Array(body);
      if (ArrayBuffer.isView(body)) return new Uint8Array(body.buffer, body.byteOffset, body.byteLength);
      if (body instanceof URLSearchParams) return new TextEncoder().encode(body.toString());
      if (body instanceof FormData) {
        const parts = [];
        for (const [name, value] of body) {
          parts.push(new TextEncoder().encode(`${name}=`), await bytesOf(value));
        }
        return new Uint8Array(await new Blob(parts).arrayBuffer());
      }
      if (body instanceof Request) return new Uint8Array(await body.clone().arrayBuffer());
      return null; // a stream or anything else this cannot read
    }

    function record(via, url, body) {
      const done = bytesOf(body).then((bytes) => {
        let binary = '';
        for (const byte of bytes ?? []) binary += String.fromCharCode(byte);
        return window.__recordSentBody(via, String(url), btoa(binary), bytes !== null);
      });
      pending.add(done);
      done.finally(() => pending.delete(done));
    }

    const fetch = window.fetch;
    window.fetch = function (input, init) {
      const url = input instanceof Request ? input.url : input;
      record('fetch', url, init && 'body' in init ? init.body : input instanceof Request ? input.clone() : null);
      return fetch.call(this, input, init);
    };

    const open = XMLHttpRequest.prototype.open;
    XMLHttpRequest.prototype.open = function (method, url, ...rest) {
      this.__url = url;
      return open.call(this, method, url, ...rest);
    };
    const send = XMLHttpRequest.prototype.send;
    XMLHttpRequest.prototype.send = function (body) {
      record('xhr', this.__url, body);
      return send.call(this, body);
    };

    if (navigator.sendBeacon) {
      const beacon = navigator.sendBeacon.bind(navigator);
      navigator.sendBeacon = (url, data) => {
        record('beacon', url, data);
        return beacon(url, data);
      };
    }
  });
  return sent;
}

// Slices across the video file: a body holding any of them carries video bytes.
function slicesOf(bytes, size = 256, count = 8) {
  const slices = [];
  for (let i = 0; i < count; i++) {
    const at = Math.floor(((bytes.length - size) * i) / (count - 1));
    slices.push(bytes.subarray(at, at + size));
  }
  return slices;
}

/**
 * The sent bodies that carry video bytes, or could not be read, as
 * "via url" lines; [] when the video never left. Waits for the page's
 * pending body reads first.
 */
export async function bodiesWithVideo(page, sent, videoBytes) {
  await page.evaluate(() => window.__sentBodiesSettled?.());
  const slices = slicesOf(videoBytes);
  return sent
    .filter((s) => !s.readable || slices.some((slice) => s.body.includes(slice)))
    .map((s) => `${s.via} ${s.url}`);
}
