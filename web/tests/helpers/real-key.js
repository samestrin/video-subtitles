// The two decisions tests/e2e/real-key.spec.js makes, as plain functions so
// tests/unit/real-key.test.js can check them without a browser or a real key.

/**
 * Why the real-key test must not run here, or null when it may.
 *
 * It needs VISITOR_KEY and SERVICE_URL, and never runs under CI: a real key
 * must not reach CI even if both variables leak into it.
 *
 * @param env process.env, or a stand-in
 * @returns {string|null}
 */
export function realKeySkipReason(env) {
  if (env.CI !== undefined) return 'CI is set: the real-key test never runs in CI.';
  const missing = ['VISITOR_KEY', 'SERVICE_URL'].filter((name) => !env[name]);
  if (missing.length) {
    return `${missing.join(' and ')} not set: the real-key test needs a real key and a running service.`;
  }
  return null;
}

function contains(value, needles) {
  if (value == null) return false;
  const text = Buffer.isBuffer(value) ? value.toString('latin1') : String(value);
  return needles.some((needle) => text.includes(needle));
}

/**
 * Every place the key showed up where it must not. Failure lines never repeat
 * the key: a URL that holds it is shown with the key cut out.
 *
 * @param key the visitor's key
 * @param seen.urls every request URL the page made
 * @param seen.domText the page's HTML and text
 * @param seen.localStorage local storage as { name: value }
 * @param seen.responses each { url, headers, body } the service answered
 * @returns {string[]} where it leaked; empty when nowhere
 */
export function keyLeaks(key, { urls, domText, localStorage, responses }) {
  if (!key) throw new Error('keyLeaks: an empty key would match everything');
  const forms = [...new Set([key, encodeURIComponent(key)])];
  // Bytes read as latin1 hold the key's UTF-8 bytes one char each.
  const byteForms = [...new Set([...forms, Buffer.from(key, 'utf8').toString('latin1')])];
  const redact = (url) => forms.reduce((text, form) => text.split(form).join('…'), url);
  const leaks = [];
  for (const url of urls) {
    if (contains(url, forms)) leaks.push(`request URL ${redact(url)}`);
  }
  if (contains(domText, forms)) leaks.push('the DOM');
  for (const [name, value] of Object.entries(localStorage)) {
    if (contains(name, forms) || contains(value, forms)) leaks.push(`local storage ${redact(name)}`);
  }
  for (const { url, headers, body } of responses) {
    if (contains(JSON.stringify(headers ?? {}), forms)) leaks.push(`response headers ${redact(url)}`);
    if (contains(body, byteForms)) leaks.push(`response body ${redact(url)}`);
  }
  return leaks;
}
