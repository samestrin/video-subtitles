// The sample clips in samples/ (each listed in samples/LICENSES.md). "Try a
// sample" fetches one and hands it to the file input as if the visitor had
// picked it, so it runs exactly the picked-file path.
export const SAMPLES = [
  { file: 'sonnet-18-en.webm', label: 'English: Sonnet 18 (Shakespeare), 65 s', language: 'en' },
  { file: 'le-dormeur-du-val-fr.webm', label: 'French: Le Dormeur du val (Rimbaud), 69 s', language: 'fr' },
];

/**
 * Fetch a sample clip from the page's own host.
 *
 * @param sample an entry of SAMPLES
 * @returns {Promise<File>} the clip, named as its file in samples/
 */
export async function loadSample(sample, fetchImpl = fetch) {
  const response = await fetchImpl(`./samples/${sample.file}`);
  if (!response.ok) throw new Error(`sample ${sample.file}: status ${response.status}`);
  const blob = await response.blob();
  return new File([blob], sample.file, { type: 'video/webm' });
}
