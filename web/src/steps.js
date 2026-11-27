// The step view: a short list under the player of what each stage of the
// service's pipeline did, from the answer's `stages` (docs/api.md). Counts
// and timings only: every word shown is fixed here, so no transcript text and
// nothing else from the answer can reach it. Collapsed by default, as a
// <details> the keyboard opens and closes.

export const NOT_RUN = 'not run';

// The seven stage ids in the order docs/api.md fixes, and what each counts.
export const STAGES = [
  { id: 'audio_extracted', label: 'Audio extracted', unit: null },
  { id: 'transcribed', label: 'Speech transcribed', unit: ['word', 'words'] },
  { id: 'speech_found', label: 'Speech found', unit: ['speech region', 'speech regions'] },
  { id: 'cues_built', label: 'Cues built', unit: ['cue', 'cues'] },
  { id: 'lines_wrapped', label: 'Lines wrapped', unit: ['cue', 'cues'] },
  { id: 'repetition_check', label: 'Repetition check', unit: ['repeat flagged', 'repeats flagged'] },
  { id: 'translated', label: 'Translated', unit: ['chat call', 'chat calls'] },
];

const isCount = (n) => Number.isSafeInteger(n) && n >= 0;

const time = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

function detail(stage, unit) {
  if (stage?.status !== 'ran' || !isCount(stage.ms)) return NOT_RUN;
  if (!unit || !isCount(stage.count)) return time(stage.ms);
  return `${stage.count} ${unit[stage.count === 1 ? 0 : 1]}, ${time(stage.ms)}`;
}

/**
 * One row per known stage, in the fixed order, whatever `stages` holds.
 *
 * @param stages the answer's `stages`; anything else (missing, not a list,
 *   junk entries) gives "not run" rows, never an exception
 * @returns {{id: string, label: string, detail: string}[]}
 */
export function stageRows(stages) {
  const list = Array.isArray(stages) ? stages.filter((s) => s !== null && typeof s === 'object') : [];
  return STAGES.map(({ id, label, unit }) => ({
    id,
    label,
    detail: detail(
      list.find((s) => s.id === id),
      unit,
    ),
  }));
}

/**
 * Build the step view inside `container`, hidden until show().
 *
 * @returns {{show(stages: unknown): void, clear(): void}}
 */
export function createSteps(container) {
  const details = document.createElement('details');
  details.hidden = true;
  const summary = document.createElement('summary');
  summary.textContent = 'Steps';
  const list = document.createElement('ol');
  details.append(summary, list);
  container.append(details);

  return {
    show(stages) {
      list.replaceChildren(
        ...stageRows(stages).map((row) => {
          const item = document.createElement('li');
          item.textContent = `${row.label}: ${row.detail}`;
          return item;
        }),
      );
      details.hidden = false;
    },
    clear() {
      list.replaceChildren();
      details.open = false;
      details.hidden = true;
    },
  };
}
