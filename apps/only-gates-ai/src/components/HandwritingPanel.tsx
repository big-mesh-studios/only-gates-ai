import {
  For,
  Show,
  createEffect,
  createMemo,
  createSignal,
  onCleanup,
} from "solid-js";

import {
  disposeSoftCnfGan,
  loadSoftCnfGanWasm,
  sampleSoftCnfGan,
  type SoftCnfGanModel,
  type SoftCnfGanSample,
} from "../lib/softCnfGan";

interface HandwritingPanelProps {
  readonly active: boolean;
}

const MODEL_BASE = `${import.meta.env.BASE_URL}models/soft-cnf-letters/`;

function charToClass(ch: string): number | null {
  const code = ch.toUpperCase().charCodeAt(0);
  if (code >= 65 && code <= 90) {
    return code - 65;
  }
  return null;
}

function LetterCanvas(props: {
  readonly sample: SoftCnfGanSample;
  readonly size: number;
  readonly pixels: number;
}) {
  let canvas: HTMLCanvasElement | undefined;

  createEffect(
    () => ({
      sample: props.sample,
      size: props.size,
      pixels: props.pixels,
    }),
    (state) => {
      const element = canvas;
      if (!element) return;
      const context = element.getContext("2d");
      if (!context) return;
      const { sample, size, pixels } = state;
      const image = context.createImageData(size, size);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          // EMNIST stores images transposed relative to MNIST.
          const value = Math.round(
            Math.min(1, Math.max(0, sample.probabilities[x * size + y]!)) * 255,
          );
          const offset = (y * size + x) * 4;
          image.data[offset] = value;
          image.data[offset + 1] = value;
          image.data[offset + 2] = value;
          image.data[offset + 3] = 255;
        }
      }
      context.putImageData(image, 0, 0);
    },
  );

  return (
    <canvas
      ref={canvas}
      class="hw-letter-canvas"
      width={props.size}
      height={props.size}
      aria-label="Handwritten letter"
    />
  );
}

export default function HandwritingPanel(props: HandwritingPanelProps) {
  const [model, setModel] = createSignal<SoftCnfGanModel | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [loadError, setLoadError] = createSignal<string | null>(null);
  const [text, setText] = createSignal("HELLO");
  const [samples, setSamples] = createSignal<
    { char: string; sample: SoftCnfGanSample }[]
  >([]);
  const [generating, setGenerating] = createSignal(false);
  const [seedCounter, setSeedCounter] = createSignal(1);

  let loadStarted = false;

  onCleanup(() => {
    const m = model();
    if (m) disposeSoftCnfGan(m);
  });

  async function load(): Promise<void> {
    if (loadStarted || loading()) return;
    loadStarted = true;
    setLoading(true);
    setLoadError(null);
    try {
      const loaded = await loadSoftCnfGanWasm(MODEL_BASE);
      setModel(loaded);
      generate(loaded, text());
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
      loadStarted = false;
    } finally {
      setLoading(false);
    }
  }

  createEffect(
    () => ({ active: props.active, model: model(), loading: loading(), error: loadError() }),
    (state) => {
      if (state.active && !state.model && !state.loading && !state.error) {
        void load();
      }
    },
  );

  createEffect(
    () => ({ text: text(), model: model() }),
    (state) => {
      if (state.model && state.text.length > 0) {
        generate(state.model, state.text);
      }
    },
  );

  function nextSeed(): number {
    const s = (seedCounter() * 0x9e3779b1 + Date.now()) >>> 0 || 1;
    setSeedCounter((v) => v + 1);
    return s;
  }

  function generate(loadedModel = model(), input = text()): void {
    if (!loadedModel || generating()) return;
    setGenerating(true);
    try {
      const next: { char: string; sample: SoftCnfGanSample }[] = [];
      for (const ch of input) {
        const cls = charToClass(ch);
        if (cls === null) {
          next.push({ char: ch, sample: null as unknown as SoftCnfGanSample });
          continue;
        }
        next.push({ char: ch, sample: sampleSoftCnfGan(loadedModel, cls, nextSeed()) });
      }
      setSamples(next);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
    } finally {
      setGenerating(false);
    }
  }

  const size = createMemo(() => model()?.checkpoint.size ?? 28);
  const pixels = createMemo(() => model()?.pixels ?? 784);

  return (
    <main class="workspace cnf-gan-workspace">
      <section class="card cnf-gan-controls">
        <div class="card-heading">
          <div>
            <span class="eyebrow">Handwriting font</span>
            <h2>Type to write</h2>
          </div>
          <span class="muted">{size()} × {size()}</span>
        </div>

        <textarea
          class="hw-input"
          value={text()}
          onInput={(e) => setText(e.currentTarget.value)}
          placeholder="Type something…"
          rows={3}
        />

        <div class="cnf-gan-actions">
          <button
            type="button"
            class="button"
            disabled={!model() || generating()}
            onClick={() => generate()}
          >
            {generating() ? "Writing…" : "Regenerate"}
          </button>
        </div>

        <p class="hint">
          Each letter is a fresh 32-bit latent code, so repeated letters look
          slightly different — like real handwriting. Runs in C/WASM.
        </p>

        <Show when={loadError()}>
          {(message) => (
            <div class="banner error">
              <span>Could not load the model: {message()}</span>
            </div>
          )}
        </Show>
      </section>

      <section class="card">
        <div class="card-heading compact">
          <div>
            <span class="eyebrow">Handwritten output</span>
            <h2>Preview</h2>
          </div>
          <span class="muted">
            {loading() ? "Loading…" : `${samples().length} glyphs`}
          </span>
        </div>

        <div class="hw-line">
          <For each={samples()}>
            {(entry) => (
              <Show
                when={entry.sample}
                fallback={<span class="hw-space">{entry.char === " " ? "\u00A0" : entry.char}</span>}
              >
                {(sample) => (
                  <LetterCanvas
                    sample={sample()}
                    size={size()}
                    pixels={pixels()}
                  />
                )}
              </Show>
            )}
          </For>
        </div>
      </section>
    </main>
  );
}
