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

interface SoftCnfGanPanelProps {
  /** The tab is selected. The model loads lazily the first time it is opened. */
  readonly active: boolean;
}

const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as const;
const SAMPLES_PER_GENERATION = 12;
const MODEL_BASE = `${import.meta.env.BASE_URL}models/soft-cnf-gan/`;

function DigitCanvas(props: {
  readonly sample: SoftCnfGanSample;
  readonly size: number;
  readonly pixels: number;
  readonly binary: boolean;
}) {
  let canvas: HTMLCanvasElement | undefined;

  createEffect(
    () => ({
      sample: props.sample,
      size: props.size,
      pixels: props.pixels,
      binary: props.binary,
    }),
    (state) => {
      const element = canvas;
      if (!element) {
        return;
      }
      const context = element.getContext("2d");
      if (!context) {
        return;
      }
      const { sample, size, pixels, binary } = state;
      const image = context.createImageData(size, size);
      for (let i = 0; i < pixels; i++) {
        let value: number;
        if (binary) {
          value = sample.bits[i] ? 255 : 0;
        } else {
          value = Math.round(
            Math.min(1, Math.max(0, sample.probabilities[i]!)) * 255,
          );
        }
        const offset = i * 4;
        image.data[offset] = value;
        image.data[offset + 1] = value;
        image.data[offset + 2] = value;
        image.data[offset + 3] = 255;
      }
      context.putImageData(image, 0, 0);
    },
  );

  return (
    <canvas
      ref={canvas}
      class="cnf-digit-canvas"
      width={props.size}
      height={props.size}
      aria-label="Generated digit"
    />
  );
}

function metricNumber(
  model: SoftCnfGanModel | null,
  path: readonly string[],
): number | null {
  let value: unknown = model?.checkpoint.metrics;
  for (const key of path) {
    if (!value || typeof value !== "object") {
      return null;
    }
    value = (value as Record<string, unknown>)[key];
  }
  return typeof value === "number" ? value : null;
}

export default function SoftCnfGanPanel(props: SoftCnfGanPanelProps) {
  const [model, setModel] = createSignal<SoftCnfGanModel | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [loadError, setLoadError] = createSignal<string | null>(null);
  const [digit, setDigit] = createSignal(0);
  const [samples, setSamples] = createSignal<SoftCnfGanSample[]>([]);
  const [selectedIndex, setSelectedIndex] = createSignal(0);
  const [binary, setBinary] = createSignal(false);
  const [generating, setGenerating] = createSignal(false);
  const [elapsedMs, setElapsedMs] = createSignal(0);
  const [generation, setGeneration] = createSignal(0);

  let loadStarted = false;
  let seedCounter = 1;

  const selected = createMemo(() => samples()[selectedIndex()] ?? samples()[0] ?? null);
  const size = createMemo(() => model()?.checkpoint.size ?? 28);
  const pixels = createMemo(() => model()?.pixels ?? 784);
  const decoderWidth = createMemo(() => model()?.checkpoint.decoder.m ?? 32);
  const decoderLiterals = createMemo(() => model()?.checkpoint.decoder.k ?? 8);
  const latent = createMemo(() => model()?.checkpoint.latent ?? 32);
  const decoderJudge = createMemo(() => metricNumber(model(), ["decoder", "judge"]));

  onCleanup(() => {
    const current = model();
    if (current) {
      disposeSoftCnfGan(current);
    }
  });

  async function load(): Promise<void> {
    if (loadStarted || loading()) {
      return;
    }
    loadStarted = true;
    setLoading(true);
    setLoadError(null);
    try {
      const loaded = await loadSoftCnfGanWasm(MODEL_BASE);
      setModel(loaded);
      generate(loaded);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
      loadStarted = false;
    } finally {
      setLoading(false);
    }
  }

  createEffect(
    () => ({
      active: props.active,
      model: model(),
      loading: loading(),
      error: loadError(),
    }),
    (state) => {
      if (state.active && !state.model && !state.loading && !state.error) {
        void load();
      }
    },
  );

  function nextSeed(): number {
    seedCounter += 1;
    return ((Date.now() ^ (seedCounter * 0x9e3779b1)) >>> 0) || 1;
  }

  function generate(loadedModel = model()): void {
    if (!loadedModel || generating()) {
      return;
    }
    setGenerating(true);
    const started = performance.now();
    try {
      const requested = digit();
      const next: SoftCnfGanSample[] = [];
      for (let i = 0; i < SAMPLES_PER_GENERATION; i++) {
        next.push(sampleSoftCnfGan(loadedModel, requested, nextSeed()));
      }
      setSamples(next);
      setSelectedIndex(0);
      setElapsedMs(performance.now() - started);
      setGeneration((value) => value + 1);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
    } finally {
      setGenerating(false);
    }
  }

  function selectDigit(nextDigit: number): void {
    if (nextDigit === digit()) {
      return;
    }
    setDigit(nextDigit);
    generate();
  }

  return (
    <main class="workspace cnf-gan-workspace">
      <section class="card cnf-gan-controls">
        <div class="card-heading">
          <div>
            <span class="eyebrow">Soft-CNF latent GAN</span>
            <h2>Choose a digit</h2>
          </div>
          <span class="muted">{size()} × {size()}</span>
        </div>

        <div class="cnf-digit-toggle" role="group" aria-label="Digit to generate">
          <For each={DIGITS}>
            {(value) => (
              <button
                type="button"
                class={{ active: digit() === value }}
                aria-pressed={digit() === value ? "true" : "false"}
                onClick={() => selectDigit(value)}
                disabled={loading() || loadError() !== null}
              >
                {value}
              </button>
            )}
          </For>
        </div>

        <div class="cnf-gan-actions">
          <button
            type="button"
            class="button"
            disabled={!model() || generating()}
            onClick={() => generate()}
          >
            {generating() ? "Sampling…" : "Generate 12"}
          </button>
          <div class="mode-switch" role="group" aria-label="Display mode">
            <button
              type="button"
              class={{ active: !binary() }}
              onClick={() => setBinary(false)}
            >
              Soft
            </button>
            <button
              type="button"
              class={{ active: binary() }}
              onClick={() => setBinary(true)}
            >
              Binary
            </button>
          </div>
        </div>

        <p class="hint">
          A 32-bit latent GAN samples a discrete code, then a field of one soft
          CNF per pixel decodes it. The soft output is the formula value; the
          binary view thresholds it at 0.5. Everything runs in C/WASM.
        </p>

        <Show when={loadError()}>
          {(message) => (
            <div class="banner error">
              <span>Could not load the model: {message()}</span>
              <button
                type="button"
                class="button secondary"
                onClick={() => {
                  setLoadError(null);
                  loadStarted = false;
                  void load();
                }}
              >
                Retry
              </button>
            </div>
          )}
        </Show>

        <Show when={model()}>
          <div class="cnf-gan-stats">
            <span class="cnf-gan-stat">
              <strong>{latent()}</strong> latent bits
            </span>
            <span class="cnf-gan-stat">
              <strong>{decoderWidth()}</strong> clauses ×{" "}
              <strong>{decoderLiterals()}</strong> literals
            </span>
            <span class="cnf-gan-stat">
              <strong>{model()!.backend}</strong> backend
            </span>
            <span class="cnf-gan-stat">
              <strong>{elapsedMs().toFixed(1)} ms</strong> for 12 samples
            </span>
            <Show when={decoderJudge() !== null}>
              <span class="cnf-gan-stat">
                <strong>{Math.round(decoderJudge()! * 100)}%</strong> decoder judge
              </span>
            </Show>
          </div>
        </Show>
      </section>

      <section class="card">
        <div class="card-heading compact">
          <div>
            <span class="eyebrow">Sample grid</span>
            <h2>Digit {digit()}</h2>
          </div>
          <span class="muted">
            {loading()
              ? "Loading model…"
              : `${samples().length} samples · generation ${generation()}`}
          </span>
        </div>

        <Show
          when={selected()}
          fallback={
            <div class="cnf-gan-empty">
              <p class="hint">
                {loading()
                  ? "Loading the soft-CNF GAN…"
                  : loadError()
                    ? "The model could not load."
                    : "Choose a digit to generate samples."}
              </p>
            </div>
          }
        >
          {(sample) => (
            <div class="cnf-main-preview">
              <DigitCanvas
                sample={sample()}
                size={size()}
                pixels={pixels()}
                binary={binary()}
              />
            </div>
          )}
        </Show>

        <div class="cnf-sample-grid">
          <For each={samples()}>
            {(sample, index) => (
              <button
                type="button"
                class={{
                  "cnf-sample-button": true,
                  active: index() === selectedIndex(),
                }}
                aria-label={`Sample ${index() + 1}`}
                onClick={() => setSelectedIndex(index())}
              >
                <DigitCanvas
                  sample={sample}
                  size={size()}
                  pixels={pixels()}
                  binary={binary()}
                />
              </button>
            )}
          </For>
        </div>
      </section>
    </main>
  );
}
