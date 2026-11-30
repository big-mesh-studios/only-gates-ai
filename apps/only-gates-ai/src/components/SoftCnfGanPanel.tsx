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

type Variant = "digit" | "cat";

const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as const;
const SAMPLES_PER_GENERATION = 12;
const VARIANT_BASE: Record<Variant, string> = {
  digit: `${import.meta.env.BASE_URL}models/soft-cnf-gan/`,
  cat: `${import.meta.env.BASE_URL}models/soft-cnf-cat/`,
};
const VARIANT_LABEL: Record<Variant, string> = {
  digit: "Digits",
  cat: "Cat sketches",
};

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
      aria-label="Generated image"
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
  const [variant, setVariant] = createSignal<Variant>("digit");

  const [digitModel, setDigitModel] = createSignal<SoftCnfGanModel | null>(null);
  const [catModel, setCatModel] = createSignal<SoftCnfGanModel | null>(null);
  const [digitLoading, setDigitLoading] = createSignal(false);
  const [catLoading, setCatLoading] = createSignal(false);
  const [digitError, setDigitError] = createSignal<string | null>(null);
  const [catError, setCatError] = createSignal<string | null>(null);

  const [digitStarted, setDigitStarted] = createSignal(false);
  const [catStarted, setCatStarted] = createSignal(false);

  const [digitChoice, setDigitChoice] = createSignal(0);
  const [samples, setSamples] = createSignal<SoftCnfGanSample[]>([]);
  const [selectedIndex, setSelectedIndex] = createSignal(0);
  const [binary, setBinary] = createSignal(false);
  const [generating, setGenerating] = createSignal(false);
  const [elapsedMs, setElapsedMs] = createSignal(0);
  const [generation, setGeneration] = createSignal(0);

  const model = createMemo(() =>
    variant() === "digit" ? digitModel() : catModel(),
  );
  const loading = createMemo(() =>
    variant() === "digit" ? digitLoading() : catLoading(),
  );
  const loadError = createMemo(() =>
    variant() === "digit" ? digitError() : catError(),
  );

  const size = createMemo(() => model()?.checkpoint.size ?? 28);
  const pixels = createMemo(() => model()?.pixels ?? 784);
  const decoderWidth = createMemo(() => model()?.checkpoint.decoder.m ?? 32);
  const decoderLiterals = createMemo(() => model()?.checkpoint.decoder.k ?? 8);
  const latent = createMemo(() => model()?.checkpoint.latent ?? 32);
  const decoderJudge = createMemo(() => metricNumber(model(), ["decoder", "judge"]));
  const selected = createMemo(() => samples()[selectedIndex()] ?? samples()[0] ?? null);

  let seedCounter = 1;
  const nextSeed = (): number => {
    seedCounter += 1;
    return ((Date.now() ^ (seedCounter * 0x9e3779b1)) >>> 0) || 1;
  };

  onCleanup(() => {
    const d = digitModel();
    const c = catModel();
    if (d) disposeSoftCnfGan(d);
    if (c) disposeSoftCnfGan(c);
  });

  async function loadVariant(v: Variant): Promise<void> {
    const started =
      v === "digit" ? digitStarted() : catStarted();
    if (started) {
      return;
    }
    if (v === "digit") {
      setDigitStarted(true);
      setDigitLoading(true);
      setDigitError(null);
    } else {
      setCatStarted(true);
      setCatLoading(true);
      setCatError(null);
    }
    try {
      const loaded = await loadSoftCnfGanWasm(VARIANT_BASE[v]);
      if (v === "digit") {
        setDigitModel(loaded);
      } else {
        setCatModel(loaded);
      }
      if (v === variant()) {
        generate(loaded);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (v === "digit") {
        setDigitError(message);
        setDigitStarted(false);
      } else {
        setCatError(message);
        setCatStarted(false);
      }
    } finally {
      if (v === "digit") {
        setDigitLoading(false);
      } else {
        setCatLoading(false);
      }
    }
  }

  createEffect(
    () => ({
      active: props.active,
      variant: variant(),
      model: model(),
      loading: loading(),
      error: loadError(),
    }),
    (state) => {
      if (state.active && !state.model && !state.loading && !state.error) {
        void loadVariant(state.variant);
      }
    },
  );

  function generate(
    loadedModel = model(),
    requestedDigit = digitChoice(),
  ): void {
    if (!loadedModel || generating()) {
      return;
    }
    setGenerating(true);
    const started = performance.now();
    try {
      const requested = variant() === "digit" ? requestedDigit : 0;
      const next: SoftCnfGanSample[] = [];
      for (let i = 0; i < SAMPLES_PER_GENERATION; i++) {
        next.push(sampleSoftCnfGan(loadedModel, requested, nextSeed()));
      }
      setSamples(next);
      setSelectedIndex(0);
      setElapsedMs(performance.now() - started);
      setGeneration((value) => value + 1);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (variant() === "digit") {
        setDigitError(message);
      } else {
        setCatError(message);
      }
    } finally {
      setGenerating(false);
    }
  }

  function selectDigit(nextDigit: number): void {
    if (nextDigit === digitChoice()) {
      return;
    }
    setDigitChoice(nextDigit);
    generate(model(), nextDigit);
  }

  function switchVariant(next: Variant): void {
    if (next === variant()) {
      return;
    }
    setVariant(next);
    setSamples([]);
    setSelectedIndex(0);
  }

  return (
    <main class="workspace cnf-gan-workspace">
      <section class="card cnf-gan-controls">
        <div class="card-heading">
          <div>
            <span class="eyebrow">Soft-CNF latent GAN</span>
            <h2>{VARIANT_LABEL[variant()]}</h2>
          </div>
          <span class="muted">{size()} × {size()}</span>
        </div>

        <div class="mode-switch" role="group" aria-label="Model variant">
          <button
            type="button"
            class={{ active: variant() === "digit" }}
            onClick={() => switchVariant("digit")}
          >
            Digits
          </button>
          <button
            type="button"
            class={{ active: variant() === "cat" }}
            onClick={() => switchVariant("cat")}
          >
            Cat sketches
          </button>
        </div>

        <Show when={variant() === "digit"}>
          <div class="cnf-digit-toggle" role="group" aria-label="Digit to generate">
            <For each={DIGITS}>
              {(value) => (
                <button
                  type="button"
                  class={{ active: digitChoice() === value }}
                  aria-pressed={digitChoice() === value ? "true" : "false"}
                  onClick={() => selectDigit(value)}
                  disabled={loading() || loadError() !== null}
                >
                  {value}
                </button>
              )}
            </For>
          </div>
        </Show>

        <Show when={variant() === "cat"}>
          <p class="hint">
            Trained on 28×28 rasterised QuickDraw cat sketches. Each sample is a
            fresh 64-bit latent code decoded by the same soft-CNF field.
          </p>
        </Show>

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
          A latent GAN proposes a discrete code, then a field of one soft CNF
          per pixel decodes it. The soft output is the formula value; the binary
          view thresholds it at 0.5. Everything runs in C/WASM.
        </p>

        <Show when={loadError()}>
          {(message) => (
            <div class="banner error">
              <span>Could not load the model: {message()}</span>
              <button
                type="button"
                class="button secondary"
                onClick={() => {
                  if (variant() === "digit") {
                    setDigitError(null);
                    setDigitStarted(false);
                  } else {
                    setCatError(null);
                    setCatStarted(false);
                  }
                  void loadVariant(variant());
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
            <h2>
              {variant() === "digit" ? `Digit ${digitChoice()}` : "Cat sketch"}
            </h2>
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
                    : "Generate samples to begin."}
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
