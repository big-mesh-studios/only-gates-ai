import { For, Show, createEffect, createSignal, onCleanup } from "solid-js";
import { LUAU_PRESETS } from "../lib/luauConfig";
import {
  disposeSoftTrieModel,
  generateSoftTrie,
  loadSoftTrieModel,
  type SoftTrieModel,
} from "../lib/softTrieWasm";
import { defaultPreludeFor } from "../lib/softTrieSlots";
import { runLuauScript } from "../lib/luauRuntime/run";

const MODEL_BASE = `${import.meta.env.BASE_URL}models/soft-trie-luau/`;
const WRITE_PRESETS = LUAU_PRESETS.filter((preset) => preset.mode === "write");

interface SoftTriePanelProps {
  /** The tab is selected. The model loads lazily on first open. */
  readonly active: boolean;
}

function copyText(value: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(value);
  }
  const area = document.createElement("textarea");
  area.value = value;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  try {
    document.execCommand("copy");
    return Promise.resolve();
  } finally {
    area.remove();
  }
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.round(bytes / 1024)} KB`;
}

export default function SoftTriePanel(props: SoftTriePanelProps) {
  const [prompt, setPrompt] = createSignal(WRITE_PRESETS[0]!.prompt);
  const [prelude, setPrelude] = createSignal(defaultPreludeFor(WRITE_PRESETS[0]!.prompt));
  const [model, setModel] = createSignal<SoftTrieModel | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [output, setOutput] = createSignal("");
  const [meta, setMeta] = createSignal("");
  const [intent, setIntent] = createSignal("");
  const [generating, setGenerating] = createSignal(false);
  const [sampling, setSampling] = createSignal(false);
  const [copied, setCopied] = createSignal(false);
  const [reload, setReload] = createSignal(0);
  const [running, setRunning] = createSignal(false);
  const [runOutput, setRunOutput] = createSignal("");
  const [runError, setRunError] = createSignal<string | null>(null);
  const [runMeta, setRunMeta] = createSignal("");

  let timer: ReturnType<typeof setTimeout> | null = null;
  let loadInFlight = false;

  const stop = (): void => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    setGenerating(false);
  };

  onCleanup(() => {
    stop();
    const current = model();
    if (current) disposeSoftTrieModel(current);
  });

  createEffect(
    () => ({ active: props.active, attempt: reload() }),
    ({ active, attempt }) => {
      if (!active || attempt < 0 || model() || loadInFlight) return;
      loadInFlight = true;
      setLoading(true);
      setError(null);
      loadSoftTrieModel(MODEL_BASE)
        .then((loaded) => {
          setModel(loaded);
          setError(null);
        })
        .catch((reason: unknown) => {
          setError(
            `Could not load the soft-trie model from ${MODEL_BASE}: ` +
              `${(reason as Error).message}. Export it with ` +
              "`python3 experiments/soft_trie/export_web.py` and rebuild the app.",
          );
        })
        .finally(() => {
          loadInFlight = false;
          setLoading(false);
        });
    },
  );

  const choosePreset = (preset: (typeof WRITE_PRESETS)[number]): void => {
    setPrompt(preset.prompt);
    setPrelude(defaultPreludeFor(preset.prompt));
    setError(null);
  };

  const handleGenerate = (): void => {
    if (generating()) return;
    const current = model();
    const input = prompt().trim();
    if (!current || input.length === 0) return;

    stop();
    setOutput("");
    setMeta("");
    setIntent("");
    setRunOutput("");
    setRunError(null);
    setRunMeta("");
    setCopied(false);
    setGenerating(true);

    timer = setTimeout(() => {
      timer = null;
      const started = performance.now();
      try {
        const result = generateSoftTrie(current, input, {
          maxNew: 160,
          greedy: !sampling(),
          seed: (Math.random() * 0xffffffff) >>> 0,
        });
        const elapsed = performance.now() - started;
        setOutput(result.code);
        setIntent(result.intent);
        setPrelude(defaultPreludeFor(input));
        setMeta(
          `${result.tokenCount} tokens · ${result.intent} expert · ` +
            `${elapsed.toFixed(0)} ms · ` +
            `${current.backend === "wasm-simd" ? "WASM SIMD" : "WASM scalar"}` +
            (result.stopped ? "" : " · truncated"),
        );
        setError(null);
      } catch (reason) {
        setError(`Generation error: ${(reason as Error).message}`);
      } finally {
        setGenerating(false);
      }
    }, 0);
  };

  const handleRun = (): void => {
    const code = output();
    if (!code || running()) return;
    setRunning(true);
    setRunOutput("");
    setRunError(null);
    setRunMeta("");
    const source = prelude().trim()
      ? `${prelude()}\n\n${code}`
      : code;
    runLuauScript(source)
      .then((result) => {
        setRunOutput(result.stdout);
        setRunMeta(`${result.elapsedMs.toFixed(0)} ms · Luau WASM`);
        if (result.error) setRunError(result.error);
        else if (result.stderr) setRunError(result.stderr);
      })
      .catch((reason: unknown) => {
        setRunError(`Run failed: ${(reason as Error).message}`);
      })
      .finally(() => setRunning(false));
  };

  const handleCopy = async (): Promise<void> => {
    if (!output()) return;
    try {
      await copyText(output());
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch (reason) {
      setError(`Could not copy: ${(reason as Error).message}`);
    }
  };

  const handleKeyDown = (event: KeyboardEvent): void => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      handleGenerate();
    }
  };

  return (
    <section class="card luau-panel">
      <div class="card-heading compact">
        <div>
          <span class="eyebrow">Soft trie</span>
          <h2>Luau code from a context trie</h2>
        </div>
        <div
          class={
            model()
              ? "runtime-pill ready"
              : error()
                ? "runtime-pill warning"
                : "runtime-pill"
          }
        >
          <span class="runtime-dot" />
          {model()
            ? "Trie WASM ready"
            : loading()
              ? "Loading model"
              : error()
                ? "Model missing"
                : "Idle"}
        </div>
      </div>

      <p class="hint">
        An experimental alternative to the GPT: 21 per-intent context tries,
        integer next-token counts, a Q16 Naive Bayes router, and copy slots that
        bind values from the prompt. Route, backoff, and sampling run in
        C/WASM; the Luau VM below runs generated snippets without leaving the
        tab.
      </p>

      <label class="luau-field">
        Prelude (editable)
        <textarea
          rows={3}
          value={prelude()}
          disabled={generating()}
          onInput={(event) => setPrelude(event.currentTarget.value)}
          spellcheck={false}
        />
        <span class="muted">
          Prepended when you press Run. The generated snippet may reference
          these arrays.
        </span>
      </label>

      <div class="luau-presets">
        <span class="muted">Examples:</span>
        <For each={WRITE_PRESETS}>
          {(preset) => (
            <button
              type="button"
              class="button secondary"
              disabled={generating()}
              onClick={() => choosePreset(preset)}
            >
              {preset.label}
            </button>
          )}
        </For>
      </div>

      <label class="luau-field">
        Task
        <textarea
          rows={4}
          value={prompt()}
          disabled={generating()}
          onInput={(event) => setPrompt(event.currentTarget.value)}
          onKeyDown={handleKeyDown}
          placeholder="Write a for loop in Luau that runs from 1 to 50 and prints every number."
        />
      </label>

      <div class="button-row">
        <button
          type="button"
          class="button primary"
          disabled={generating() || !model() || prompt().trim().length === 0}
          onClick={handleGenerate}
        >
          {generating() ? "Generating..." : "Write Luau"}
        </button>
        <label
          class="muted"
          style={{ display: "inline-flex", gap: "0.4rem", "align-items": "center" }}
        >
          <input
            type="checkbox"
            checked={sampling()}
            disabled={generating()}
            onChange={(event) => setSampling(event.currentTarget.checked)}
          />
          Sample instead of greedy
        </label>
        <span class="chat-hint">Ctrl/Cmd + Enter to generate</span>
      </div>

      <Show when={error()}>
        <div class="banner error">
          <span>{error()}</span>
          <button
            type="button"
            class="button ghost"
            onClick={() => {
              setError(null);
              setReload((value) => value + 1);
            }}
          >
            Retry
          </button>
        </div>
      </Show>

      <Show when={loading()}>
        <div class="banner info">
          <span>
            Loading the soft-trie model ({formatBytes(model()?.manifest.stats.packedBytes ?? 12653488)},
            21 intents, BPE tokenizer)...
          </span>
        </div>
      </Show>

      <Show when={output() || generating()}>
        <div class="luau-output">
          <div class="luau-output-head">
            <strong>Generated Luau</strong>
            <span class="muted">{intent() ? `${intent()} expert` : ""}</span>
            <div style={{ "margin-left": "auto", display: "flex", gap: "0.5rem" }}>
              <button
                type="button"
                class="button ghost"
                disabled={!output()}
                onClick={() => void handleCopy()}
              >
                {copied() ? "Copied" : "Copy"}
              </button>
              <button
                type="button"
                class="button primary"
                disabled={!output() || running()}
                onClick={handleRun}
              >
                {running() ? "Running..." : "Run"}
              </button>
            </div>
          </div>
          <pre class="chat-code" tabindex="0">
            <code>{output() || "..."}</code>
          </pre>
          <div class="chat-meta">{meta()}</div>
        </div>
      </Show>

      <Show when={runOutput() || runError() || running()}>
        <div class="luau-output">
          <div class="luau-output-head">
            <strong>Output</strong>
            <span class="muted">{runMeta()}</span>
            <div style={{ "margin-left": "auto", display: "flex", gap: "0.5rem" }}>
              <button
                type="button"
                class="button ghost"
                onClick={() => {
                  setRunOutput("");
                  setRunError(null);
                  setRunMeta("");
                }}
              >
                Clear
              </button>
            </div>
          </div>
          <pre class="chat-code" tabindex="0">
            <code>{runOutput() || (running() ? "Running..." : "(no output)")}</code>
          </pre>
          <Show when={runError()}>
            <div class="banner error">
              <span>{runError()}</span>
            </div>
          </Show>
          <div class="chat-meta">
            Runs in a sandboxed Luau WASM VM: 2 s deadline, 16 MB memory cap,
            no filesystem or network.
          </div>
        </div>
      </Show>

      <Show when={model()}>
        <p class="hint luau-model-meta">
          {formatBytes(model()!.manifest.stats.packedBytes)} packed ·{" "}
          {model()!.manifest.stats.nodes.toLocaleString()} nodes ·{" "}
          {model()!.manifest.stats.intents} intents ·{" "}
          {model()!.tokenizer.size.toLocaleString()} BPE tokens ·{" "}
          {model()!.backend === "wasm-simd" ? "WASM SIMD" : "WASM scalar"} ·{" "}
          router {model()!.manifest.router.valAccuracy === null ? "n/a" : `${(model()!.manifest.router.valAccuracy! * 100).toFixed(1)}%`}
        </p>
      </Show>
    </section>
  );
}
