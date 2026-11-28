import {
  For,
  Show,
  createMemo,
  createSignal,
  onCleanup,
  onSettled,
} from "solid-js";

import {
  COMPLETER_GRID,
  completeDigit,
  loadCompleter,
  type CompleterModel,
} from "../lib/lut4Completer";
import { digitFrameFromStrokes, digitInputFromStrokes } from "../lib/lut4Classifier";
import { hasInk } from "../lib/rasterizer";
import type { Point, Strokes } from "../lib/types";
import DrawingPad from "./DrawingPad";
// Content-hashed by Vite, so a stale cached bundle keeps its own rule.
import ruleUrl from "../assets/lut4-digit-completer.json?url";

const COLOR = "#7cc4ff";
const GUESS_COLOR = "#ffa657";
const DIGITS = Array.from({ length: 10 }, (_, index) => index);
const ROUNDS = 14;
const FRAME_MS = 75;

export default function CompletionPanel() {
  const [strokes, setStrokes] = createSignal<Strokes>([]);
  const [label, setLabel] = createSignal<number | null>(null);
  const [model, setModel] = createSignal<CompleterModel | null>(null);
  const [loading, setLoading] = createSignal(true);
  const [loadError, setLoadError] = createSignal<string | null>(null);
  const [frames, setFrames] = createSignal<readonly boolean[][]>([]);
  const [frame, setFrame] = createSignal(0);

  let timer: ReturnType<typeof setInterval> | null = null;

  const input = createMemo(() => digitInputFromStrokes(strokes()));
  const hasDrawing = createMemo(() => hasInk(strokes()));
  const inkCount = createMemo(() => input().filter(Boolean).length);
  const display = createMemo(() => {
    const list = frames();
    if (list.length === 0) {
      return input();
    }
    return list[Math.min(frame(), list.length - 1)] ?? input();
  });
  // Pixels the circuit added, drawn in a second colour so a guess never looks
  // like something the user drew.
  const guessed = createMemo(() => {
    const seeded = input();
    return display().map((value, index) => value && !seeded[index]);
  });
  // The guess is a 28×28 grid, but the canvas is drawn in stroke coordinates
  // after bounding-box scaling and centroid centring. Map each guessed cell
  // back through that transform so it lands on top of the user's own strokes.
  const overlay = createMemo(() => {
    const cells = guessed();
    const frame = digitFrameFromStrokes(strokes());
    if (!frame) {
      return [];
    }
    const size = 1 / frame.scale;
    const half = COMPLETER_GRID / 2;
    const rects: { x: number; y: number; size: number }[] = [];
    for (let index = 0; index < cells.length; index++) {
      if (!cells[index]) {
        continue;
      }
      const column = index % COMPLETER_GRID;
      const row = (index / COMPLETER_GRID) | 0;
      rects.push({
        x: (column - half) / frame.scale + frame.centreX,
        y: (row - half) / frame.scale + frame.centreY,
        size,
      });
    }
    return rects;
  });

  function stop(): void {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  onCleanup(stop);

  onSettled(() => {
    void (async () => {
      try {
        setModel(await loadCompleter(ruleUrl));
      } catch (error) {
        setLoadError(error instanceof Error ? error.message : String(error));
      } finally {
        setLoading(false);
      }
    })();
  });

  /**
   * Recompute and replay the completion. Runs are synchronous and cheap (a few
   * million table lookups), so the whole frame sequence is built up front and
   * then played back on a timer.
   */
  function run(digitOverride?: number): void {
    const loaded = model();
    const digit = digitOverride ?? label();
    stop();
    if (!loaded || digit === null || !hasDrawing()) {
      setFrames([]);
      setFrame(0);
      return;
    }
    const result = completeDigit(loaded, input(), digit, { rounds: ROUNDS });
    setFrames(result);
    setFrame(0);
    if (result.length <= 1) {
      return;
    }
    timer = setInterval(() => {
      setFrame((index) => {
        if (index + 1 >= result.length) {
          stop();
          return index;
        }
        return index + 1;
      });
    }, FRAME_MS);
  }

  function chooseDigit(digit: number): void {
    setLabel(digit);
    run(digit);
  }

  function handleStrokeStart(point: Point): void {
    stop();
    // Drop the previous guess the moment a new stroke starts, so the preview
    // shows only what is actually drawn until the stroke ends.
    setFrames([]);
    setFrame(0);
    setStrokes((previous) => [...previous, [point]]);
  }

  function handleStrokeMove(point: Point): void {
    setStrokes((previous) => {
      if (previous.length === 0) {
        return previous;
      }
      const next = previous.slice();
      const last = next[next.length - 1];
      if (!last || last.length === 0) {
        return previous;
      }
      const lastPoint = last[last.length - 1]!;
      const dx = point.x - lastPoint.x;
      const dy = point.y - lastPoint.y;
      if (dx * dx + dy * dy < 2.25) {
        return previous;
      }
      next[next.length - 1] = [...last, point];
      return next;
    });
  }

  function handleStrokeEnd(): void {
    run();
  }

  function handleUndo(): void {
    setStrokes((previous) => previous.slice(0, -1));
    run();
  }

  function handleClear(): void {
    stop();
    setStrokes([]);
    setFrames([]);
    setFrame(0);
  }

  const hint = createMemo(() => {
    if (label() === null) {
      return "Pick the digit you are drawing, then sketch part of it.";
    }
    if (!hasDrawing()) {
      return "Sketch roughly a third of the digit. The circuit adds the rest in orange, and never erases your strokes.";
    }
    return `${inkCount()} pixels drawn. Orange pixels are the circuit's guesses; blue is always yours.`;
  });

  return (
    <main class="workspace">
      <section class="card draw-card">
        <div class="card-heading">
          <div>
            <span class="eyebrow">Seed</span>
            <h2>Draw part of a digit</h2>
          </div>
          <span class="muted">
            {COMPLETER_GRID} × {COMPLETER_GRID} binary
          </span>
        </div>

        <DrawingPad
          strokes={strokes()}
          input={input()}
          gridSize={COMPLETER_GRID}
          color={COLOR}
          overlay={overlay()}
          overlayColor="rgba(255, 166, 87, 0.34)"
          disabled={loading() || loadError() !== null}
          onStrokeStart={handleStrokeStart}
          onStrokeMove={handleStrokeMove}
          onStrokeEnd={handleStrokeEnd}
          onUndo={handleUndo}
          onClear={handleClear}
        />
      </section>

      <section class="card">
        <div class="section-heading">
          <span>Completion</span>
          <span class="muted">shared 3×3 LUT4 rule · 21,952 cells</span>
        </div>

        <div class="digit-picker" role="group" aria-label="Digit being drawn">
          <For each={DIGITS}>
            {(digit) => (
              <button
                type="button"
                class={{ "digit-chip": true, active: label() === digit }}
                aria-pressed={label() === digit ? "true" : "false"}
                disabled={loading() || loadError() !== null}
                onClick={() => chooseDigit(digit)}
              >
                {digit}
              </button>
            )}
          </For>
        </div>

        <Show
          when={!loading()}
          fallback={<p class="hint">Loading the completion rule…</p>}
        >
          <Show
            when={!loadError()}
            fallback={
              <p class="hint">
                Could not load the completion rule. Run the export in
                `experiments/gate-cnn-mnist` and rebuild.
              </p>
            }
          >
            <div class="completion-status">
              <div class="completion-legend">
                <span>
                  <i
                    class="completion-swatch"
                    style={{ background: COLOR }}
                  />
                  your strokes
                </span>
                <span>
                  <i
                    class="completion-swatch"
                    style={{ background: GUESS_COLOR }}
                  />
                  circuit's guess
                </span>
              </div>
              <span class="preview-meta">
                {frames().length === 0
                  ? "nothing seeded yet"
                  : `pass ${Math.min(frame() + 1, frames().length)} / ${frames().length}`}
              </span>
            </div>

            <p class="hint">{hint()}</p>
          </Show>
        </Show>
      </section>
    </main>
  );
}
