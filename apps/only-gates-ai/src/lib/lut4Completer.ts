/**
 * Masked-completion digit generator, exported from
 * `experiments/gate-cnn-mnist` with `--arch conv --task complete --export-hard`.
 *
 * A single 3×3 four-input LUT rule is shared across all 784 positions, so the
 * whole 21,952-cell network is regenerated at run time from a 791-byte
 * description: four layers of 8/8/8/4 filters, each cell reading four taps
 * from the previous layer's 3×3 neighbourhood.
 *
 * Input channels are the masked image, the mask, and ten broadcast class bits.
 * Output is four votes per pixel; their mean is the probability the pixel is ink.
 */

export const COMPLETER_GRID = 28;
export const COMPLETER_LABELS = 10;

const TAPS = 9;
const PLANE = COMPLETER_GRID * COMPLETER_GRID;

export interface CompleterLayer {
  readonly filters: number;
  readonly inChannels: number;
  /** Four wire indices per filter, flattened. */
  readonly wires: readonly number[];
  /** One 16-bit truth table per filter. */
  readonly tables: readonly number[];
  readonly dilation?: number;
}

export interface CompleterModel {
  readonly kind: string;
  readonly inputSize: number;
  readonly imageSize: number;
  readonly outputs: number;
  readonly circuitsPerLabel: number;
  readonly layers: readonly CompleterLayer[];
}

export interface CompletionOptions {
  /** Number of reveal passes. More rounds means finer, slower resolution. */
  readonly rounds?: number;
}

/** Load the bundled rule. */
export async function loadCompleter(url: string): Promise<CompleterModel> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(
      `Could not load the completion rule (${response.status}).`,
    );
  }
  return (await response.json()) as CompleterModel;
}

/**
 * One shared 3×3 LUT layer. A wire index addresses the unfolded patch as
 * `channel * 9 + row * 3 + column`, matching `torch.nn.functional.unfold` with
 * zero padding of `dilation` pixels.
 */
function convolve(
  input: Uint8Array,
  layer: CompleterLayer,
): Uint8Array {
  const { filters, wires, tables } = layer;
  const dilation = layer.dilation ?? 1;
  const output = new Uint8Array(filters * PLANE);
  const channel = new Int32Array(4);
  const offsetY = new Int32Array(4);
  const offsetX = new Int32Array(4);

  for (let filter = 0; filter < filters; filter++) {
    for (let pin = 0; pin < 4; pin++) {
      const wire = wires[filter * 4 + pin]!;
      const tap = wire % TAPS;
      channel[pin] = (wire / TAPS) | 0;
      offsetY[pin] = ((tap / 3) | 0) - 1;
      offsetX[pin] = (tap % 3) - 1;
    }

    const table = tables[filter]!;
    const target = filter * PLANE;
    for (let y = 0; y < COMPLETER_GRID; y++) {
      for (let x = 0; x < COMPLETER_GRID; x++) {
        let index = 0;
        for (let pin = 0; pin < 4; pin++) {
          const sourceY = y + offsetY[pin]! * dilation;
          const sourceX = x + offsetX[pin]! * dilation;
          let bit = 0;
          if (
            sourceY >= 0 &&
            sourceY < COMPLETER_GRID &&
            sourceX >= 0 &&
            sourceX < COMPLETER_GRID
          ) {
            bit =
              input[channel[pin]! * PLANE + sourceY * COMPLETER_GRID + sourceX]!;
          }
          index = (index << 1) | bit;
        }
        output[target + y * COMPLETER_GRID + x] = (table >>> index) & 1;
      }
    }
  }

  return output;
}

/** Assemble the input channels for one forward pass. */
function assemble(
  channels: number,
  bits: Uint8Array,
  mask: Uint8Array,
  label: number,
): Uint8Array {
  const input = new Uint8Array(channels * PLANE);
  for (let pixel = 0; pixel < PLANE; pixel++) {
    input[pixel] = bits[pixel]! & mask[pixel]!;
    input[PLANE + pixel] = mask[pixel]!;
  }
  const start = 2 * PLANE + label * PLANE;
  input.fill(1, start, start + PLANE);
  return input;
}

/** Per-pixel ink probability, the mean of the per-pixel votes. */
function forward(
  model: CompleterModel,
  bits: Uint8Array,
  mask: Uint8Array,
  label: number,
): Float32Array {
  let values = assemble(model.layers[0]!.inChannels, bits, mask, label);
  for (const layer of model.layers) {
    values = convolve(values, layer);
  }

  const votes = model.circuitsPerLabel;
  const probabilities = new Float32Array(PLANE);
  for (let pixel = 0; pixel < PLANE; pixel++) {
    let sum = 0;
    for (let vote = 0; vote < votes; vote++) {
      sum += values[vote * PLANE + pixel]!;
    }
    probabilities[pixel] = sum / votes;
  }
  return probabilities;
}

/**
 * Fill a drawing in, one reveal pass at a time.
 *
 * The mask is **fully known** throughout: the model is asked "given this
 * drawing as it stands, what should the clean digit be?", not "these pixels are
 * ink, guess the rest". Measured on the MNIST test split from a seed holding
 * 30% of a digit's ink, that formulation adds ink at 92% precision and lifts
 * whole-image IoU from 30.0% (seed alone) to 39.7%; an ink-only mask instead
 * over-inks and scores below the seed.
 *
 * Guesses are **additive only**: a prediction can add ink but never erase a
 * pixel the user drew, so a mid-stroke misprediction cannot destroy their work.
 * Re-thresholding the whole canvas every pass collapses it (5.6% IoU), so each
 * pass only commits the pixels it is most sure about.
 */
export function completeDigit(
  model: CompleterModel,
  seed: readonly boolean[],
  label: number,
  options: CompletionOptions = {},
): boolean[][] {
  const rounds = Math.max(2, Math.round(options.rounds ?? 12));
  const bits = new Uint8Array(PLANE);
  const mask = new Uint8Array(PLANE).fill(1);
  // 1 = already decided: either drawn by the user or committed by a pass.
  const settled = new Uint8Array(PLANE);
  for (let pixel = 0; pixel < PLANE; pixel++) {
    bits[pixel] = seed[pixel] ? 1 : 0;
    settled[pixel] = seed[pixel] ? 1 : 0;
  }

  // Deterministic per-pixel jitter so equal-confidence pixels reveal in a
  // scattered order rather than sweeping from the top-left corner.
  const priority = new Float32Array(PLANE);
  for (let pixel = 0; pixel < PLANE; pixel++) {
    priority[pixel] =
      ((Math.imul(pixel + 1, 2654435761) >>> 0) % 1000) / 1000;
  }

  const frames: boolean[][] = [];
  let seeded = 0;
  for (let pixel = 0; pixel < PLANE; pixel++) {
    seeded += settled[pixel]!;
  }

  for (let round = 1; round <= rounds; round++) {
    const probabilities = forward(model, bits, mask, label);
    const final = round === rounds;

    let held = 0;
    for (let pixel = 0; pixel < PLANE; pixel++) {
      held += settled[pixel]!;
    }
    const target = final
      ? PLANE
      : Math.round(seeded + (round / rounds) * (PLANE - seeded));

    const pending: number[] = [];
    for (let pixel = 0; pixel < PLANE; pixel++) {
      if (!settled[pixel]) {
        pending.push(pixel);
      }
    }
    if (!final) {
      const score = (pixel: number): number =>
        Math.abs(probabilities[pixel]! - 0.5) * 1000 + priority[pixel]!;
      pending.sort((left, right) => score(right) - score(left));
    }

    const reveal = final
      ? pending.length
      : Math.min(pending.length, Math.max(0, target - held));
    for (let index = 0; index < reveal; index++) {
      const pixel = pending[index]!;
      if (probabilities[pixel]! > 0.5) {
        bits[pixel] = 1;
      }
      settled[pixel] = 1;
    }

    frames.push(Array.from(bits, (value) => value === 1));
  }

  return frames;
}
