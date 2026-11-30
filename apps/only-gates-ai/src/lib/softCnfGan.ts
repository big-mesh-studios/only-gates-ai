import {
  loadOnlyGatesModuleAuto,
  type OnlyGatesBackend,
  type OnlyGatesWasmModule,
} from "@only-gates-ai/core";

/*
 * Soft-CNF latent GAN inference.
 *
 * The model is tiny: a 32-noise -> 128 -> 128 -> 32 MLP produces a binary
 * latent code, then a field of 784 soft CNFs decodes it to 28x28 pixel
 * probabilities. Both stages run in C/WASM; JavaScript only moves the digit
 * and the sampled probability map across the boundary.
 */

export interface SoftCnfGanCheckpoint {
  readonly format: string;
  readonly version: number;
  readonly size: number;
  readonly pixels: number;
  readonly latent: number;
  readonly classes: number;
  readonly generator: {
    readonly noise: number;
    readonly hidden: number;
    readonly inputs: number;
  };
  readonly codebook?: {
    readonly size: number;
    readonly dim: number;
  };
  readonly decoder: {
    readonly m: number;
    readonly k: number;
    readonly inputs: number;
    readonly selection: string;
    readonly andForm: string;
    readonly andBlend?: number;
    readonly orForm: string;
    readonly tauSel: number;
    readonly tauSign: number;
    readonly softOutput: boolean;
  };
  readonly parameterCount: number;
  readonly weights: string;
  readonly metrics?: Record<string, unknown>;
  readonly training?: Record<string, unknown>;
  readonly meta?: {
    readonly name?: string;
    readonly source?: string;
    readonly license?: string;
  };
}

export interface SoftCnfGanModel {
  readonly checkpoint: SoftCnfGanCheckpoint;
  readonly module: OnlyGatesWasmModule;
  readonly handle: number;
  readonly backend: OnlyGatesBackend;
  readonly pixels: number;
  readonly parameterCount: number;
}

export interface SoftCnfGanSample {
  /** Per-pixel conditional probabilities in [0, 1], row-major. */
  readonly probabilities: Float32Array;
  /** Probabilities thresholded at 0.5. */
  readonly bits: Uint8Array;
  readonly seed: number;
  readonly elapsedMs: number;
}

export function softCnfGanWeightCount(
  checkpoint: SoftCnfGanCheckpoint,
): number {
  const { generator, decoder, latent, classes, pixels } = checkpoint;
  const codebook = (checkpoint as { codebook?: { size: number; dim: number } })
    .codebook;
  const generatorWeights =
    generator.hidden * (generator.noise + classes) +
    generator.hidden +
    generator.hidden * generator.hidden +
    generator.hidden +
    (codebook ? codebook.size * generator.hidden : latent * generator.hidden) +
    (codebook ? codebook.size : latent);
  const codebookWeights = codebook ? codebook.size * codebook.dim : 0;
  const decoderWeights = 2 * pixels * decoder.m * decoder.inputs;
  return generatorWeights + codebookWeights + decoderWeights;
}

function andFormCode(form: string): number {
  switch (form) {
    case "product":
      return 1;
    case "product_mean":
      return 2;
    case "mean":
      return 3;
    default:
      return 0;
  }
}

function normalizeBase(baseUrl: string): string {
  return baseUrl.replace(/\/?$/, "/");
}

export async function loadSoftCnfGanWasm(
  baseUrl: string,
): Promise<SoftCnfGanModel> {
  const base = normalizeBase(baseUrl);
  const [checkpointResponse, weightsResponse] = await Promise.all([
    fetch(base + "model.json"),
    fetch(base + "weights.bin"),
  ]);
  if (!checkpointResponse.ok) {
    throw new Error(
      `model.json: ${checkpointResponse.status} ${checkpointResponse.statusText}`,
    );
  }
  if (!weightsResponse.ok) {
    throw new Error(
      `weights.bin: ${weightsResponse.status} ${weightsResponse.statusText}`,
    );
  }
  const checkpoint =
    (await checkpointResponse.json()) as SoftCnfGanCheckpoint;
  const weights = new Float32Array(await weightsResponse.arrayBuffer());
  return createSoftCnfGanWasm(checkpoint, weights);
}

export async function createSoftCnfGanWasm(
  checkpoint: SoftCnfGanCheckpoint,
  weights: Float32Array,
): Promise<SoftCnfGanModel> {
  const expected = softCnfGanWeightCount(checkpoint);
  if (weights.length !== expected) {
    throw new Error(
      `weights.bin has ${weights.length.toLocaleString()} floats, expected ` +
        `${expected.toLocaleString()} for this checkpoint.`,
    );
  }

  const { module, backend } = await loadOnlyGatesModuleAuto();
  const byteLength = weights.byteLength;
  const pointer = module._malloc(byteLength);
  if (!pointer) {
    throw new Error("Could not allocate WASM memory for the model weights.");
  }
  let handle = 0;
  try {
    module.HEAPF32.set(weights, pointer >>> 2);
    handle = module._cnf_gan_create(
      checkpoint.pixels,
      checkpoint.latent,
      checkpoint.classes,
      checkpoint.generator.noise,
      checkpoint.generator.hidden,
      checkpoint.decoder.m,
      checkpoint.decoder.k,
      checkpoint.decoder.inputs,
      checkpoint.codebook?.size ?? 0,
      checkpoint.codebook?.dim ?? checkpoint.latent,
      andFormCode(checkpoint.decoder.andForm),
      checkpoint.decoder.andBlend ?? 0.5,
      checkpoint.decoder.tauSel,
      checkpoint.decoder.tauSign,
      pointer,
    );
  } finally {
    module._free(pointer);
  }
  if (!handle) {
    throw new Error("The C model rejected the checkpoint dimensions.");
  }

  return {
    checkpoint,
    module,
    handle,
    backend,
    pixels: checkpoint.pixels,
    parameterCount: checkpoint.parameterCount ?? expected,
  };
}

export function sampleSoftCnfGan(
  model: SoftCnfGanModel,
  digit: number,
  seed: number,
): SoftCnfGanSample {
  const started = performance.now();
  const normalizedSeed = seed >>> 0 || 1;
  const pixels = model.module._cnf_gan_generate(
    model.handle,
    digit,
    normalizedSeed,
  );
  if (pixels !== model.pixels) {
    throw new Error(`CNF GAN returned ${pixels} pixels, expected ${model.pixels}.`);
  }
  const pointer = model.module._cnf_gan_output(model.handle);
  if (!pointer) {
    throw new Error("The C model returned a null output buffer.");
  }
  const probabilities = new Float32Array(pixels);
  const offset = pointer >>> 2;
  probabilities.set(model.module.HEAPF32.subarray(offset, offset + pixels));
  const bits = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i++) {
    bits[i] = probabilities[i]! >= 0.5 ? 1 : 0;
  }
  return {
    probabilities,
    bits,
    seed: normalizedSeed,
    elapsedMs: performance.now() - started,
  };
}

export function disposeSoftCnfGan(model: SoftCnfGanModel): void {
  if (model.handle) {
    model.module._cnf_gan_destroy(model.handle);
  }
}
