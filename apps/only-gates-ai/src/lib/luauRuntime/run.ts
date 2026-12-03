/**
 * Runs one generated Luau snippet in the vendored Luau WASM VM.
 *
 * The VM is sandboxed by a memory cap and a deadline; there is no filesystem,
 * network, or host bridge exposed to the snippet. `print` output is captured
 * line by line.
 */

import {
  LuauState,
  ScriptExecutionError,
  setLuauOutputHandlers,
} from "./index";

export interface LuauRunResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly error?: string;
  readonly elapsedMs: number;
}

const noopHost = {
  dispatch: () => "",
  query: () => "",
  now: () => performance.now(),
  random: () => Math.random(),
};

export async function runLuauScript(
  source: string,
  timeoutMs = 2000,
): Promise<LuauRunResult> {
  const stdout: string[] = [];
  const stderr: string[] = [];
  setLuauOutputHandlers(
    (line) => stdout.push(line),
    (line) => stderr.push(line),
  );

  const started = performance.now();
  let state: LuauState | undefined;
  try {
    state = await LuauState.create({
      seed: 1,
      host: noopHost,
      memoryLimitBytes: 16 * 1024 * 1024,
    });
    // The glue's `call` expects the compiled chunk to return the entry
    // function (the spacescape bundle convention). Wrapping the snippet keeps
    // top-level `local`s and `return` working inside one callable body.
    const wrapped = `return function()\n${source}\nend\n`;
    const bytecode = state.compile(wrapped);
    state.load(bytecode);
    state.setDeadline(timeoutMs);
    state.call();
    return {
      stdout: stdout.join("\n"),
      stderr: stderr.join("\n"),
      elapsedMs: performance.now() - started,
    };
  } catch (error) {
    const message =
      error instanceof ScriptExecutionError
        ? `${error.kind}: ${error.message}`
        : error instanceof Error
          ? error.message
          : String(error);
    return {
      stdout: stdout.join("\n"),
      stderr: stderr.join("\n"),
      error: message,
      elapsedMs: performance.now() - started,
    };
  } finally {
    if (state) {
      state.setDeadline(0);
      state.dispose();
    }
    setLuauOutputHandlers();
  }
}
