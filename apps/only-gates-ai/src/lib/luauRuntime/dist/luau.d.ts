/**
 * Type face of the vendored Emscripten Luau loader (`dist/luau.mjs`).
 *
 * Kept beside the generated artifact so the host wrapper can import it
 * without treating the minified module as typed source.
 */
declare function createLuauModule(
  options?: Record<string, unknown>,
): Promise<unknown>;
export default createLuauModule;
