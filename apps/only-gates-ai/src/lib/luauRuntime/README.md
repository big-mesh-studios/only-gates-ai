# Vendored Luau runtime

This folder is the official Luau VM compiled to WebAssembly, vendored from
`big-mesh-studios/packages/luau-runtime` (MIT) so the soft-trie tab can run a
generated snippet in a sandbox.

- Luau tag: `0.747`
- Commit: `c87565b8b0db5d5d5bfd2b8b00ad6573e5d06d9f`
- Files: `dist/luau.mjs`, `dist/luau.wasm`, plus the small typed wrapper in
  `index.ts` / `errors.ts` / `mulberry32.ts`.
- Caps used here: 2 s deadline, 16 MB guest memory, no filesystem/network,
  only `print`/`printErr` are wired to the Run panel.
- The only local changes are: browser-only loading through Vite's `?url`, and
  routing the VM's stdout/stderr to the current Run panel.

Luau is MIT licensed: https://github.com/luau-lang/luau
