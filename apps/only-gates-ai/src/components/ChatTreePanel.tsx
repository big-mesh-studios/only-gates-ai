import { For, Show, createEffect, createSignal } from "solid-js";
import {
  CHAT_TREE_SUGGESTIONS,
  loadChatTree,
  type ChatTreeBranch,
  type ChatTreeIndex,
  type ChatTreeResult,
} from "../lib/chatTree";

const MODEL_BASE = `${import.meta.env.BASE_URL}models/chat-tree/`;

interface ChatTreePanelProps {
  /** The tab is selected. The model loads lazily on first open. */
  readonly active: boolean;
}

interface Message {
  readonly role: "user" | "assistant";
  readonly text: string;
  readonly turn: number;
  readonly branch?: ChatTreeBranch;
  readonly abstained?: boolean;
  readonly lowConfidence?: boolean;
}

function originLabel(origin: string): string {
  if (origin === "base") return "OpenHermes";
  if (origin === "paraphrase") return "paraphrase";
  return "teacher";
}

function confidenceLabel(value: number): string {
  if (value >= 0.7) return "strong branch";
  if (value >= 0.4) return "plausible branch";
  return "low confidence";
}

function scoreWidth(value: number): string {
  return `${Math.max(2, Math.min(100, Math.round(value / 10)))}%`;
}

function BranchCard(props: {
  readonly branch: ChatTreeBranch;
  readonly index: number;
  readonly selected: boolean;
  readonly lowConfidence: boolean;
  readonly onChoose: () => void;
}) {
  const branch = () => props.branch;
  return (
    <article
      class={{
        "chat-tree-branch": true,
        selected: props.selected,
        "low-confidence": props.lowConfidence,
      }}
      role="button"
      tabindex="0"
      aria-pressed={props.selected ? "true" : "false"}
      onClick={() => props.onChoose()}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          props.onChoose();
        }
      }}
    >
      <div class="chat-tree-branch-head">
        <span class="chat-tree-rank">#{props.index + 1}</span>
        <span class="chat-tree-group">{branch().doc.group}</span>
        <span class="chat-tree-origin">{originLabel(branch().doc.origin)}</span>
        <span class="chat-tree-score">{Math.round(branch().score)}</span>
      </div>
      <p class="chat-tree-branch-prompt">{branch().doc.prompt}</p>
      <p class="chat-tree-branch-answer">{branch().doc.answer}</p>
      <div class="chat-tree-bars">
        <span>
          <em>lexical</em>
          <i style={{ width: scoreWidth(branch().lexical) }} />
        </span>
        <span>
          <em>semantic</em>
          <i style={{ width: scoreWidth(branch().semantic) }} />
        </span>
      </div>
      <Show when={props.selected}>
        <span class="chat-tree-chosen">showing this answer</span>
      </Show>
      <Show when={props.lowConfidence}>
        <span class="chat-tree-warning">low-confidence branch</span>
      </Show>
    </article>
  );
}

export default function ChatTreePanel(props: ChatTreePanelProps) {
  const [index, setIndex] = createSignal<ChatTreeIndex | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [messages, setMessages] = createSignal<Message[]>([]);
  const [input, setInput] = createSignal("");
  const [tree, setTree] = createSignal<ChatTreeResult | null>(null);
  const [selected, setSelected] = createSignal(0);
  const [turn, setTurn] = createSignal(0);
  const [busy, setBusy] = createSignal(false);
  const abstainThreshold = (): number =>
    index()?.manifest.abstainThreshold ?? 0.4;
  let loadStarted = false;

  createEffect(
    () => ({ active: props.active }),
    ({ active }) => {
      if (!active || loadStarted) return;
      loadStarted = true;
      setLoading(true);
      loadChatTree(MODEL_BASE)
        .then((loaded) => setIndex(loaded))
        .catch((reason: unknown) => {
          setError(reason instanceof Error ? reason.message : String(reason));
          loadStarted = false;
        })
        .finally(() => setLoading(false));
    },
  );

  const search = (value: string): void => {
    const current = index();
    const text = value.trim();
    if (!current || !text || busy()) return;
    const words = text.split(/\s+/).filter(Boolean).length;
    const previousUser = [...messages()]
      .reverse()
      .find((message) => message.role === "user");
    const query =
      words <= 3 && previousUser ? `${previousUser.text} ${text}` : text;
    const result = current.search(query, 5);
    const best = result.branches[0];
    const threshold = current.manifest.abstainThreshold ?? 0.4;
    const abstained = !best || result.confidence < threshold;
    const nextTurn = turn() + 1;
    setTurn(nextTurn);
    const assistant: Message = abstained
      ? {
          role: "assistant",
          text: best
            ? "I don't have a confident branch for that. The closest branches " +
              "are shown as low-confidence guesses; pick one to inspect it, " +
              "but treat it as a guess."
            : "No branch matched this message. Try rephrasing it with words " +
              "from the topic, or reset and pick a suggested prompt.",
          turn: nextTurn,
          abstained: true,
        }
      : {
          role: "assistant",
          text: best.doc.answer,
          turn: nextTurn,
          branch: best,
        };
    setMessages((items) => [
      ...items,
      { role: "user", text, turn: nextTurn },
      assistant,
    ]);
    setTree(result);
    setSelected(0);
    setInput("");
  };

  const chooseBranch = (branch: ChatTreeBranch, position: number): void => {
    setSelected(position);
    setMessages((items) => {
      const last = items[items.length - 1];
      if (!last || last.role !== "assistant" || last.turn !== turn()) {
        return items;
      }
      return [
        ...items.slice(0, -1),
        {
          ...last,
          text: branch.doc.answer,
          branch,
          abstained: false,
          lowConfidence: Boolean(last.abstained || last.lowConfidence),
        },
      ];
    });
  };

  const reset = (): void => {
    setMessages([]);
    setTree(null);
    setSelected(0);
    setTurn(0);
    setInput("");
  };

  return (
    <section class="chat-tree">
      <div class="card chat-tree-header">
        <div>
          <span class="eyebrow">Hybrid retrieval · 17 MB local index</span>
          <h2>Chat Tree</h2>
          <p class="hint">
            Each reply is a branch chosen from 10k OpenHermes pairs plus 1,200
            Qwen-distilled teacher prompts. The tree shows the prompt
            paraphrase, topic route, and the lexical + 256-bit Word2Bits scores
            behind the choice. When confidence is low it abstains instead of
            guessing. No transformer runs in this tab.
          </p>
        </div>
        <div class="chat-tree-stats">
          <Show when={index()} fallback={<span class="muted">loading index…</span>}>
            {(loaded) => (
              <>
                <span>
                  <strong>{loaded().docs.length.toLocaleString()}</strong> branches
                </span>
                <span>
                  <strong>{loaded().manifest.vocab.toLocaleString()}</strong> words
                </span>
                <span>
                  <strong>{(loaded().manifest.paraphraseTop1 * 100).toFixed(0)}%</strong>{" "}
                  teacher paraphrase
                </span>
              </>
            )}
          </Show>
        </div>
      </div>

      <Show when={error()}>
        <div class="banner error">
          <span>Chat Tree failed to load: {error()}</span>
        </div>
      </Show>

      <div class="chat-tree-grid">
        <section class="card chat-tree-chat">
          <div class="chat-tree-chat-head">
            <span class="eyebrow">Conversation</span>
            <button
              type="button"
              class="button ghost"
              disabled={messages().length === 0}
              onClick={reset}
            >
              Reset
            </button>
          </div>

          <div class="chat-tree-log" aria-live="polite">
            <Show
              when={messages().length > 0}
              fallback={
                <div class="chat-tree-empty">
                  <p>
                    Ask a question, or start from a suggestion. The answer is
                    retrieved from a local hybrid index, not generated, so it
                    stays predictable and offline. Nearby phrasings show up as
                    branches in the tree beside the conversation.
                  </p>
                  <div class="chat-tree-chips">
                    <For each={CHAT_TREE_SUGGESTIONS}>
                      {(suggestion) => (
                        <button
                          type="button"
                          class="chat-tree-chip"
                          onClick={() => search(suggestion)}
                        >
                          {suggestion}
                        </button>
                      )}
                    </For>
                  </div>
                </div>
              }
            >
              <For each={messages()}>
                {(message) => (
                  <div
                    class={{
                      "chat-tree-message": true,
                      [message.role]: true,
                      abstained: Boolean(message.abstained),
                    }}
                  >
                    <span class="chat-tree-role">
                      {message.role === "user" ? "you" : "chat tree"}
                    </span>
                    <p>{message.text}</p>
                    <Show when={message.branch}>
                      {(branch) => (
                        <small>
                          score {Math.round(branch().score)} ·{" "}
                          {branch().doc.group} ·{" "}
                          {originLabel(branch().doc.origin)}
                        </small>
                      )}
                    </Show>
                    <Show when={message.abstained}>
                      <small class="chat-tree-warning">
                        abstained · below the confidence threshold
                      </small>
                    </Show>
                    <Show when={message.lowConfidence}>
                      <small class="chat-tree-warning">
                        low-confidence branch chosen
                      </small>
                    </Show>
                  </div>
                )}
              </For>
            </Show>
          </div>

          <div class="chat-tree-compose">
            <textarea
              rows="2"
              placeholder="Ask something… (Enter sends, Shift+Enter adds a line)"
              value={input()}
              onInput={(event) => setInput(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  search(input());
                }
              }}
            />
            <button
              type="button"
              class="button primary"
              disabled={loading() || !input().trim() || busy()}
              onClick={() => search(input())}
            >
              {busy() ? "Searching…" : "Send"}
            </button>
          </div>
        </section>

        <section class="card chat-tree-tree">
          <div class="chat-tree-chat-head">
            <span class="eyebrow">Retrieval tree</span>
            <Show when={tree()}>
              {(result) => (
                <span
                  class={{
                    "chat-tree-confidence": true,
                    abstained: result().confidence < abstainThreshold(),
                  }}
                >
                  {result().confidence < abstainThreshold()
                    ? "abstained"
                    : confidenceLabel(result().confidence)}{" "}
                  · {Math.round(result().confidence * 100)}%
                </span>
              )}
            </Show>
          </div>

          <Show
            when={tree()}
            fallback={
              <p class="hint">
                The ranked branches for each message appear here. Click a branch
                to swap the reply without sending another turn.
              </p>
            }
          >
            {(result) => (
              <>
                <div class="chat-tree-root">
                  <span>query</span>
                  <p>{result().query}</p>
                  <div class="chat-tree-root-meta">
                    <span>route: {result().predictedGroup}</span>
                    <span>coverage: {Math.round(result().coverage * 100)}%</span>
                  </div>
                  <div class="chat-tree-meter">
                    <i
                      style={{ width: scoreWidth(result().confidence * 1000) }}
                    />
                  </div>
                </div>

                <Show
                  when={result().branches.length > 0}
                  fallback={
                    <p class="hint">
                      No candidate branch cleared the score floor. The hybrid
                      index covers 10k OpenHermes prompts plus the teacher
                      corpus; try a nearby phrasing.
                    </p>
                  }
                >
                  <ol class="chat-tree-branches">
                    <For each={result().branches}>
                      {(branch, position) => (
                        <li>
                          <BranchCard
                            branch={branch}
                            index={position()}
                            selected={selected() === position()}
                            lowConfidence={
                              result().confidence < abstainThreshold()
                            }
                            onChoose={() => chooseBranch(branch, position())}
                          />
                        </li>
                      )}
                    </For>
                  </ol>
                </Show>
              </>
            )}
          </Show>
        </section>
      </div>
    </section>
  );
}
