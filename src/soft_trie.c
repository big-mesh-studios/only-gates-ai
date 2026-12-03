/**
 * Integer-only soft context trie inference for the browser demo.
 *
 * The model is a router plus one expert context trie per intent. A trie node
 * is a token history; its parent drops the oldest token, so parent links are
 * the backoff chain. `next` edges are the next-token counts.
 *
 * The packed format is written by experiments/soft_trie/export_web.py. Keep
 * the two layouts in sync.
 */

#include "soft_trie.h"

#include <stdlib.h>
#include <string.h>

#define OGST_MAGIC "OGST"
#define OGST_VERSION 1u
#define OGST_MAX_INTENTS 64
#define OGST_MAX_SEQ 4096

typedef struct {
    uint32_t node_count;
    uint32_t next_count;
    uint32_t child_count;
    const int32_t *parent;
    const uint32_t *mass;
    const uint32_t *next_off;
    const uint32_t *next_len;
    const uint32_t *child_off;
    const uint32_t *child_len;
    const uint16_t *next_token;
    const uint32_t *next_count_val;
    const uint16_t *child_token;
    const uint32_t *child_node;
} OgstTrie;

typedef struct {
    uint8_t *owned;
    uint32_t len;
    uint32_t max_depth;
    uint32_t intent_count;
    uint32_t default_intent;
    uint32_t word_count;
    uint32_t string_count;
    const uint32_t *str_off;
    const uint16_t *str_len;
    const uint8_t *blob;
    const int32_t *log_prior;
    const int32_t *unseen;
    const int32_t *log_prob;
    OgstTrie *tries;
} OgstModel;

static OgstModel g_model;

typedef struct {
    const uint8_t *data;
    uint32_t len;
    uint32_t pos;
} Reader;

static int r_take(Reader *r, uint32_t bytes, const uint8_t **out) {
    if (bytes > r->len || r->pos > r->len - bytes) return 0;
    *out = r->data + r->pos;
    r->pos += bytes;
    return 1;
}

static int r_u32(Reader *r, uint32_t *out) {
    const uint8_t *p;
    if (!r_take(r, 4, &p)) return 0;
    *out = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return 1;
}

static void r_align4(Reader *r) {
    r->pos = (r->pos + 3u) & ~3u;
    if (r->pos > r->len) r->pos = r->len;
}

static uint16_t str_len_at(const OgstModel *m, uint32_t index) {
    uint16_t value;
    memcpy(&value, (const uint8_t *)m->str_len + index * sizeof(uint16_t),
           sizeof(value));
    return value;
}

static int compare_string(const OgstModel *m, uint32_t index,
                          const char *word, uint32_t length) {
    uint32_t offset = m->str_off[index];
    uint16_t stored_len = str_len_at(m, index);
    uint32_t common = stored_len < length ? stored_len : length;
    int cmp = memcmp(m->blob + offset, word, common);
    if (cmp != 0) return cmp;
    if (stored_len < length) return -1;
    if (stored_len > length) return 1;
    return 0;
}

static int find_word(const OgstModel *m, const char *word, uint32_t length) {
    uint32_t lo = 0;
    uint32_t hi = m->word_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int cmp = compare_string(m, m->intent_count + mid, word, length);
        if (cmp < 0) {
            lo = mid + 1;
        } else if (cmp > 0) {
            hi = mid;
        } else {
            return (int)mid;
        }
    }
    return -1;
}

int soft_trie_load(const uint8_t *data, uint32_t len) {
    soft_trie_unload();
    if (data == NULL || len < 40) return 0;

    uint8_t *owned = (uint8_t *)malloc(len);
    if (owned == NULL) return 0;
    memcpy(owned, data, len);

    Reader r = {owned, len, 0};
    const uint8_t *magic = NULL;
    if (!r_take(&r, 4, &magic) || memcmp(magic, OGST_MAGIC, 4) != 0) goto fail;

    uint32_t version, max_depth, intent_count, default_intent, word_count;
    uint32_t synonym_count, string_count, blob_size, reserved;
    if (!r_u32(&r, &version) || version != OGST_VERSION) goto fail;
    if (!r_u32(&r, &max_depth) || max_depth == 0 || max_depth > OGST_MAX_SEQ) goto fail;
    if (!r_u32(&r, &intent_count) || intent_count == 0 ||
        intent_count > OGST_MAX_INTENTS) goto fail;
    if (!r_u32(&r, &default_intent) || default_intent >= intent_count) goto fail;
    if (!r_u32(&r, &word_count)) goto fail;
    if (!r_u32(&r, &synonym_count) || synonym_count != 0) goto fail;
    if (!r_u32(&r, &string_count)) goto fail;
    if (string_count != intent_count + word_count) goto fail;
    if (!r_u32(&r, &blob_size)) goto fail;
    if (!r_u32(&r, &reserved)) goto fail;

    const uint8_t *section = NULL;
    if (!r_take(&r, string_count * 4u, &section)) goto fail;
    const uint32_t *str_off = (const uint32_t *)section;
    if (!r_take(&r, string_count * 2u, &section)) goto fail;
    const uint16_t *str_len = (const uint16_t *)section;
    r_align4(&r);
    const uint8_t *blob = NULL;
    if (!r_take(&r, blob_size, &blob)) goto fail;
    r_align4(&r);

    if (!r_take(&r, intent_count * 4u, &section)) goto fail;
    const int32_t *log_prior = (const int32_t *)section;
    if (!r_take(&r, intent_count * 4u, &section)) goto fail;
    const int32_t *unseen = (const int32_t *)section;
    if (word_count != 0 && word_count > (uint32_t)-1 / intent_count) goto fail;
    if (!r_take(&r, word_count * intent_count * 4u, &section)) goto fail;
    const int32_t *log_prob = (const int32_t *)section;

    OgstTrie *tries = (OgstTrie *)calloc(intent_count, sizeof(OgstTrie));
    if (tries == NULL) goto fail;

    for (uint32_t index = 0; index < intent_count; index++) {
        OgstTrie *trie = &tries[index];
        if (!r_u32(&r, &trie->node_count)) goto fail_tries;
        if (!r_u32(&r, &trie->next_count)) goto fail_tries;
        if (!r_u32(&r, &trie->child_count)) goto fail_tries;
        if (trie->node_count == 0) goto fail_tries;

        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->parent = (const int32_t *)section;
        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->mass = (const uint32_t *)section;
        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->next_off = (const uint32_t *)section;
        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->next_len = (const uint32_t *)section;
        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->child_off = (const uint32_t *)section;
        if (!r_take(&r, trie->node_count * 4u, &section)) goto fail_tries;
        trie->child_len = (const uint32_t *)section;

        if (!r_take(&r, trie->next_count * 2u, &section)) goto fail_tries;
        trie->next_token = (const uint16_t *)section;
        r_align4(&r);
        if (!r_take(&r, trie->next_count * 4u, &section)) goto fail_tries;
        trie->next_count_val = (const uint32_t *)section;

        if (!r_take(&r, trie->child_count * 2u, &section)) goto fail_tries;
        trie->child_token = (const uint16_t *)section;
        r_align4(&r);
        if (!r_take(&r, trie->child_count * 4u, &section)) goto fail_tries;
        trie->child_node = (const uint32_t *)section;
    }

    g_model.owned = owned;
    g_model.len = len;
    g_model.max_depth = max_depth;
    g_model.intent_count = intent_count;
    g_model.default_intent = default_intent;
    g_model.word_count = word_count;
    g_model.string_count = string_count;
    g_model.str_off = str_off;
    g_model.str_len = str_len;
    g_model.blob = blob;
    g_model.log_prior = log_prior;
    g_model.unseen = unseen;
    g_model.log_prob = log_prob;
    g_model.tries = tries;
    return 1;

fail_tries:
    free(tries);
fail:
    free(owned);
    return 0;
}

void soft_trie_unload(void) {
    free(g_model.tries);
    free(g_model.owned);
    memset(&g_model, 0, sizeof(g_model));
}

int soft_trie_intent_count(void) {
    return (int)g_model.intent_count;
}

int soft_trie_route(const char *text) {
    if (g_model.owned == NULL || text == NULL) return -1;
    int32_t scores[OGST_MAX_INTENTS];
    for (uint32_t intent = 0; intent < g_model.intent_count; intent++) {
        scores[intent] = g_model.log_prior[intent];
    }

    const unsigned char *cursor = (const unsigned char *)text;
    char word[128];
    uint32_t word_len = 0;

    for (;;) {
        unsigned char ch = *cursor++;
        if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch + ('a' - 'A'));
        int is_start = (ch >= 'a' && ch <= 'z') || ch == '_';
        int is_cont = is_start || (ch >= '0' && ch <= '9');

        if (word_len == 0) {
            if (is_start) word[word_len++] = (char)ch;
        } else if (is_cont) {
            if (word_len + 1 < sizeof(word)) word[word_len++] = (char)ch;
        } else {
            int index = find_word(&g_model, word, word_len);
            if (index >= 0) {
                const int32_t *row =
                    g_model.log_prob + (size_t)index * g_model.intent_count;
                for (uint32_t intent = 0; intent < g_model.intent_count; intent++) {
                    scores[intent] += row[intent];
                }
            } else {
                for (uint32_t intent = 0; intent < g_model.intent_count; intent++) {
                    scores[intent] += g_model.unseen[intent];
                }
            }
            word_len = 0;
            if (is_start) word[word_len++] = (char)ch;
        }
        if (ch == 0) break;
    }

    int best = 0;
    for (uint32_t intent = 1; intent < g_model.intent_count; intent++) {
        if (scores[intent] > scores[best]) best = (int)intent;
    }
    return best;
}

static int binary_search_child(const OgstTrie *trie, uint32_t node,
                               uint16_t token, uint32_t *child_out) {
    uint32_t offset = trie->child_off[node];
    uint32_t length = trie->child_len[node];
    uint32_t lo = 0;
    uint32_t hi = length;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        uint16_t candidate = trie->child_token[offset + mid];
        if (candidate < token) {
            lo = mid + 1;
        } else if (candidate > token) {
            hi = mid;
        } else {
            *child_out = trie->child_node[offset + mid];
            return 1;
        }
    }
    return 0;
}

static uint32_t find_node(const OgstTrie *trie, const uint16_t *history,
                          uint32_t end, uint32_t max_depth) {
    uint32_t node = 0;
    uint32_t limit = end < max_depth ? end : max_depth;
    for (uint32_t depth = 1; depth <= limit; depth++) {
        uint32_t child = 0;
        if (!binary_search_child(trie, node, history[end - depth], &child)) {
            break;
        }
        node = child;
    }
    return node;
}

static int is_banned(uint16_t token, const uint16_t *banned, int banned_len) {
    for (int index = 0; index < banned_len; index++) {
        if (banned[index] == token) return 1;
    }
    return 0;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

static int choose_token(const OgstTrie *trie, uint32_t node,
                        const uint16_t *banned, int banned_len, int greedy,
                        uint32_t *state) {
    while (node != 0 && trie->next_len[node] == 0) {
        int32_t parent = trie->parent[node];
        if (parent < 0) break;
        node = (uint32_t)parent;
    }
    uint32_t offset = trie->next_off[node];
    uint32_t length = trie->next_len[node];
    if (length == 0) return -1;

    uint64_t total = 0;
    uint32_t best_token = 0;
    uint32_t best_count = 0;
    int best_set = 0;
    for (uint32_t index = 0; index < length; index++) {
        uint16_t token = trie->next_token[offset + index];
        if (is_banned(token, banned, banned_len)) continue;
        uint32_t count = trie->next_count_val[offset + index];
        total += count;
        if (!best_set || count > best_count ||
            (count == best_count && token < best_token)) {
            best_set = 1;
            best_token = token;
            best_count = count;
        }
    }
    if (total == 0 || !best_set) return -1;
    if (greedy) return (int)best_token;

    uint32_t draw = xorshift32(state) % (uint32_t)total;
    for (uint32_t index = 0; index < length; index++) {
        uint16_t token = trie->next_token[offset + index];
        if (is_banned(token, banned, banned_len)) continue;
        uint32_t count = trie->next_count_val[offset + index];
        if (draw < count) return (int)token;
        draw -= count;
    }
    return -1;
}

int soft_trie_generate(int intent,
                       const uint16_t *prompt,
                       int prompt_len,
                       const uint16_t *banned,
                       int banned_len,
                       int max_new,
                       uint32_t seed,
                       int greedy,
                       int end_token,
                       uint16_t *out,
                       int out_cap) {
    if (g_model.owned == NULL || prompt == NULL || out == NULL) return -1;
    if (intent < 0 || (uint32_t)intent >= g_model.intent_count) {
        intent = (int)g_model.default_intent;
    }
    if (max_new < 0) max_new = 0;
    if (prompt_len < 0) prompt_len = 0;
    if (prompt_len > OGST_MAX_SEQ) prompt_len = OGST_MAX_SEQ;

    uint16_t history[OGST_MAX_SEQ];
    memcpy(history, prompt, (size_t)prompt_len * sizeof(uint16_t));
    uint32_t length = (uint32_t)prompt_len;
    const OgstTrie *trie = &g_model.tries[(uint32_t)intent];
    uint32_t node = find_node(trie, history, length, g_model.max_depth);
    uint32_t state = seed ? seed : 0x9e3779b9u;
    int produced = 0;

    for (int step = 0; step < max_new && produced < out_cap; step++) {
        int token = choose_token(trie, node, banned, banned_len, greedy, &state);
        if (token < 0) break;
        out[produced++] = (uint16_t)token;
        if (token == end_token) break;
        if (length >= OGST_MAX_SEQ) break;
        history[length++] = (uint16_t)token;
        node = find_node(trie, history, length, g_model.max_depth);
    }
    return produced;
}
