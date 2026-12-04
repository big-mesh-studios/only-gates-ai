/* Native suffix-array chat CLI: backoff next-token counts, no matmuls. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ALPHABET 32768
#define MAX_SCAN 50000
#define MAX_CONTEXT 64
#define MAX_SEQ 4096

static uint16_t *g_tokens;
static uint32_t *g_sa;
static int32_t g_n;
static uint32_t g_unigram[ALPHABET];
static uint64_t g_unigram_total;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int compare_suffix(uint32_t position, const uint16_t *context, int length) {
    for (int offset = 0; offset < length; offset++) {
        uint32_t index = position + (uint32_t)offset;
        if (index >= (uint32_t)g_n) return -1;
        uint16_t actual = g_tokens[index];
        if (actual < context[offset]) return -1;
        if (actual > context[offset]) return 1;
    }
    return 0;
}

static uint32_t lower_bound(const uint16_t *context, int length) {
    uint32_t lo = 0, hi = (uint32_t)g_n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int cmp = compare_suffix(g_sa[mid], context, length);
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void range_for(const uint16_t *context, int length, uint32_t *lo, uint32_t *hi) {
    uint16_t upper[MAX_CONTEXT + 1];
    memcpy(upper, context, (size_t)length * sizeof(uint16_t));
    upper[length] = ALPHABET;
    *lo = lower_bound(context, length);
    *hi = lower_bound(upper, length + 1);
}

static int is_banned(int token, const uint16_t *banned, int banned_len) {
    for (int i = 0; i < banned_len; i++) if (banned[i] == token) return 1;
    return 0;
}

static uint32_t xs(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

static int choose_next(const uint16_t *history, int history_len,
                       const uint16_t *banned, int banned_len,
                       int greedy, uint32_t *state,
                       uint32_t *counts, uint32_t *touched, int *touched_len) {
    *touched_len = 0;
    for (int length = history_len < MAX_CONTEXT ? history_len : MAX_CONTEXT;
         length > 0; length--) {
        uint32_t lo, hi;
        range_for(history + history_len - length, length, &lo, &hi);
        uint32_t total = hi - lo;
        if (total == 0) continue;
        uint32_t step = total > MAX_SCAN ? total / MAX_SCAN : 1;
        uint64_t produced = 0;
        for (uint32_t index = lo; index < hi; index += step) {
            uint32_t position = g_sa[index] + (uint32_t)length;
            if (position >= (uint32_t)g_n) continue;
            uint16_t token = g_tokens[position];
            if (counts[token] == 0) touched[(*touched_len)++] = token;
            counts[token] += step;
            produced += step;
        }
        if (produced > 0) {
            uint64_t total_allowed = 0;
            uint32_t best = 0, best_count = 0;
            int best_set = 0;
            for (int i = 0; i < *touched_len; i++) {
                uint32_t token = touched[i];
                if (is_banned((int)token, banned, banned_len)) continue;
                uint32_t count = counts[token];
                total_allowed += count;
                if (!best_set || count > best_count || (count == best_count && token < best)) {
                    best_set = 1;
                    best = token;
                    best_count = count;
                }
            }
            if (total_allowed > 0) {
                int chosen = -1;
                if (greedy) {
                    chosen = (int)best;
                } else {
                    uint32_t draw = xs(state) % (uint32_t)total_allowed;
                    for (int i = 0; i < *touched_len; i++) {
                        uint32_t token = touched[i];
                        if (is_banned((int)token, banned, banned_len)) continue;
                        if (draw < counts[token]) { chosen = (int)token; break; }
                        draw -= counts[token];
                    }
                }
                for (int i = 0; i < *touched_len; i++) counts[touched[i]] = 0;
                return chosen;
            }
        }
        for (int i = 0; i < *touched_len; i++) counts[touched[i]] = 0;
        *touched_len = 0;
    }

    /* Unigram fallback. */
    uint64_t total_allowed = 0;
    uint32_t best = 0, best_count = 0;
    int best_set = 0;
    for (int token = 0; token < ALPHABET; token++) {
        uint32_t count = g_unigram[token];
        if (count == 0 || is_banned(token, banned, banned_len)) continue;
        total_allowed += count;
        if (counts[token] == 0) touched[(*touched_len)++] = (uint32_t)token;
        counts[token] = count;
        if (!best_set || count > best_count || (count == best_count && (uint32_t)token < best)) {
            best_set = 1;
            best = (uint32_t)token;
            best_count = count;
        }
    }
    int chosen = -1;
    if (total_allowed > 0) {
        if (greedy) {
            chosen = (int)best;
        } else {
            uint32_t draw = xs(state) % (uint32_t)total_allowed;
            for (int i = 0; i < *touched_len; i++) {
                uint32_t token = touched[i];
                if (draw < counts[token]) { chosen = (int)token; break; }
                draw -= counts[token];
            }
        }
    }
    for (int i = 0; i < *touched_len; i++) counts[touched[i]] = 0;
    return chosen;
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr,
                "usage: %s tokens.u16 sa.u32 prompts.bin out.bin max_new greedy end_id banned_csv\n",
                argv[0]);
        return 2;
    }
    FILE *tokens_file = fopen(argv[1], "rb");
    FILE *sa_file = fopen(argv[2], "rb");
    if (!tokens_file || !sa_file) { perror("tokens/sa"); return 1; }
    fseek(tokens_file, 0, SEEK_END);
    long token_bytes = ftell(tokens_file);
    fseek(tokens_file, 0, SEEK_SET);
    g_n = (int32_t)(token_bytes / 2);
    g_tokens = (uint16_t *)malloc((size_t)g_n * 2);
    g_sa = (uint32_t *)malloc((size_t)g_n * 4);
    if (!g_tokens || !g_sa) { fprintf(stderr, "oom\n"); return 1; }
    if (fread(g_tokens, 2, (size_t)g_n, tokens_file) != (size_t)g_n) return 1;
    if (fread(g_sa, 4, (size_t)g_n, sa_file) != (size_t)g_n) return 1;
    fclose(tokens_file); fclose(sa_file);
    for (int32_t i = 0; i < g_n; i++) {
        g_unigram[g_tokens[i]] += 1;
        g_unigram_total += 1;
    }

    const char *out_path = argv[4];
    int max_new = atoi(argv[5]);
    int greedy = atoi(argv[6]);
    int end_id = atoi(argv[7]);
    uint16_t banned[256];
    int banned_len = 0;
    {
        const char *cursor = argv[8];
        while (*cursor && banned_len < 256) {
            char *end = NULL;
            long value = strtol(cursor, &end, 10);
            if (end == cursor) break;
            banned[banned_len++] = (uint16_t)value;
            cursor = end;
            if (*cursor == ',') cursor++;
        }
    }

    FILE *prompt_file = fopen(argv[3], "rb");
    FILE *out_file = fopen(out_path, "wb");
    if (!prompt_file || !out_file) { perror("prompt/out"); return 1; }

    uint32_t *counts = (uint32_t *)calloc(ALPHABET, 4);
    uint32_t *touched = (uint32_t *)malloc(ALPHABET * 4);
    if (!counts || !touched) { fprintf(stderr, "oom\n"); return 1; }

    uint32_t prompt_count = 0;
    uint64_t token_count = 0;
    double start = now_ms();
    for (;;) {
        uint32_t length = 0;
        if (fread(&length, 4, 1, prompt_file) != 1) break;
        uint16_t *prompt = (uint16_t *)malloc((size_t)length * 2);
        if (!prompt || fread(prompt, 2, length, prompt_file) != length) return 1;
        uint16_t *history = (uint16_t *)malloc(MAX_SEQ * 2);
        uint16_t *out = (uint16_t *)malloc((size_t)max_new * 2);
        int history_len = length < MAX_SEQ ? (int)length : MAX_SEQ;
        memcpy(history, prompt + (length - history_len), (size_t)history_len * 2);
        uint32_t state = 12345u + prompt_count;
        int produced = 0;
        for (int step = 0; step < max_new; step++) {
            int touched_len = 0;
            int token = choose_next(history, history_len, banned, banned_len,
                                    greedy, &state, counts, touched, &touched_len);
            if (token < 0) break;
            out[produced++] = (uint16_t)token;
            if (token == end_id) break;
            if (history_len >= MAX_SEQ) {
                memmove(history, history + 1, (MAX_SEQ - 1) * 2);
                history_len = MAX_SEQ - 1;
            }
            history[history_len++] = (uint16_t)token;
        }
        uint32_t produced_u32 = (uint32_t)produced;
        fwrite(&produced_u32, 4, 1, out_file);
        if (produced > 0) fwrite(out, 2, (size_t)produced, out_file);
        token_count += produced_u32;
        prompt_count += 1;
        free(prompt); free(history); free(out);
    }
    double elapsed = now_ms() - start;
    printf("prompts=%u tokens=%llu elapsed=%.1f ms tokens_per_sec=%.1f\n",
           prompt_count, (unsigned long long)token_count, elapsed,
           token_count > 0 ? (double)token_count * 1000.0 / elapsed : 0.0);
    fclose(prompt_file); fclose(out_file);
    free(g_tokens); free(g_sa); free(counts); free(touched);
    return 0;
}
