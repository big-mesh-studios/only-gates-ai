/* Native benchmark CLI for the packed chat context trie. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "soft_trie.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int parse_banned(const char *text, uint16_t *out, int cap) {
    int count = 0;
    const char *cursor = text;
    while (*cursor && count < cap) {
        char *end = NULL;
        long value = strtol(cursor, &end, 10);
        if (end == cursor) break;
        out[count++] = (uint16_t)value;
        cursor = end;
        if (*cursor == ',') cursor++;
    }
    return count;
}

int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr,
                "usage: %s model.bin prompts.bin out.bin max_new greedy end_id banned_csv\n",
                argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *prompt_path = argv[2];
    const char *out_path = argv[3];
    int max_new = atoi(argv[4]);
    int greedy = atoi(argv[5]);
    int end_id = atoi(argv[6]);
    uint16_t banned[256];
    int banned_len = parse_banned(argv[7], banned, 256);

    FILE *model_file = fopen(model_path, "rb");
    if (!model_file) { perror(model_path); return 1; }
    fseek(model_file, 0, SEEK_END);
    long model_bytes = ftell(model_file);
    fseek(model_file, 0, SEEK_SET);
    uint8_t *model = (uint8_t *)malloc((size_t)model_bytes);
    if (!model || fread(model, 1, (size_t)model_bytes, model_file) != (size_t)model_bytes) {
        fprintf(stderr, "model read failed\n");
        return 1;
    }
    fclose(model_file);
    double load_start = now_ms();
    if (!soft_trie_load(model, (uint32_t)model_bytes)) {
        fprintf(stderr, "soft_trie_load failed\n");
        return 1;
    }
    free(model);
    printf("loaded intents=%d in %.1f ms\n", soft_trie_intent_count(), now_ms() - load_start);

    FILE *prompt_file = fopen(prompt_path, "rb");
    FILE *out_file = fopen(out_path, "wb");
    if (!prompt_file || !out_file) { perror("prompt/out"); return 1; }

    uint32_t prompt_count = 0;
    uint64_t token_count = 0;
    double start = now_ms();
    for (;;) {
        uint32_t length = 0;
        if (fread(&length, 4, 1, prompt_file) != 1) break;
        uint16_t *prompt = (uint16_t *)malloc((size_t)length * 2);
        if (!prompt || fread(prompt, 2, length, prompt_file) != length) {
            fprintf(stderr, "prompt read failed\n");
            return 1;
        }
        uint16_t *out = (uint16_t *)malloc((size_t)max_new * 2);
        int produced = soft_trie_generate(
            0, prompt, (int)length, banned, banned_len,
            max_new, 12345u + prompt_count, greedy, end_id, out, max_new);
        if (produced < 0) produced = 0;
        uint32_t produced_u32 = (uint32_t)produced;
        fwrite(&produced_u32, 4, 1, out_file);
        if (produced > 0) fwrite(out, 2, (size_t)produced, out_file);
        token_count += produced_u32;
        prompt_count += 1;
        free(prompt);
        free(out);
    }
    fclose(prompt_file);
    fclose(out_file);
    double elapsed = now_ms() - start;
    printf("prompts=%u tokens=%llu elapsed=%.1f ms tokens_per_sec=%.1f\n",
           prompt_count, (unsigned long long)token_count, elapsed,
           token_count > 0 ? (double)token_count * 1000.0 / elapsed : 0.0);
    soft_trie_unload();
    return 0;
}
