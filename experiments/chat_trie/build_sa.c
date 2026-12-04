#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libsais.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s train-tokens.u16 sa.u32 alphabet-size\n", argv[0]);
        return 2;
    }
    const char *input = argv[1];
    const char *output = argv[2];
    int32_t alphabet = (int32_t)strtol(argv[3], NULL, 10);
    if (alphabet <= 0) return 2;

    FILE *handle = fopen(input, "rb");
    if (!handle) { perror(input); return 1; }
    fseek(handle, 0, SEEK_END);
    long bytes = ftell(handle);
    fseek(handle, 0, SEEK_SET);
    if (bytes % 2 != 0) { fprintf(stderr, "odd token file\n"); return 1; }
    int32_t n = (int32_t)(bytes / 2);
    uint16_t *tokens = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    int32_t *text = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *sa = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!tokens || !text || !sa) { fprintf(stderr, "oom\n"); return 1; }
    if (fread(tokens, sizeof(uint16_t), (size_t)n, handle) != (size_t)n) {
        fprintf(stderr, "short read\n");
        return 1;
    }
    fclose(handle);
    for (int32_t i = 0; i < n; i++) text[i] = tokens[i];

    if (libsais_int(text, sa, n, alphabet, 0) != 0) {
        fprintf(stderr, "libsais failed\n");
        return 1;
    }
    FILE *out = fopen(output, "wb");
    if (!out) { perror(output); return 1; }
    if (fwrite(sa, sizeof(int32_t), (size_t)n, out) != (size_t)n) {
        fprintf(stderr, "short write\n");
        return 1;
    }
    fclose(out);
    fprintf(stderr, "wrote %s: n=%d, alphabet=%d\n", output, n, alphabet);
    free(tokens); free(text); free(sa);
    return 0;
}
