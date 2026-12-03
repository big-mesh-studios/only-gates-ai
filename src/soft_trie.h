#ifndef SOFT_TRIE_H
#define SOFT_TRIE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Packed soft context trie + integer Q16 Naive Bayes router.
 *
 * The binary layout is produced by experiments/soft_trie/export_web.py and
 * consumed only here. All inference is integer: counts, integer sampling,
 * Q16 log-probability router scores. No floating point is used.
 */

int soft_trie_load(const uint8_t *data, uint32_t len);
void soft_trie_unload(void);
int soft_trie_intent_count(void);
int soft_trie_route(const char *text);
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
                       int out_cap);

#ifdef __cplusplus
}
#endif

#endif /* SOFT_TRIE_H */
