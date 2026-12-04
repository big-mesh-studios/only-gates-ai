/**
 * Build a single-intent packed context trie for the chat spike.
 *
 * Output uses the same layout as experiments/soft_trie/export_web.py and the
 * native reader in src/soft_trie.c, so the chat trie reuses the tested integer
 * backoff/sampling code.
 *
 *   build_chat_trie tokens.u16 out.bin max-depth
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

struct Entry {
    uint64_t key;
    uint32_t value;
};

static void write_u32(FILE *out, uint32_t value) { fwrite(&value, 4, 1, out); }
static void write_i32(FILE *out, int32_t value) { fwrite(&value, 4, 1, out); }
static void write_u16(FILE *out, uint16_t value) { fwrite(&value, 2, 1, out); }
static void pad4(FILE *out) {
    long position = ftell(out);
    while (position % 4) {
        fputc(0, out);
        position++;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s tokens.u16 out.bin max-depth\n", argv[0]);
        return 2;
    }
    const char *input = argv[1];
    const char *output = argv[2];
    int max_depth = atoi(argv[3]);
    if (max_depth < 1) return 2;

    FILE *handle = fopen(input, "rb");
    if (!handle) { perror(input); return 1; }
    fseek(handle, 0, SEEK_END);
    long bytes = ftell(handle);
    fseek(handle, 0, SEEK_SET);
    int32_t n = (int32_t)(bytes / 2);
    uint16_t *tokens = (uint16_t *)malloc((size_t)n * 2);
    if (!tokens || fread(tokens, 2, (size_t)n, handle) != (size_t)n) {
        fprintf(stderr, "read failed\n");
        return 1;
    }
    fclose(handle);

    std::vector<int32_t> parent;
    std::vector<uint32_t> mass;
    parent.reserve((size_t)n);
    mass.reserve((size_t)n);
    parent.push_back(-1);
    mass.push_back(0);

    std::unordered_map<uint64_t, uint32_t> children;
    std::unordered_map<uint64_t, uint32_t> next_counts;
    children.reserve((size_t)n * 2);
    next_counts.reserve((size_t)n * 3);
    children.max_load_factor(0.7f);
    next_counts.max_load_factor(0.7f);

    auto child_of = [&](uint32_t node, uint16_t token) -> uint32_t {
        uint64_t key = ((uint64_t)node << 16) | token;
        auto found = children.find(key);
        if (found != children.end()) return found->second;
        uint32_t child = (uint32_t)parent.size();
        parent.push_back((int32_t)node);
        mass.push_back(0);
        children.emplace(key, child);
        return child;
    };

    auto observe = [&](uint32_t node, uint16_t token) {
        uint64_t key = ((uint64_t)node << 16) | token;
        next_counts[key] += 1;
        mass[node] += 1;
    };

    for (int32_t i = 1; i < n; i++) {
        uint32_t node = 0;
        observe(0, (uint16_t)tokens[i]);
        int limit = i < max_depth ? i : max_depth;
        for (int depth = 0; depth < limit; depth++) {
            node = child_of(node, (uint16_t)tokens[i - 1 - depth]);
            observe(node, (uint16_t)tokens[i]);
        }
    }

    std::vector<Entry> child_entries;
    std::vector<Entry> next_entries;
    child_entries.reserve(children.size());
    next_entries.reserve(next_counts.size());
    for (const auto &item : children) {
        child_entries.push_back({item.first, item.second});
    }
    for (const auto &item : next_counts) {
        next_entries.push_back({item.first, item.second});
    }
    std::sort(child_entries.begin(), child_entries.end(),
              [](const Entry &a, const Entry &b) { return a.key < b.key; });
    std::sort(next_entries.begin(), next_entries.end(),
              [](const Entry &a, const Entry &b) { return a.key < b.key; });

    uint32_t node_count = (uint32_t)parent.size();
    std::vector<uint32_t> child_off(node_count, 0);
    std::vector<uint32_t> child_len(node_count, 0);
    std::vector<uint32_t> next_off(node_count, 0);
    std::vector<uint32_t> next_len(node_count, 0);
    std::vector<uint16_t> child_tokens;
    std::vector<uint32_t> child_nodes;
    std::vector<uint16_t> next_tokens;
    std::vector<uint32_t> next_values;
    child_tokens.reserve(child_entries.size());
    child_nodes.reserve(child_entries.size());
    next_tokens.reserve(next_entries.size());
    next_values.reserve(next_entries.size());

    for (const Entry &entry : child_entries) {
        uint32_t node = (uint32_t)(entry.key >> 16);
        if (child_len[node] == 0) child_off[node] = (uint32_t)child_tokens.size();
        child_len[node] += 1;
        child_tokens.push_back((uint16_t)(entry.key & 0xFFFFu));
        child_nodes.push_back(entry.value);
    }
    for (const Entry &entry : next_entries) {
        uint32_t node = (uint32_t)(entry.key >> 16);
        if (next_len[node] == 0) next_off[node] = (uint32_t)next_tokens.size();
        next_len[node] += 1;
        next_tokens.push_back((uint16_t)(entry.key & 0xFFFFu));
        next_values.push_back(entry.value);
    }

    FILE *out = fopen(output, "wb");
    if (!out) { perror(output); return 1; }
    fwrite("OGST", 1, 4, out);
    write_u32(out, 1);                 // version
    write_u32(out, (uint32_t)max_depth);
    write_u32(out, 1);                 // intent_count
    write_u32(out, 0);                 // default_intent
    write_u32(out, 0);                 // word_count
    write_u32(out, 0);                 // synonym_count
    write_u32(out, 1);                 // string_count
    write_u32(out, 4);                 // string_blob_size
    write_u32(out, 0);                 // reserved
    write_u32(out, 0);                 // string offset 0
    write_u16(out, 4);                 // string length 0
    pad4(out);
    fwrite("chat", 1, 4, out);
    pad4(out);
    write_i32(out, 0);                 // log_prior[0]
    write_i32(out, 0);                 // unseen[0]
    write_u32(out, node_count);
    write_u32(out, (uint32_t)next_tokens.size());
    write_u32(out, (uint32_t)child_tokens.size());
    for (uint32_t value : parent) write_i32(out, value);
    for (uint32_t value : mass) write_u32(out, value);
    for (uint32_t value : next_off) write_u32(out, value);
    for (uint32_t value : next_len) write_u32(out, value);
    for (uint32_t value : child_off) write_u32(out, value);
    for (uint32_t value : child_len) write_u32(out, value);
    for (uint16_t value : next_tokens) write_u16(out, value);
    pad4(out);
    for (uint32_t value : next_values) write_u32(out, value);
    for (uint16_t value : child_tokens) write_u16(out, value);
    pad4(out);
    for (uint32_t value : child_nodes) write_u32(out, value);
    fclose(out);

    fprintf(stderr,
            "wrote %s: tokens=%d depth=%d nodes=%u child_edges=%zu next_edges=%zu\n",
            output, n, max_depth, node_count, child_tokens.size(), next_tokens.size());
    free(tokens);
    return 0;
}
