#include "ngram-mod.h"

#include <algorithm>

//
// common_ngram_mod
//

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    slots.resize(std::max<size_t>(WAYS, (size + WAYS - 1) / WAYS * WAYS));

    reset();
}

uint64_t common_ngram_mod::hash(const entry_t * tokens) const {
    uint64_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + tokens[i];
    }

    // murmur3 finalizer: spread all input bits over the whole word
    res ^= res >> 33;
    res *= 0xff51afd7ed558ccdULL;
    res ^= res >> 33;
    res *= 0xc4ceb9fe1a85ec53ULL;
    res ^= res >> 33;

    return res;
}

size_t common_ngram_mod::idx(const entry_t * tokens) const {
    return (size_t) ((uint32_t) hash(tokens) % (slots.size() / WAYS)) * WAYS;
}

void common_ngram_mod::add(const entry_t * tokens) {
    const uint64_t h   = hash(tokens);
    const uint32_t key = (uint32_t) (h >> 32);

    slot * b = slots.data() + (size_t) ((uint32_t) h % (slots.size() / WAYS)) * WAYS;

    // same n-gram: the newest continuation wins
    for (size_t w = 0; w < WAYS; ++w) {
        if (b[w].val != EMPTY && b[w].key == key) {
            b[w].val = tokens[n];
            return;
        }
    }

    // free slot
    for (size_t w = 0; w < WAYS; ++w) {
        if (b[w].val == EMPTY) {
            b[w] = { key, tokens[n] };
            used++;
            return;
        }
    }

    // bucket full: drop the oldest entry (slots fill from the front, so slot 0 is the oldest)
    for (size_t w = 0; w + 1 < WAYS; ++w) {
        b[w] = b[w + 1];
    }
    b[WAYS - 1] = { key, tokens[n] };
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    const uint64_t h   = hash(tokens);
    const uint32_t key = (uint32_t) (h >> 32);

    const slot * b = slots.data() + (size_t) ((uint32_t) h % (slots.size() / WAYS)) * WAYS;

    for (size_t w = 0; w < WAYS; ++w) {
        if (b[w].val != EMPTY && b[w].key == key) {
            return b[w].val;
        }
    }

    return EMPTY;
}

void common_ngram_mod::reset() {
    std::fill(slots.begin(), slots.end(), slot{ 0, EMPTY });
    used = 0;
}

size_t common_ngram_mod::get_n() const {
    return n;
}

size_t common_ngram_mod::get_used() const {
    return used;
}

size_t common_ngram_mod::size() const {
    return slots.size();
}

size_t common_ngram_mod::size_bytes() const {
    return slots.size() * sizeof(slots[0]);
}
