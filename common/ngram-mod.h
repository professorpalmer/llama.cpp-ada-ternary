#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

//
// common_ngram_mod
// ref: https://github.com/ggml-org/llama.cpp/pull/19164
//

// n-gram -> next token table
//
// The table is split in buckets of WAYS slots. An n-gram hashes to one bucket and is stored there together
// with a 32-bit check value, so a lookup only returns the continuation of the same n-gram (up to a 2^-32 error
// per slot) and not the one of whatever n-gram last landed in the same slot. Different n-grams only push each
// other out when a whole bucket is full, which at the usual load (a few percent of the slots) practically never
// happens. The oldest entry of a full bucket is dropped first.
struct common_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;

    static constexpr size_t WAYS = 4;

    // size = number of slots (rounded up to a multiple of WAYS)
    common_ngram_mod(uint16_t n, size_t size);

    size_t  idx(const entry_t * tokens) const; // first slot of the bucket of the n-gram
    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return -1 if not found

    void reset();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    struct slot {
        uint32_t key;
        entry_t  val; // EMPTY if the slot is free
    };

    // 64-bit hash of the n tokens, finalized so that bucket index and check value are independent
    uint64_t hash(const entry_t * tokens) const;

    size_t n; // ngram size to hash

    size_t used;

    std::vector<slot> slots;
};
