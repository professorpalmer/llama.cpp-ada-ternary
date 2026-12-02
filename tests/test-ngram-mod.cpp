// common_ngram_mod: compare against a reference map (exact n-gram -> newest continuation)
#include "ngram-mod.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

using entry_t = common_ngram_mod::entry_t;

// n-gram windows of a token stream with repeated passages (like a prompt that contains the text it later quotes)
static std::vector<entry_t> make_stream(std::mt19937 & rng, size_t len, int vocab) {
    std::vector<entry_t> s;
    while (s.size() < len) {
        if (s.size() > 1000 && rng() % 4 == 0) {
            const size_t from = rng() % (s.size() - 500);
            const size_t cnt  = 50 + rng() % 300;
            for (size_t i = 0; i < cnt && s.size() < len; ++i) {
                s.push_back(s[from + i]);
            }
        } else {
            for (size_t i = 0; i < 100 && s.size() < len; ++i) {
                s.push_back((entry_t) (rng() % vocab));
            }
        }
    }
    return s;
}

int main() {
    std::mt19937 rng(1234);

    // 1) light load: every stored n-gram is found with its newest continuation, unknown n-grams are not found
    {
        const size_t n = 24;
        common_ngram_mod mod(n, 4 * 1024 * 1024);
        const auto s = make_stream(rng, 200000, 150000);

        std::map<std::vector<entry_t>, entry_t> ref;
        for (size_t i = 0; i + n < s.size(); ++i) {
            mod.add(s.data() + i);
            ref[std::vector<entry_t>(s.begin() + i, s.begin() + i + n)] = s[i + n];
        }

        size_t wrong = 0, missing = 0;
        for (const auto & kv : ref) {
            const entry_t v = mod.get(kv.first.data());
            if (v == common_ngram_mod::EMPTY) { missing++; } else if (v != kv.second) { wrong++; }
        }
        printf("light load: %zu distinct n-grams, used %zu, missing %zu, wrong %zu\n", ref.size(), mod.get_used(), missing, wrong);
        CHECK(wrong == 0);
        CHECK(missing == 0);
        CHECK(mod.get_used() == ref.size());

        size_t foreign = 0;
        for (int t = 0; t < 200000; ++t) {
            std::vector<entry_t> q(n);
            for (auto & x : q) { x = (entry_t) (rng() % 150000) + 200000; } // ids never used in the stream
            if (mod.get(q.data()) != common_ngram_mod::EMPTY) { foreign++; }
        }
        printf("light load: %zu foreign hits in 200000 unknown lookups\n", foreign);
        CHECK(foreign == 0);

        mod.reset();
        CHECK(mod.get_used() == 0);
        CHECK(mod.get(s.data()) == common_ngram_mod::EMPTY);
    }

    // 2) heavy load (tiny table): never a wrong continuation, only missing ones; the used counter stays in range
    {
        const size_t n = 8;
        common_ngram_mod mod(n, 4096);
        const auto s = make_stream(rng, 100000, 1000);

        std::map<std::vector<entry_t>, entry_t> ref;
        for (size_t i = 0; i + n < s.size(); ++i) {
            mod.add(s.data() + i);
            ref[std::vector<entry_t>(s.begin() + i, s.begin() + i + n)] = s[i + n];
        }

        size_t wrong = 0, found = 0;
        for (const auto & kv : ref) {
            const entry_t v = mod.get(kv.first.data());
            if (v != common_ngram_mod::EMPTY) { found++; if (v != kv.second) { wrong++; } }
        }
        printf("heavy load: %zu distinct n-grams in %zu slots, found %zu, wrong %zu, used %zu\n", ref.size(), mod.size(), found, wrong, mod.get_used());
        CHECK(wrong == 0);
        CHECK(mod.get_used() <= mod.size());
        CHECK(found > 0);
    }

    // 3) size handling
    {
        common_ngram_mod mod(4, 10);
        CHECK(mod.size() % common_ngram_mod::WAYS == 0);
        CHECK(mod.size() >= 10);
        common_ngram_mod mod2(4, 0);
        CHECK(mod2.size() >= common_ngram_mod::WAYS);
    }

    printf("OK\n");
    return 0;
}
