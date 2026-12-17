#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t ESCAPE_CP = 0xE000u;
constexpr int32_t CP_BASE = 0x1000000;

static inline bool is_pua_cp(uint32_t cp) noexcept {
    return (cp >= 0xE000u && cp <= 0xF8FFu) ||
           (cp >= 0xF0000u && cp <= 0xF0FFFu) ||
           (cp >= 0x100000u && cp <= 0x10FFFFu);
}

// Lookup table for [A-Za-z0-9_'-]
static uint8_t IS_WORD_ASCII[128];
static bool TABLES_INITIALIZED = false;

static void init_static_tables() {
    if (TABLES_INITIALIZED) return;
    std::memset(IS_WORD_ASCII, 0, sizeof(IS_WORD_ASCII));
    for (int c = 'A'; c <= 'Z'; ++c) IS_WORD_ASCII[c] = 1;
    for (int c = 'a'; c <= 'z'; ++c) IS_WORD_ASCII[c] = 1;
    for (int c = '0'; c <= '9'; ++c) IS_WORD_ASCII[c] = 1;
    IS_WORD_ASCII[static_cast<int>('_')] = 1;
    IS_WORD_ASCII[static_cast<int>('\'')] = 1;
    IS_WORD_ASCII[static_cast<int>('-')] = 1;
    TABLES_INITIALIZED = true;
}

static inline bool is_word_cp(uint32_t cp) noexcept {
    return cp < 128u && IS_WORD_ASCII[cp] != 0;
}

// Fast FNV-1a / wyhash-style 64-bit string hash
static inline uint64_t hash_bytes(const char* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Compact open-addressing string -> uint32_t hash table (zero heap alloc on lookup)
struct FlatStrMap {
    struct Slot {
        uint64_t hash;
        uint32_t offset;
        uint32_t len;
        uint32_t value;
    };
    std::string pool;
    std::vector<Slot> slots;
    size_t mask = 0;

    void build(const std::vector<std::pair<std::string, uint32_t>>& items) {
        size_t cap = 16;
        while (cap < items.size() * 3) cap <<= 1;
        slots.assign(cap, Slot{0, 0, 0, 0});
        mask = cap - 1;
        size_t total_bytes = 0;
        for (const auto& kv : items) total_bytes += kv.first.size();
        pool.clear();
        pool.reserve(total_bytes);

        for (const auto& kv : items) {
            uint64_t h = hash_bytes(kv.first.data(), kv.first.size());
            if (h == 0) h = 1;
            uint32_t off = static_cast<uint32_t>(pool.size());
            uint32_t len = static_cast<uint32_t>(kv.first.size());
            pool.append(kv.first);

            size_t idx = static_cast<size_t>(h) & mask;
            while (slots[idx].hash != 0) {
                idx = (idx + 1) & mask;
            }
            slots[idx] = Slot{h, off, len, kv.second};
        }
    }

    inline uint32_t find(const char* data, size_t len) const noexcept {
        if (slots.empty()) return 0;
        uint64_t h = hash_bytes(data, len);
        if (h == 0) h = 1;
        size_t idx = static_cast<size_t>(h) & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.hash == 0) return 0;
            if (s.hash == h && s.len == len &&
                std::memcmp(pool.data() + s.offset, data, len) == 0) {
                return s.value;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// Modifier IDs for fast switch in Stage 1 decode
enum ModKind : uint8_t {
    MOD_NONE = 0,
    MOD_CAPS,
    MOD_ALLCAPS,
    MOD_TRAIL_SPACE,
    MOD_TRAIL_COMMA,
    MOD_TRAIL_PERIOD,
    MOD_TRAIL_QUESTION,
    MOD_TRAIL_EXCL,
    MOD_TRAIL_SEMI,
    MOD_TRAIL_COLON,
    MOD_TRAIL_RPAREN,
    MOD_TRAIL_RBRACKET,
    MOD_TRAIL_RBRACE,
    MOD_TRAIL_RQUOTE,
    MOD_LEAD_SPACE,
    MOD_LEAD_LPAREN,
    MOD_LEAD_LBRACKET,
    MOD_LEAD_LBRACE,
    MOD_LEAD_LQUOTE,
};

struct Stage1Engine {
    struct Edge {
        uint32_t ch;
        int32_t next;
    };
    struct TrieNodeFlat {
        uint32_t symbol;      // 0 if none
        uint32_t child_start;
        uint32_t child_count;
    };

    std::vector<TrieNodeFlat> nodes;
    std::vector<Edge> edges;

    // Fast 1-char and 2-char ASCII root tables
    int32_t root1[128];
    uint32_t root1_sym[128];
    int32_t root2[128 * 128];
    uint32_t root2_sym[128 * 128];

    // Fast word & fragment lookup tables
    FlatStrMap word_map;
    FlatStrMap frag_map;

    // Modifiers
    uint32_t trail_punct_mod[128];
    uint32_t mod_caps_cp = 0;
    uint32_t mod_allcaps_cp = 0;

    // Decode tables (direct O(1) lookup for PUA code points!)
    // Range A: 0xE000..0xF8FF (6400 entries)
    // Range B: 0xF0000..0x10FFFF (131072 entries)
    static constexpr uint32_t DECODE_A_BASE = 0xE000u;
    static constexpr uint32_t DECODE_A_LEN  = 0xF900u - 0xE000u;
    static constexpr uint32_t DECODE_B_BASE = 0xF0000u;
    static constexpr uint32_t DECODE_B_LEN  = 0x110000u - 0xF0000u;

    struct DecodeEntry {
        uint32_t offset;
        uint16_t len;
        uint8_t mod_kind;
        uint8_t valid;
    };

    std::vector<uint32_t> decode_pool;
    std::vector<DecodeEntry> decode_a;
    std::vector<DecodeEntry> decode_b;

    inline int32_t find_child(int32_t node_idx, uint32_t ch) const noexcept {
        const TrieNodeFlat& nd = nodes[node_idx];
        uint32_t cnt = nd.child_count;
        if (cnt == 0) return -1;
        const Edge* base = edges.data() + nd.child_start;
        if (cnt <= 8) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (base[i].ch == ch) return base[i].next;
                if (base[i].ch > ch) return -1;
            }
            return -1;
        }
        uint32_t lo = 0, hi = cnt;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            uint32_t mc = base[mid].ch;
            if (mc < ch) lo = mid + 1;
            else if (mc > ch) hi = mid;
            else return base[mid].next;
        }
        return -1;
    }

    template <typename ReadCp>
    inline void trie_match(ReadCp&& read_cp, size_t start, size_t n,
                           size_t& best_len, uint32_t& best_sym) const noexcept {
        best_len = 0;
        best_sym = 0;
        if (start >= n) return;
        uint32_t c0 = read_cp(start);
        int32_t cur;
        size_t pos;
        if (c0 < 128u) {
            if (start + 1 < n) {
                uint32_t c1 = read_cp(start + 1);
                if (c1 < 128u) {
                    uint32_t s1 = root1_sym[c0];
                    if (s1 != 0) {
                        best_len = 1;
                        best_sym = s1;
                    }
                    int32_t n2 = root2[(c0 << 7) | c1];
                    if (n2 < 0) return;
                    uint32_t s2 = root2_sym[(c0 << 7) | c1];
                    if (s2 != 0) {
                        best_len = 2;
                        best_sym = s2;
                    }
                    cur = n2;
                    pos = start + 2;
                    goto loop;
                }
            }
            cur = root1[c0];
            if (cur < 0) return;
            uint32_t s1 = root1_sym[c0];
            if (s1 != 0) {
                best_len = 1;
                best_sym = s1;
            }
            pos = start + 1;
        } else {
            cur = find_child(0, c0);
            if (cur < 0) return;
            if (nodes[cur].symbol != 0) {
                best_len = 1;
                best_sym = nodes[cur].symbol;
            }
            pos = start + 1;
        }
    loop:
        while (pos < n) {
            cur = find_child(cur, read_cp(pos));
            if (cur < 0) break;
            uint32_t sym = nodes[cur].symbol;
            if (sym != 0) {
                best_len = pos - start + 1;
                best_sym = sym;
            }
            ++pos;
        }
    }

    template <typename ReadCp>
    inline void consume_trailing_modifiers(
        ReadCp&& read_cp, size_t n, size_t& index,
        std::vector<uint32_t>& out, size_t& matches, size_t& aicl_pos
    ) const {
        while (index < n) {
            uint32_t ch = read_cp(index);
            if (ch < 128u) {
                uint32_t mod_cp = trail_punct_mod[ch];
                if (mod_cp != 0) {
                    out.push_back(mod_cp);
                    ++matches;
                    ++aicl_pos;
                    ++index;
                    continue;
                }
            }
            break;
        }
    }

    template <typename ReadCp>
    void encode_impl(
        ReadCp&& read_cp, size_t n,
        std::vector<uint32_t>& out,
        size_t& matches, size_t& literals,
        std::vector<int32_t>* raw_to_aicl
    ) const {
        out.clear();
        out.reserve(n / 2 + 16);
        matches = 0;
        literals = 0;
        size_t aicl_pos = 0;
        if (raw_to_aicl) {
            raw_to_aicl->assign(n, -1);
        }

        char word_buf[256];
        char lower_buf[256];
        std::string word_dyn;
        std::string lower_dyn;

        size_t index = 0;
        while (index < n) {
            size_t best_len = 0;
            uint32_t best_sym = 0;
            trie_match(read_cp, index, n, best_len, best_sym);

            if (best_len == 1) {
                uint32_t first_cp = read_cp(index);
                if (is_word_cp(first_cp)) {
                    size_t wend = index + 1;
                    while (wend < n && is_word_cp(read_cp(wend))) {
                        ++wend;
                    }
                    size_t wlen = wend - index;
                    if (wlen > 1) {
                        char* wptr = word_buf;
                        char* lptr = lower_buf;
                        if (wlen > sizeof(word_buf)) {
                            word_dyn.resize(wlen);
                            lower_dyn.resize(wlen);
                            wptr = word_dyn.data();
                            lptr = lower_dyn.data();
                        }
                        bool has_upper = false;
                        bool has_lower = false;
                        bool rest_has_upper = false;
                        for (size_t k = 0; k < wlen; ++k) {
                            char c = static_cast<char>(read_cp(index + k));
                            wptr[k] = c;
                            if (c >= 'A' && c <= 'Z') {
                                has_upper = true;
                                if (k > 0) rest_has_upper = true;
                                lptr[k] = static_cast<char>(c + 32);
                            } else {
                                if (c >= 'a' && c <= 'z') has_lower = true;
                                lptr[k] = c;
                            }
                        }
                        bool is_all_caps = has_upper && !has_lower;
                        bool is_all_lower = !has_upper;
                        bool is_title_case = (!is_all_lower) && (wptr[0] != lptr[0]) && !rest_has_upper;

                        if (is_all_caps) {
                            uint32_t caps_sym = word_map.find(wptr, wlen);
                            if (caps_sym != 0) {
                                if (raw_to_aicl) {
                                    for (size_t r = index; r < index + wlen; ++r)
                                        (*raw_to_aicl)[r] = static_cast<int32_t>(aicl_pos);
                                }
                                out.push_back(caps_sym);
                                ++matches;
                                ++aicl_pos;
                                index += wlen;
                                consume_trailing_modifiers(read_cp, n, index, out, matches, aicl_pos);
                                continue;
                            }
                            uint32_t base_sym = word_map.find(lptr, wlen);
                            if (base_sym != 0) {
                                if (raw_to_aicl) {
                                    for (size_t r = index; r < index + wlen; ++r)
                                        (*raw_to_aicl)[r] = static_cast<int32_t>(aicl_pos);
                                }
                                out.push_back(base_sym);
                                ++matches;
                                ++aicl_pos;
                                if (mod_allcaps_cp != 0) {
                                    out.push_back(mod_allcaps_cp);
                                    ++matches;
                                    ++aicl_pos;
                                }
                                index += wlen;
                                consume_trailing_modifiers(read_cp, n, index, out, matches, aicl_pos);
                                continue;
                            }
                        } else if (is_all_lower || is_title_case) {
                            uint32_t base_sym = word_map.find(lptr, wlen);
                            if (base_sym != 0) {
                                if (raw_to_aicl) {
                                    for (size_t r = index; r < index + wlen; ++r)
                                        (*raw_to_aicl)[r] = static_cast<int32_t>(aicl_pos);
                                }
                                out.push_back(base_sym);
                                ++matches;
                                ++aicl_pos;
                                index += wlen;
                                if (wptr[0] != lptr[0] && mod_caps_cp != 0) {
                                    out.push_back(mod_caps_cp);
                                    ++matches;
                                    ++aicl_pos;
                                }
                                consume_trailing_modifiers(read_cp, n, index, out, matches, aicl_pos);
                                continue;
                            }
                        }

                        if (is_all_lower) {
                            size_t frag_idx = 0;
                            bool matched_frag = false;
                            while (frag_idx < wlen) {
                                size_t rem = wlen - frag_idx;
                                size_t max_fl = rem >= 4 ? 4 : rem;
                                uint32_t fsym = 0;
                                size_t flen = 0;
                                for (size_t fl = max_fl; fl >= 2; --fl) {
                                    uint32_t cand = frag_map.find(lptr + frag_idx, fl);
                                    if (cand != 0) {
                                        fsym = cand;
                                        flen = fl;
                                        break;
                                    }
                                }
                                if (fsym != 0) {
                                    if (raw_to_aicl) {
                                        for (size_t r = index + frag_idx; r < index + frag_idx + flen; ++r)
                                            (*raw_to_aicl)[r] = static_cast<int32_t>(aicl_pos);
                                    }
                                    out.push_back(fsym);
                                    ++matches;
                                    ++aicl_pos;
                                    frag_idx += flen;
                                    matched_frag = true;
                                    continue;
                                }
                                break;
                            }
                            if (matched_frag && frag_idx > 0) {
                                index += frag_idx;
                                consume_trailing_modifiers(read_cp, n, index, out, matches, aicl_pos);
                                continue;
                            }
                        }
                    }
                }
            }

            if (best_sym != 0) {
                if (raw_to_aicl) {
                    for (size_t r = index; r < index + best_len; ++r)
                        (*raw_to_aicl)[r] = static_cast<int32_t>(aicl_pos);
                }
                out.push_back(best_sym);
                ++matches;
                ++aicl_pos;
                index += best_len;
                continue;
            }

            uint32_t ch = read_cp(index);
            if (raw_to_aicl) {
                (*raw_to_aicl)[index] = static_cast<int32_t>(aicl_pos);
            }
            if (is_pua_cp(ch)) {
                out.push_back(ESCAPE_CP);
                out.push_back(ch);
            } else {
                out.push_back(ch);
            }
            ++aicl_pos;
            ++literals;
            ++index;
        }
    }

    inline const DecodeEntry* lookup_decode(uint32_t cp) const noexcept {
        if (cp >= DECODE_A_BASE && cp < DECODE_A_BASE + DECODE_A_LEN) {
            const DecodeEntry& e = decode_a[cp - DECODE_A_BASE];
            return e.valid ? &e : nullptr;
        }
        if (cp >= DECODE_B_BASE && cp < DECODE_B_BASE + DECODE_B_LEN) {
            const DecodeEntry& e = decode_b[cp - DECODE_B_BASE];
            return e.valid ? &e : nullptr;
        }
        return nullptr;
    }

    template <typename ReadCp>
    void decode_impl(
        ReadCp&& read_cp, size_t n,
        std::vector<uint32_t>& out,
        size_t& expansions, size_t& literals
    ) const {
        out.clear();
        out.reserve(n * 3 + 16);
        expansions = 0;
        literals = 0;

        std::vector<uint32_t> buf;
        buf.reserve(64);

        auto flush = [&]() {
            if (!buf.empty()) {
                out.insert(out.end(), buf.begin(), buf.end());
                buf.clear();
            }
        };

        size_t idx = 0;
        while (idx < n) {
            uint32_t ch = read_cp(idx);
            if (ch == ESCAPE_CP) {
                flush();
                if (idx + 1 < n) {
                    out.push_back(read_cp(idx + 1));
                    ++literals;
                    idx += 2;
                } else {
                    out.push_back(ch);
                    ++literals;
                    ++idx;
                }
                continue;
            }

            const DecodeEntry* entry = lookup_decode(ch);
            if (entry != nullptr) {
                if (entry->mod_kind != MOD_NONE) {
                    switch (entry->mod_kind) {
                        case MOD_CAPS:
                            if (!buf.empty() && buf[0] >= 'a' && buf[0] <= 'z') {
                                buf[0] -= 32;
                            }
                            break;
                        case MOD_ALLCAPS:
                            for (uint32_t& c : buf) {
                                if (c >= 'a' && c <= 'z') c -= 32;
                            }
                            break;
                        case MOD_TRAIL_SPACE:    buf.push_back(' '); break;
                        case MOD_TRAIL_COMMA:    buf.push_back(','); break;
                        case MOD_TRAIL_PERIOD:   buf.push_back('.'); break;
                        case MOD_TRAIL_QUESTION: buf.push_back('?'); break;
                        case MOD_TRAIL_EXCL:     buf.push_back('!'); break;
                        case MOD_TRAIL_SEMI:     buf.push_back(';'); break;
                        case MOD_TRAIL_COLON:    buf.push_back(':'); break;
                        case MOD_TRAIL_RPAREN:   buf.push_back(')'); break;
                        case MOD_TRAIL_RBRACKET: buf.push_back(']'); break;
                        case MOD_TRAIL_RBRACE:   buf.push_back('}'); break;
                        case MOD_TRAIL_RQUOTE:   buf.push_back('"'); break;
                        case MOD_LEAD_SPACE:     buf.insert(buf.begin(), ' '); break;
                        case MOD_LEAD_LPAREN:    buf.insert(buf.begin(), '('); break;
                        case MOD_LEAD_LBRACKET:  buf.insert(buf.begin(), '['); break;
                        case MOD_LEAD_LBRACE:    buf.insert(buf.begin(), '{'); break;
                        case MOD_LEAD_LQUOTE:    buf.insert(buf.begin(), '"'); break;
                        default: break;
                    }
                    ++idx;
                    continue;
                }
                flush();
                const uint32_t* p = decode_pool.data() + entry->offset;
                buf.assign(p, p + entry->len);
                ++expansions;
                ++idx;
                continue;
            }

            flush();
            out.push_back(ch);
            ++literals;
            ++idx;
        }
        flush();
    }
};

struct BPEEngine {
    struct PairSlot {
        uint64_t key;       // ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; 0 = empty
        int32_t rank;
        int32_t merged_id;
    };

    struct PairHash {
        std::vector<PairSlot> table;
        size_t mask = 0;
        int32_t shift = 0;
        bool empty = true;

        void build(const std::vector<PairSlot>& items) {
            if (items.empty()) {
                table.clear();
                mask = 0;
                shift = 0;
                empty = true;
                return;
            }
            size_t cap = 16;
            int bits = 4;
            while (cap < items.size() * 2 + items.size() / 4) { cap <<= 1; ++bits; }
            table.assign(cap, PairSlot{0, 0, 0});
            mask = cap - 1;
            shift = 64 - bits;
            empty = false;
            for (const auto& rr : items) {
                size_t idx = static_cast<size_t>((rr.key * 11400714819323198485ULL) >> shift) & mask;
                while (true) {
                    auto& s = table[idx];
                    if (s.key == 0) {
                        s = rr;
                        break;
                    }
                    if (s.key == rr.key) {
                        if (rr.rank < s.rank) {
                            s.rank = rr.rank;
                            s.merged_id = rr.merged_id;
                        }
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }

        inline const PairSlot* lookup(int32_t a, int32_t b) const noexcept {
            if (empty) return nullptr;
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                           static_cast<uint32_t>(b);
            size_t idx = static_cast<size_t>((key * 11400714819323198485ULL) >> shift) & mask;
            while (true) {
                const PairSlot& s = table[idx];
                if (s.key == 0) return nullptr;
                if (s.key == key) return &s;
                idx = (idx + 1) & mask;
            }
        }
    };

    PairHash full_table;

    // Optional fast O(N) disjoint L1 + L2 alias pre-pass
    bool has_alias_fastpath = false;
    PairHash l1_table;
    PairHash l2_table;
    PairHash learned_table;
    std::vector<int32_t> l1_b_list;  // tiny (~11 entries)
    std::vector<int32_t> l2_b_list;  // tiny (~22 entries)
    int32_t l1_b_min = 0, l1_b_max = -1;
    int32_t l2_b_min = 0, l2_b_max = -1;

    int32_t merge_base = 100000;
    int32_t num_merges = 0;

    // Flat CSR expansion table for detokenize
    std::vector<uint32_t> expand_pool;
    std::vector<uint32_t> expand_off;
    std::vector<uint32_t> expand_len;

    // Lazily built fused Stage-1-decoded ASCII fast table for decode_ids
    const Stage1Engine* cached_s1 = nullptr;
    std::string decoded_ascii_pool;
    std::vector<uint32_t> decoded_off;
    std::vector<uint16_t> decoded_len;
    std::vector<uint8_t> decoded_flags; // bit 0: clean self-contained ASCII, bit 1: starts with modifier

    inline bool is_l1_b(int32_t id) const noexcept {
        if (id < l1_b_min || id > l1_b_max) return false;
        for (int32_t v : l1_b_list) {
            if (v == id) return true;
        }
        return false;
    }

    inline bool is_l2_b(int32_t id) const noexcept {
        if (id < l2_b_min || id > l2_b_max) return false;
        for (int32_t v : l2_b_list) {
            if (v == id) return true;
        }
        return false;
    }

    void ensure_decoded_cache(const Stage1Engine* s1) {
        if (cached_s1 == s1) return;
        cached_s1 = s1;
        size_t nm = static_cast<size_t>(num_merges);
        decoded_ascii_pool.clear();
        decoded_ascii_pool.reserve(nm * 8);
        decoded_off.assign(nm, 0);
        decoded_len.assign(nm, 0);
        decoded_flags.assign(nm, 0);

        std::vector<uint32_t> tmp_out;
        tmp_out.reserve(64);
        for (size_t i = 0; i < nm; ++i) {
            uint32_t len = expand_len[i];
            if (len == 0) continue;
            const uint32_t* p = expand_pool.data() + expand_off[i];
            const auto* first_entry = s1->lookup_decode(p[0]);
            bool starts_mod = (first_entry != nullptr && first_entry->mod_kind != MOD_NONE);
            uint8_t flags = starts_mod ? 2u : 0u;

            // Check if token ends with dangling ESCAPE_CP
            bool dangling_esc = false;
            for (uint32_t k = 0; k < len; ++k) {
                if (p[k] == ESCAPE_CP) {
                    if (k + 1 >= len) { dangling_esc = true; break; }
                    ++k;
                }
            }
            if (!starts_mod && !dangling_esc) {
                size_t exp = 0, lit = 0;
                s1->decode_impl([p](size_t k) noexcept -> uint32_t { return p[k]; },
                                len, tmp_out, exp, lit);
                bool all_ascii = (tmp_out.size() <= 65535);
                for (uint32_t cp : tmp_out) {
                    if (cp >= 128u) { all_ascii = false; break; }
                }
                if (all_ascii) {
                    decoded_off[i] = static_cast<uint32_t>(decoded_ascii_pool.size());
                    decoded_len[i] = static_cast<uint16_t>(tmp_out.size());
                    for (uint32_t cp : tmp_out) {
                        decoded_ascii_pool.push_back(static_cast<char>(cp));
                    }
                    flags |= 1u;
                }
            }
            decoded_flags[i] = flags;
        }
    }

    PyObject* try_fast_decode_ascii(const Stage1Engine* s1, const int32_t* ids, size_t n) {
        ensure_decoded_cache(s1);
        size_t total_len = 0;
        int32_t merge_end = merge_base + num_merges;
        bool has_prev_word = false;
        for (size_t i = 0; i < n; ++i) {
            int32_t tid = ids[i];
            if (tid >= merge_base && tid < merge_end) {
                uint32_t idx = static_cast<uint32_t>(tid - merge_base);
                uint8_t fl = decoded_flags[idx];
                if ((fl & 1u) == 0) return nullptr;
                total_len += decoded_len[idx];
                has_prev_word = (expand_len[idx] == 1);
            } else if (tid >= CP_BASE) {
                uint32_t cp = static_cast<uint32_t>(tid - CP_BASE);
                if (cp < 128u) {
                    total_len += 1;
                    has_prev_word = false;
                } else if (cp != ESCAPE_CP) {
                    const auto* de = s1->lookup_decode(cp);
                    if (de == nullptr) return nullptr;
                    if (de->mod_kind != MOD_NONE) {
                        if (!has_prev_word) return nullptr;
                        if (de->mod_kind >= MOD_TRAIL_SPACE && de->mod_kind <= MOD_LEAD_LQUOTE) {
                            total_len += 1;
                        }
                        continue;
                    }
                    const uint32_t* p = s1->decode_pool.data() + de->offset;
                    for (uint16_t k = 0; k < de->len; ++k) {
                        if (p[k] >= 128u) return nullptr;
                    }
                    total_len += de->len;
                    has_prev_word = true;
                } else {
                    return nullptr;
                }
            }
        }
        PyObject* res = PyUnicode_New(static_cast<Py_ssize_t>(total_len), 127);
        if (!res) return nullptr;
        auto* dst = static_cast<char*>(PyUnicode_DATA(res));
        const char* pool = decoded_ascii_pool.data();
        size_t pos = 0;
        size_t word_start = 0;
        for (size_t i = 0; i < n; ++i) {
            int32_t tid = ids[i];
            if (tid >= merge_base && tid < merge_end) {
                uint32_t idx = static_cast<uint32_t>(tid - merge_base);
                uint16_t len = decoded_len[idx];
                word_start = pos;
                if (len > 0) {
                    std::memcpy(dst + pos, pool + decoded_off[idx], len);
                    pos += len;
                }
            } else if (tid >= CP_BASE) {
                uint32_t cp = static_cast<uint32_t>(tid - CP_BASE);
                if (cp < 128u) {
                    dst[pos++] = static_cast<char>(cp);
                    word_start = pos;
                } else {
                    const auto* de = s1->lookup_decode(cp);
                    if (de->mod_kind != MOD_NONE) {
                        switch (de->mod_kind) {
                            case MOD_CAPS:
                                if (pos > word_start && dst[word_start] >= 'a' && dst[word_start] <= 'z') {
                                    dst[word_start] -= 32;
                                }
                                break;
                            case MOD_ALLCAPS:
                                for (size_t k = word_start; k < pos; ++k) {
                                    if (dst[k] >= 'a' && dst[k] <= 'z') dst[k] -= 32;
                                }
                                break;
                            case MOD_TRAIL_SPACE:    dst[pos++] = ' '; break;
                            case MOD_TRAIL_COMMA:    dst[pos++] = ','; break;
                            case MOD_TRAIL_PERIOD:   dst[pos++] = '.'; break;
                            case MOD_TRAIL_QUESTION: dst[pos++] = '?'; break;
                            case MOD_TRAIL_EXCL:     dst[pos++] = '!'; break;
                            case MOD_TRAIL_SEMI:     dst[pos++] = ';'; break;
                            case MOD_TRAIL_COLON:    dst[pos++] = ':'; break;
                            case MOD_TRAIL_RPAREN:   dst[pos++] = ')'; break;
                            case MOD_TRAIL_RBRACKET: dst[pos++] = ']'; break;
                            case MOD_TRAIL_RBRACE:   dst[pos++] = '}'; break;
                            case MOD_TRAIL_RQUOTE:   dst[pos++] = '"'; break;
                            case MOD_LEAD_SPACE:
                            case MOD_LEAD_LPAREN:
                            case MOD_LEAD_LBRACKET:
                            case MOD_LEAD_LBRACE:
                            case MOD_LEAD_LQUOTE: {
                                char lead = (de->mod_kind == MOD_LEAD_SPACE) ? ' ' :
                                            (de->mod_kind == MOD_LEAD_LPAREN) ? '(' :
                                            (de->mod_kind == MOD_LEAD_LBRACKET) ? '[' :
                                            (de->mod_kind == MOD_LEAD_LBRACE) ? '{' : '"';
                                std::memmove(dst + word_start + 1, dst + word_start, pos - word_start);
                                dst[word_start] = lead;
                                ++pos;
                                break;
                            }
                            default: break;
                        }
                    } else {
                        word_start = pos;
                        const uint32_t* p = s1->decode_pool.data() + de->offset;
                        for (uint16_t k = 0; k < de->len; ++k) {
                            dst[pos++] = static_cast<char>(p[k]);
                        }
                    }
                }
            }
        }
        return res;
    }

    struct Cand {
        uint64_t rank_pos;
        int32_t l;
        int32_t r;
        uint32_t lv;
        uint32_t rv;
    };

    struct Scratch {
        std::vector<int32_t> pre;
        std::vector<int32_t> tok;
        std::vector<int32_t> prev;
        std::vector<int32_t> next;
        std::vector<uint32_t> ver;
        std::vector<Cand> heap;
        std::vector<Cand> repush;
        std::vector<Cand> deferred;
        std::vector<std::pair<int32_t, int32_t>> batch;
        std::vector<int32_t> span_head;
        std::vector<int32_t> span_tail;
        std::vector<int32_t> span_next;
    };

    static inline void heap_push(std::vector<Cand>& h, const Cand& c) {
        h.push_back(c);
        size_t i = h.size() - 1;
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (h[p].rank_pos <= h[i].rank_pos) break;
            std::swap(h[p], h[i]);
            i = p;
        }
    }

    static inline Cand heap_pop(std::vector<Cand>& h) {
        Cand top = h[0];
        Cand last = h.back();
        h.pop_back();
        size_t n = h.size();
        if (n > 0) {
            size_t i = 0;
            while (true) {
                size_t l = (i << 1) + 1;
                if (l >= n) break;
                size_t r = l + 1;
                size_t best = (r < n && h[r].rank_pos < h[l].rank_pos) ? r : l;
                if (last.rank_pos <= h[best].rank_pos) break;
                h[i] = h[best];
                i = best;
            }
            h[i] = last;
        }
        return top;
    }

    static inline void heapify(std::vector<Cand>& h) {
        size_t n = h.size();
        for (size_t start = n >> 1; start > 0; --start) {
            size_t i = start - 1;
            Cand val = h[i];
            while (true) {
                size_t l = (i << 1) + 1;
                if (l >= n) break;
                size_t r = l + 1;
                size_t best = (r < n && h[r].rank_pos < h[l].rank_pos) ? r : l;
                if (val.rank_pos <= h[best].rank_pos) break;
                h[i] = h[best];
                i = best;
            }
            h[i] = val;
        }
    }

    void merge_core(
        const int32_t* ids, size_t n, bool with_map,
        std::vector<int32_t>& out_ids,
        std::vector<int32_t>* out_map,
        Scratch& sc
    ) const {
        out_ids.clear();
        if (n == 0) {
            if (out_map) out_map->clear();
            return;
        }
        if (full_table.empty || n == 1) {
            out_ids.assign(ids, ids + n);
            if (out_map) {
                out_map->resize(n);
                for (size_t i = 0; i < n; ++i) (*out_map)[i] = static_cast<int32_t>(i);
            }
            return;
        }

        const PairHash* active_table = &full_table;
        const int32_t* cur_ids = ids;
        size_t cur_n = n;

        // O(N) linear L1 + L2 alias pre-pass (zero heap, zero linked list!)
        if (!with_map && has_alias_fastpath) {
            auto& pre = sc.pre;
            pre.clear();
            pre.reserve(n);
            size_t i = 0;
            while (i < n) {
                int32_t tok_emitted = ids[i];
                if (i + 1 < n && is_l1_b(ids[i + 1])) {
                    const PairSlot* s1 = l1_table.lookup(ids[i], ids[i + 1]);
                    if (s1 != nullptr) {
                        tok_emitted = s1->merged_id;
                        i += 2;
                        if (!pre.empty() && is_l2_b(tok_emitted)) {
                            const PairSlot* s2 = l2_table.lookup(pre.back(), tok_emitted);
                            if (s2 != nullptr) {
                                pre.back() = s2->merged_id;
                                continue;
                            }
                        }
                        pre.push_back(tok_emitted);
                        continue;
                    }
                }
                pre.push_back(tok_emitted);
                ++i;
            }
            cur_ids = pre.data();
            cur_n = pre.size();
            active_table = &learned_table;
            if (cur_n <= 1 || active_table->empty) {
                out_ids.assign(cur_ids, cur_ids + cur_n);
                return;
            }
        }

        auto& tok = sc.tok;
        auto& prev = sc.prev;
        auto& next = sc.next;
        auto& ver = sc.ver;
        auto& heap = sc.heap;
        auto& repush = sc.repush;
        auto& deferred = sc.deferred;
        auto& batch = sc.batch;

        tok.assign(cur_ids, cur_ids + cur_n);
        prev.resize(cur_n);
        next.resize(cur_n);
        ver.assign(cur_n, 0);
        for (size_t i = 0; i < cur_n; ++i) {
            prev[i] = static_cast<int32_t>(i) - 1;
            next[i] = (i + 1 < cur_n) ? static_cast<int32_t>(i + 1) : -1;
        }

        if (with_map) {
            sc.span_head.resize(cur_n);
            sc.span_tail.resize(cur_n);
            sc.span_next.assign(cur_n, -1);
            for (size_t i = 0; i < cur_n; ++i) {
                sc.span_head[i] = static_cast<int32_t>(i);
                sc.span_tail[i] = static_cast<int32_t>(i);
            }
        }

        heap.clear();
        heap.reserve(cur_n);
        for (size_t i = 0; i + 1 < cur_n; ++i) {
            const PairSlot* s = active_table->lookup(tok[i], tok[i + 1]);
            if (s != nullptr) {
                uint64_t rp = (static_cast<uint64_t>(static_cast<uint32_t>(s->rank)) << 32) |
                              static_cast<uint32_t>(i);
                heap.push_back(Cand{rp, static_cast<int32_t>(i), static_cast<int32_t>(i + 1), 0, 0});
            }
        }
        heapify(heap);

        repush.clear();
        deferred.clear();
        batch.clear();

        while (!heap.empty()) {
            Cand c = heap_pop(heap);
            if (ver[c.l] != c.lv || ver[c.r] != c.rv || next[c.l] != c.r) {
                continue;
            }
            uint32_t best_rank = static_cast<uint32_t>(c.rank_pos >> 32);
            int32_t a = tok[c.l];
            int32_t b = tok[c.r];
            const PairSlot* best_slot = active_table->lookup(a, b);
            if (best_slot == nullptr) continue;
            int32_t merged_id = best_slot->merged_id;

            batch.clear();
            repush.clear();
            batch.emplace_back(c.l, c.r);

            while (!heap.empty() && static_cast<uint32_t>(heap[0].rank_pos >> 32) == best_rank) {
                Cand c2 = heap_pop(heap);
                if (ver[c2.l] != c2.lv || ver[c2.r] != c2.rv || next[c2.l] != c2.r) {
                    continue;
                }
                if (tok[c2.l] == a && tok[c2.r] == b) {
                    batch.emplace_back(c2.l, c2.r);
                } else {
                    repush.push_back(c2);
                }
            }

            deferred.clear();
            for (const auto& lr : batch) {
                int32_t l = lr.first;
                int32_t r = lr.second;
                if (next[l] != r || tok[l] != a || tok[r] != b) {
                    continue;
                }
                int32_t after = next[r];
                next[l] = after;
                if (after != -1) prev[after] = l;
                next[r] = -1;
                ver[r] += 1;
                if (with_map) {
                    sc.span_next[sc.span_tail[l]] = sc.span_head[r];
                    sc.span_tail[l] = sc.span_tail[r];
                }
                tok[l] = merged_id;
                ver[l] += 1;

                int32_t p = prev[l];
                if (p != -1) {
                    const PairSlot* sp = active_table->lookup(tok[p], merged_id);
                    if (sp != nullptr) {
                        uint64_t rp = (static_cast<uint64_t>(static_cast<uint32_t>(sp->rank)) << 32) |
                                      static_cast<uint32_t>(p);
                        deferred.push_back(Cand{rp, p, l, ver[p], ver[l]});
                    }
                }
                if (after != -1) {
                    const PairSlot* sn = active_table->lookup(merged_id, tok[after]);
                    if (sn != nullptr) {
                        uint64_t rp = (static_cast<uint64_t>(static_cast<uint32_t>(sn->rank)) << 32) |
                                      static_cast<uint32_t>(l);
                        deferred.push_back(Cand{rp, l, after, ver[l], ver[after]});
                    }
                }
            }

            for (const Cand& rc : repush) heap_push(heap, rc);
            for (const Cand& dc : deferred) heap_push(heap, dc);
        }

        out_ids.reserve(cur_n);
        if (!with_map) {
            for (int32_t cur = 0; cur != -1; cur = next[cur]) {
                out_ids.push_back(tok[cur]);
            }
        } else {
            out_map->assign(cur_n, -1);
            int32_t tidx = 0;
            for (int32_t cur = 0; cur != -1; cur = next[cur]) {
                out_ids.push_back(tok[cur]);
                for (int32_t pos = sc.span_head[cur]; pos != -1; pos = sc.span_next[pos]) {
                    (*out_map)[pos] = tidx;
                }
                ++tidx;
            }
        }
    }

    // Returns false (leaving out_cps partially filled) when an ID is outside
    // the vocabulary's token ranges: merge range without a rule, or a code
    // point above U+10FFFF. Callers must raise instead of dropping the ID.
    bool detokenize_to_cps(const int32_t* ids, size_t n, std::vector<uint32_t>& out_cps) const {
        out_cps.clear();
        out_cps.reserve(n * 2 + 16);
        int32_t merge_end = merge_base + num_merges;
        for (size_t i = 0; i < n; ++i) {
            int32_t tid = ids[i];
            if (tid >= merge_base && tid < merge_end) {
                uint32_t idx = static_cast<uint32_t>(tid - merge_base);
                uint32_t len = expand_len[idx];
                if (len > 0) {
                    const uint32_t* p = expand_pool.data() + expand_off[idx];
                    out_cps.insert(out_cps.end(), p, p + len);
                    continue;
                }
                return false;
            }
            if (tid >= CP_BASE && tid - CP_BASE <= 0x10FFFF) {
                out_cps.push_back(static_cast<uint32_t>(tid - CP_BASE));
                continue;
            }
            return false;
        }
        return true;
    }
};

// Helper: convert std::vector<uint32_t> codepoints -> Python str (one allocation)
static PyObject* cps_to_pyunicode(const std::vector<uint32_t>& cps) {
    size_t len = cps.size();
    uint32_t max_cp = 0;
    for (uint32_t cp : cps) {
        if (cp > max_cp) max_cp = cp;
    }
    PyObject* res = PyUnicode_New(static_cast<Py_ssize_t>(len), max_cp);
    if (!res) return nullptr;
    int kind = PyUnicode_KIND(res);
    void* data = PyUnicode_DATA(res);
    if (kind == PyUnicode_1BYTE_KIND) {
        auto* dst = static_cast<Py_UCS1*>(data);
        for (size_t i = 0; i < len; ++i) dst[i] = static_cast<Py_UCS1>(cps[i]);
    } else if (kind == PyUnicode_2BYTE_KIND) {
        auto* dst = static_cast<Py_UCS2*>(data);
        for (size_t i = 0; i < len; ++i) dst[i] = static_cast<Py_UCS2>(cps[i]);
    } else {
        auto* dst = static_cast<Py_UCS4*>(data);
        if (len > 0) std::memcpy(dst, cps.data(), len * sizeof(uint32_t));
    }
    return res;
}

static PyObject* int32_vec_to_pylist(const std::vector<int32_t>& vec) {
    Py_ssize_t n = static_cast<Py_ssize_t>(vec.size());
    PyObject* list = PyList_New(n);
    if (!list) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyLong_FromLong(vec[i]);
        if (!item) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, i, item);
    }
    return list;
}

// Dispatch helper for reading PyUnicode codepoints cleanly without per-char branch
template <typename Fn>
static void dispatch_unicode(PyObject* str_obj, Fn&& fn) {
    size_t n = static_cast<size_t>(PyUnicode_GET_LENGTH(str_obj));
    int kind = PyUnicode_KIND(str_obj);
    const void* data = PyUnicode_DATA(str_obj);
    if (kind == PyUnicode_1BYTE_KIND) {
        const auto* p = static_cast<const Py_UCS1*>(data);
        fn([p](size_t i) noexcept -> uint32_t { return static_cast<uint32_t>(p[i]); }, n);
    } else if (kind == PyUnicode_2BYTE_KIND) {
        const auto* p = static_cast<const Py_UCS2*>(data);
        fn([p](size_t i) noexcept -> uint32_t { return static_cast<uint32_t>(p[i]); }, n);
    } else {
        const auto* p = static_cast<const Py_UCS4*>(data);
        fn([p](size_t i) noexcept -> uint32_t { return static_cast<uint32_t>(p[i]); }, n);
    }
}

static void destroy_stage1(PyObject* cap) {
    auto* eng = static_cast<Stage1Engine*>(PyCapsule_GetPointer(cap, "aicl.stage1"));
    delete eng;
}

static void destroy_bpe(PyObject* cap) {
    auto* eng = static_cast<BPEEngine*>(PyCapsule_GetPointer(cap, "aicl.bpe"));
    delete eng;
}

static ModKind mod_name_to_kind(std::string_view name) {
    if (name == "MOD_CAPS") return MOD_CAPS;
    if (name == "MOD_ALLCAPS") return MOD_ALLCAPS;
    if (name == "MOD_TRAIL_SPACE") return MOD_TRAIL_SPACE;
    if (name == "MOD_TRAIL_COMMA") return MOD_TRAIL_COMMA;
    if (name == "MOD_TRAIL_PERIOD") return MOD_TRAIL_PERIOD;
    if (name == "MOD_TRAIL_QUESTION") return MOD_TRAIL_QUESTION;
    if (name == "MOD_TRAIL_EXCL") return MOD_TRAIL_EXCL;
    if (name == "MOD_TRAIL_SEMI") return MOD_TRAIL_SEMI;
    if (name == "MOD_TRAIL_COLON") return MOD_TRAIL_COLON;
    if (name == "MOD_TRAIL_RPAREN") return MOD_TRAIL_RPAREN;
    if (name == "MOD_TRAIL_RBRACKET") return MOD_TRAIL_RBRACKET;
    if (name == "MOD_TRAIL_RBRACE") return MOD_TRAIL_RBRACE;
    if (name == "MOD_TRAIL_RQUOTE") return MOD_TRAIL_RQUOTE;
    if (name == "MOD_LEAD_SPACE") return MOD_LEAD_SPACE;
    if (name == "MOD_LEAD_LPAREN") return MOD_LEAD_LPAREN;
    if (name == "MOD_LEAD_LBRACKET") return MOD_LEAD_LBRACKET;
    if (name == "MOD_LEAD_LBRACE") return MOD_LEAD_LBRACE;
    if (name == "MOD_LEAD_LQUOTE") return MOD_LEAD_LQUOTE;
    return MOD_NONE;
}

static PyObject* py_build_stage1(PyObject*, PyObject* args) {
    PyObject* p2s_obj;
    PyObject* s2p_obj;
    PyObject* mods_obj;
    PyObject* frags_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &p2s_obj, &s2p_obj, &mods_obj, &frags_obj)) {
        return nullptr;
    }
    init_static_tables();

    auto* eng = new Stage1Engine();
    std::fill(std::begin(eng->root1), std::end(eng->root1), -1);
    std::fill(std::begin(eng->root1_sym), std::end(eng->root1_sym), 0);
    std::fill(std::begin(eng->root2), std::end(eng->root2), -1);
    std::fill(std::begin(eng->root2_sym), std::end(eng->root2_sym), 0);
    std::fill(std::begin(eng->trail_punct_mod), std::end(eng->trail_punct_mod), 0);

    // Temporary dynamic trie during construction
    struct BuildNode {
        uint32_t symbol = 0;
        std::vector<std::pair<uint32_t, int32_t>> children;
    };
    std::vector<BuildNode> bnodes(1);
    std::vector<std::pair<std::string, uint32_t>> word_items;
    word_items.reserve(100000);

    PyObject* items = PyMapping_Items(p2s_obj);
    if (!items) { delete eng; return nullptr; }
    Py_ssize_t n_items = PyList_GET_SIZE(items);
    for (Py_ssize_t i = 0; i < n_items; ++i) {
        PyObject* tup = PyList_GET_ITEM(items, i);
        PyObject* pat_obj = PyTuple_GET_ITEM(tup, 0);
        PyObject* sym_obj = PyTuple_GET_ITEM(tup, 1);
        if (!PyUnicode_Check(pat_obj) || !PyUnicode_Check(sym_obj)) continue;
        if (PyUnicode_GET_LENGTH(sym_obj) != 1) continue;
        uint32_t sym_cp = static_cast<uint32_t>(PyUnicode_READ_CHAR(sym_obj, 0));

        Py_ssize_t utf8_len = 0;
        const char* utf8 = PyUnicode_AsUTF8AndSize(pat_obj, &utf8_len);
        if (!utf8) { Py_DECREF(items); delete eng; return nullptr; }
        std::string_view sv(utf8, static_cast<size_t>(utf8_len));

        word_items.emplace_back(std::string(sv), sym_cp);

        if (sv.size() >= 4 && sv.substr(0, 4) == "MOD_") {
            continue;
        }
        // Insert into trie by Unicode code points
        int32_t cur = 0;
        Py_ssize_t plen = PyUnicode_GET_LENGTH(pat_obj);
        int kind = PyUnicode_KIND(pat_obj);
        const void* pdata = PyUnicode_DATA(pat_obj);
        for (Py_ssize_t k = 0; k < plen; ++k) {
            uint32_t cp = static_cast<uint32_t>(PyUnicode_READ(kind, pdata, k));
            int32_t nxt = -1;
            for (const auto& kv : bnodes[cur].children) {
                if (kv.first == cp) { nxt = kv.second; break; }
            }
            if (nxt < 0) {
                nxt = static_cast<int32_t>(bnodes.size());
                bnodes[cur].children.emplace_back(cp, nxt);
                bnodes.emplace_back();
            }
            cur = nxt;
        }
        bnodes[cur].symbol = sym_cp;
    }
    Py_DECREF(items);

    // Flatten trie into contiguous sorted edge array
    eng->nodes.resize(bnodes.size());
    size_t total_edges = 0;
    for (const auto& bn : bnodes) total_edges += bn.children.size();
    eng->edges.reserve(total_edges);
    for (size_t i = 0; i < bnodes.size(); ++i) {
        auto& ch = bnodes[i].children;
        std::sort(ch.begin(), ch.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        eng->nodes[i].symbol = bnodes[i].symbol;
        eng->nodes[i].child_start = static_cast<uint32_t>(eng->edges.size());
        eng->nodes[i].child_count = static_cast<uint32_t>(ch.size());
        for (const auto& kv : ch) {
            eng->edges.push_back(Stage1Engine::Edge{kv.first, kv.second});
        }
    }

    // Populate 1-char and 2-char ASCII root tables
    for (uint32_t c0 = 0; c0 < 128u; ++c0) {
        int32_t n1 = eng->find_child(0, c0);
        eng->root1[c0] = n1;
        if (n1 >= 0) {
            eng->root1_sym[c0] = eng->nodes[n1].symbol;
            for (uint32_t c1 = 0; c1 < 128u; ++c1) {
                int32_t n2 = eng->find_child(n1, c1);
                eng->root2[(c0 << 7) | c1] = n2;
                if (n2 >= 0) {
                    eng->root2_sym[(c0 << 7) | c1] = eng->nodes[n2].symbol;
                }
            }
        }
    }

    // Build word_map
    eng->word_map.build(word_items);

    // Build fragment_map (ASCII 2..4 char fragments)
    std::vector<std::pair<std::string, uint32_t>> frag_items;
    PyObject* frag_seq = PySequence_Fast(frags_obj, "frags must be a sequence");
    if (!frag_seq) { delete eng; return nullptr; }
    Py_ssize_t n_frags = PySequence_Fast_GET_SIZE(frag_seq);
    for (Py_ssize_t i = 0; i < n_frags; ++i) {
        PyObject* fobj = PySequence_Fast_GET_ITEM(frag_seq, i);
        if (!PyUnicode_Check(fobj)) continue;
        Py_ssize_t flen = 0;
        const char* fstr = PyUnicode_AsUTF8AndSize(fobj, &flen);
        if (!fstr) continue;
        uint32_t sym = eng->word_map.find(fstr, static_cast<size_t>(flen));
        if (sym != 0) {
            frag_items.emplace_back(std::string(fstr, static_cast<size_t>(flen)), sym);
        }
    }
    Py_DECREF(frag_seq);
    eng->frag_map.build(frag_items);

    // Populate modifier shortcuts
    eng->mod_caps_cp = eng->word_map.find("MOD_CAPS", 8);
    eng->mod_allcaps_cp = eng->word_map.find("MOD_ALLCAPS", 11);
    const std::pair<char, const char*> punct_mods[] = {
        {' ', "MOD_TRAIL_SPACE"},
        {',', "MOD_TRAIL_COMMA"},
        {'.', "MOD_TRAIL_PERIOD"},
        {'?', "MOD_TRAIL_QUESTION"},
        {'!', "MOD_TRAIL_EXCL"},
        {';', "MOD_TRAIL_SEMI"},
        {':', "MOD_TRAIL_COLON"},
        {')', "MOD_TRAIL_RPAREN"},
        {']', "MOD_TRAIL_RBRACKET"},
        {'}', "MOD_TRAIL_RBRACE"},
        {'"', "MOD_TRAIL_RQUOTE"},
    };
    for (const auto& pm : punct_mods) {
        eng->trail_punct_mod[static_cast<uint8_t>(pm.first)] =
            eng->word_map.find(pm.second, std::strlen(pm.second));
    }

    // Build O(1) PUA decode tables
    eng->decode_a.assign(Stage1Engine::DECODE_A_LEN, Stage1Engine::DecodeEntry{0, 0, MOD_NONE, 0});
    eng->decode_b.assign(Stage1Engine::DECODE_B_LEN, Stage1Engine::DecodeEntry{0, 0, MOD_NONE, 0});
    eng->decode_pool.reserve(700000);

    auto set_decode = [&](uint32_t sym_cp, const Stage1Engine::DecodeEntry& entry) {
        if (sym_cp >= Stage1Engine::DECODE_A_BASE &&
            sym_cp < Stage1Engine::DECODE_A_BASE + Stage1Engine::DECODE_A_LEN) {
            eng->decode_a[sym_cp - Stage1Engine::DECODE_A_BASE] = entry;
        } else if (sym_cp >= Stage1Engine::DECODE_B_BASE &&
                   sym_cp < Stage1Engine::DECODE_B_BASE + Stage1Engine::DECODE_B_LEN) {
            eng->decode_b[sym_cp - Stage1Engine::DECODE_B_BASE] = entry;
        }
    };

    // First populate symbol_to_pattern
    PyObject* s2p_items = PyMapping_Items(s2p_obj);
    if (!s2p_items) { delete eng; return nullptr; }
    Py_ssize_t n_s2p = PyList_GET_SIZE(s2p_items);
    for (Py_ssize_t i = 0; i < n_s2p; ++i) {
        PyObject* tup = PyList_GET_ITEM(s2p_items, i);
        PyObject* sym_obj = PyTuple_GET_ITEM(tup, 0);
        PyObject* pat_obj = PyTuple_GET_ITEM(tup, 1);
        if (!PyUnicode_Check(sym_obj) || !PyUnicode_Check(pat_obj)) continue;
        if (PyUnicode_GET_LENGTH(sym_obj) != 1) continue;
        uint32_t sym_cp = static_cast<uint32_t>(PyUnicode_READ_CHAR(sym_obj, 0));
        uint32_t off = static_cast<uint32_t>(eng->decode_pool.size());
        Py_ssize_t plen = PyUnicode_GET_LENGTH(pat_obj);
        int kind = PyUnicode_KIND(pat_obj);
        const void* pdata = PyUnicode_DATA(pat_obj);
        for (Py_ssize_t k = 0; k < plen; ++k) {
            eng->decode_pool.push_back(static_cast<uint32_t>(PyUnicode_READ(kind, pdata, k)));
        }
        set_decode(sym_cp, Stage1Engine::DecodeEntry{off, static_cast<uint16_t>(plen), MOD_NONE, 1});
    }
    Py_DECREF(s2p_items);

    // Override with modifiers (modifiers take precedence in decode)
    PyObject* mod_items = PyMapping_Items(mods_obj);
    if (!mod_items) { delete eng; return nullptr; }
    Py_ssize_t n_mods = PyList_GET_SIZE(mod_items);
    for (Py_ssize_t i = 0; i < n_mods; ++i) {
        PyObject* tup = PyList_GET_ITEM(mod_items, i);
        PyObject* name_obj = PyTuple_GET_ITEM(tup, 0);
        PyObject* sym_obj = PyTuple_GET_ITEM(tup, 1);
        if (!PyUnicode_Check(name_obj) || !PyUnicode_Check(sym_obj)) continue;
        if (PyUnicode_GET_LENGTH(sym_obj) != 1) continue;
        uint32_t sym_cp = static_cast<uint32_t>(PyUnicode_READ_CHAR(sym_obj, 0));
        Py_ssize_t nlen = 0;
        const char* nstr = PyUnicode_AsUTF8AndSize(name_obj, &nlen);
        if (!nstr) continue;
        ModKind mk = mod_name_to_kind(std::string_view(nstr, static_cast<size_t>(nlen)));
        set_decode(sym_cp, Stage1Engine::DecodeEntry{0, 0, static_cast<uint8_t>(mk), 1});
    }
    Py_DECREF(mod_items);

    return PyCapsule_New(eng, "aicl.stage1", destroy_stage1);
}

static PyObject* py_encode_stage1(PyObject*, PyObject* args) {
    PyObject* cap;
    PyObject* text_obj;
    int track_mapping = 0;
    if (!PyArg_ParseTuple(args, "OO|p", &cap, &text_obj, &track_mapping)) {
        return nullptr;
    }
    auto* eng = static_cast<Stage1Engine*>(PyCapsule_GetPointer(cap, "aicl.stage1"));
    if (!eng) return nullptr;
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return nullptr;
    }

    thread_local std::vector<uint32_t> out_cps;
    thread_local std::vector<int32_t> raw_to_aicl;
    size_t matches = 0, literals = 0;
    std::vector<int32_t>* r2a_ptr = track_mapping ? &raw_to_aicl : nullptr;

    dispatch_unicode(text_obj, [&](auto reader, size_t n) {
        eng->encode_impl(reader, n, out_cps, matches, literals, r2a_ptr);
    });

    PyObject* out_str = cps_to_pyunicode(out_cps);
    if (!out_str) return nullptr;
    PyObject* r2a_obj = Py_None;
    if (track_mapping) {
        r2a_obj = int32_vec_to_pylist(raw_to_aicl);
        if (!r2a_obj) { Py_DECREF(out_str); return nullptr; }
    } else {
        Py_INCREF(Py_None);
    }
    PyObject* tup = PyTuple_New(4);
    PyTuple_SET_ITEM(tup, 0, out_str);
    PyTuple_SET_ITEM(tup, 1, PyLong_FromSize_t(matches));
    PyTuple_SET_ITEM(tup, 2, PyLong_FromSize_t(literals));
    PyTuple_SET_ITEM(tup, 3, r2a_obj);
    return tup;
}

static PyObject* py_decode_stage1(PyObject*, PyObject* args) {
    PyObject* cap;
    PyObject* text_obj;
    if (!PyArg_ParseTuple(args, "OO", &cap, &text_obj)) {
        return nullptr;
    }
    auto* eng = static_cast<Stage1Engine*>(PyCapsule_GetPointer(cap, "aicl.stage1"));
    if (!eng) return nullptr;
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "aiclText must be a string");
        return nullptr;
    }

    thread_local std::vector<uint32_t> out_cps;
    size_t expansions = 0, literals = 0;

    dispatch_unicode(text_obj, [&](auto reader, size_t n) {
        eng->decode_impl(reader, n, out_cps, expansions, literals);
    });

    PyObject* out_str = cps_to_pyunicode(out_cps);
    if (!out_str) return nullptr;
    PyObject* tup = PyTuple_New(3);
    PyTuple_SET_ITEM(tup, 0, out_str);
    PyTuple_SET_ITEM(tup, 1, PyLong_FromSize_t(expansions));
    PyTuple_SET_ITEM(tup, 2, PyLong_FromSize_t(literals));
    return tup;
}

static PyObject* py_build_bpe(PyObject*, PyObject* args) {
    PyObject* merges_obj;
    int32_t merge_base = 100000;
    int32_t num_merges = 0;
    if (!PyArg_ParseTuple(args, "O|ii", &merges_obj, &merge_base, &num_merges)) {
        return nullptr;
    }

    auto* eng = new BPEEngine();
    eng->merge_base = merge_base;

    PyObject* items = PyMapping_Items(merges_obj);
    if (!items) { delete eng; return nullptr; }
    Py_ssize_t n_rules = PyList_GET_SIZE(items);
    if (num_merges <= 0) num_merges = static_cast<int32_t>(n_rules);
    eng->num_merges = num_merges;

    if (n_rules == 0) {
        Py_DECREF(items);
        return PyCapsule_New(eng, "aicl.bpe", destroy_bpe);
    }

    struct RawRule {
        int32_t merged_id;
        int32_t a;
        int32_t b;
        int32_t rank;
        bool is_alias;
        bool is_caps;
    };
    std::vector<RawRule> rules;
    rules.reserve(static_cast<size_t>(n_rules));

    PyObject* key_a = PyUnicode_InternFromString("a");
    PyObject* key_b = PyUnicode_InternFromString("b");
    PyObject* key_r = PyUnicode_InternFromString("rank");
    PyObject* key_alias = PyUnicode_InternFromString("alias");
    PyObject* key_caps = PyUnicode_InternFromString("caps");

    for (Py_ssize_t i = 0; i < n_rules; ++i) {
        PyObject* tup = PyList_GET_ITEM(items, i);
        PyObject* id_obj = PyTuple_GET_ITEM(tup, 0);
        PyObject* rule_obj = PyTuple_GET_ITEM(tup, 1);

        long mid = PyLong_AsLong(id_obj);
        PyObject* oa = PyObject_GetItem(rule_obj, key_a);
        PyObject* ob = PyObject_GetItem(rule_obj, key_b);
        PyObject* orank = PyObject_GetItem(rule_obj, key_r);
        if (!oa || !ob || !orank || PyBool_Check(oa) || PyBool_Check(ob) || PyBool_Check(orank) ||
            !PyLong_Check(oa) || !PyLong_Check(ob) || !PyLong_Check(orank)) {
            Py_XDECREF(oa); Py_XDECREF(ob); Py_XDECREF(orank);
            Py_DECREF(key_a); Py_DECREF(key_b); Py_DECREF(key_r);
            Py_DECREF(key_alias); Py_DECREF(key_caps);
            Py_DECREF(items);
            delete eng;
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_TypeError, "merge rule a, b, rank must be integers");
            }
            return nullptr;
        }
        long a = PyLong_AsLong(oa);
        long b = PyLong_AsLong(ob);
        long r = PyLong_AsLong(orank);
        Py_DECREF(oa); Py_DECREF(ob); Py_DECREF(orank);

        bool is_alias = false;
        bool is_caps = false;
        if (PyMapping_HasKey(rule_obj, key_alias)) {
            PyObject* oal = PyObject_GetItem(rule_obj, key_alias);
            if (oal) {
                is_alias = (oal == Py_True);
                Py_DECREF(oal);
            }
            if (is_alias && PyMapping_HasKey(rule_obj, key_caps)) {
                is_caps = true;
            }
        }
        rules.push_back(RawRule{static_cast<int32_t>(mid), static_cast<int32_t>(a),
                                static_cast<int32_t>(b), static_cast<int32_t>(r),
                                is_alias, is_caps});
    }
    Py_DECREF(key_a); Py_DECREF(key_b); Py_DECREF(key_r);
    Py_DECREF(key_alias); Py_DECREF(key_caps);
    Py_DECREF(items);

    // Build full flat pair hash table
    std::vector<BPEEngine::PairSlot> all_slots;
    all_slots.reserve(rules.size());
    for (const auto& rr : rules) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(rr.a)) << 32) |
                       static_cast<uint32_t>(rr.b);
        all_slots.push_back(BPEEngine::PairSlot{key, rr.rank, rr.merged_id});
    }
    eng->full_table.build(all_slots);

    // Verify if disjoint L1 < L2 < Learned alias fast path is strictly sound
    std::vector<BPEEngine::PairSlot> l1_slots, l2_slots, learned_slots;
    std::unordered_map<int32_t, uint8_t> l1_b_set, l2_b_set, l1_merged_set;
    int32_t l1_max_rank = -1, l2_min_rank = INT32_MAX, l2_max_rank = -1, lrn_min_rank = INT32_MAX;
    bool ok = true;
    for (const auto& rr : rules) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(rr.a)) << 32) |
                       static_cast<uint32_t>(rr.b);
        if (rr.is_alias && !rr.is_caps) {
            if (rr.a < CP_BASE || rr.b < CP_BASE || rr.merged_id >= CP_BASE) { ok = false; break; }
            l1_slots.push_back(BPEEngine::PairSlot{key, rr.rank, rr.merged_id});
            l1_b_set[rr.b] = 1;
            l1_merged_set[rr.merged_id] = 1;
            if (rr.rank > l1_max_rank) l1_max_rank = rr.rank;
        } else if (rr.is_alias && rr.is_caps) {
            if (rr.a < CP_BASE || rr.merged_id >= CP_BASE) { ok = false; break; }
            l2_slots.push_back(BPEEngine::PairSlot{key, rr.rank, rr.merged_id});
            l2_b_set[rr.b] = 1;
            if (rr.rank < l2_min_rank) l2_min_rank = rr.rank;
            if (rr.rank > l2_max_rank) l2_max_rank = rr.rank;
        } else {
            if (rr.merged_id >= CP_BASE) { ok = false; break; }
            learned_slots.push_back(BPEEngine::PairSlot{key, rr.rank, rr.merged_id});
            if (rr.rank < lrn_min_rank) lrn_min_rank = rr.rank;
        }
    }
    if (ok && !l1_slots.empty() && l1_b_set.size() <= 64 && l2_b_set.size() <= 128) {
        if (!l2_slots.empty() && !(l1_max_rank < l2_min_rank)) ok = false;
        int32_t alias_max = l2_slots.empty() ? l1_max_rank : l2_max_rank;
        if (!learned_slots.empty() && !(alias_max < lrn_min_rank)) ok = false;
        if (ok) {
            for (const auto& rr : rules) {
                if (rr.is_alias && !rr.is_caps) {
                    if (l1_b_set.count(rr.a)) { ok = false; break; }
                } else if (rr.is_alias && rr.is_caps) {
                    if (l1_b_set.count(rr.a) || l2_b_set.count(rr.a) || !l1_merged_set.count(rr.b)) {
                        ok = false; break;
                    }
                } else {
                    if (l1_b_set.count(rr.merged_id) || l2_b_set.count(rr.merged_id)) {
                        ok = false; break;
                    }
                }
            }
        }
        if (ok) {
            eng->has_alias_fastpath = true;
            eng->l1_table.build(l1_slots);
            eng->l2_table.build(l2_slots);
            eng->learned_table.build(learned_slots);
            eng->l1_b_min = INT32_MAX; eng->l1_b_max = INT32_MIN;
            for (const auto& kv : l1_b_set) {
                eng->l1_b_list.push_back(kv.first);
                if (kv.first < eng->l1_b_min) eng->l1_b_min = kv.first;
                if (kv.first > eng->l1_b_max) eng->l1_b_max = kv.first;
            }
            eng->l2_b_min = INT32_MAX; eng->l2_b_max = INT32_MIN;
            for (const auto& kv : l2_b_set) {
                eng->l2_b_list.push_back(kv.first);
                if (kv.first < eng->l2_b_min) eng->l2_b_min = kv.first;
                if (kv.first > eng->l2_b_max) eng->l2_b_max = kv.first;
            }
        }
    }

    // Build flat CSR expansion table for O(1) detokenize
    int32_t max_id_offset = num_merges;
    for (const auto& rr : rules) {
        if (rr.merged_id >= merge_base && rr.merged_id - merge_base + 1 > max_id_offset) {
            max_id_offset = rr.merged_id - merge_base + 1;
        }
    }
    eng->num_merges = max_id_offset;
    eng->expand_off.assign(static_cast<size_t>(max_id_offset), 0);
    eng->expand_len.assign(static_cast<size_t>(max_id_offset), 0);
    eng->expand_pool.reserve(static_cast<size_t>(max_id_offset) * 3);

    std::vector<std::pair<int32_t, int32_t>> ab_table(static_cast<size_t>(max_id_offset), {-1, -1});
    for (const auto& rr : rules) {
        if (rr.merged_id >= merge_base && rr.merged_id < merge_base + max_id_offset) {
            ab_table[static_cast<size_t>(rr.merged_id - merge_base)] = {rr.a, rr.b};
        }
    }

    std::vector<uint8_t> done(static_cast<size_t>(max_id_offset), 0);
    std::vector<uint32_t> tmp;
    tmp.reserve(32);

    auto resolve = [&](auto&& self, int32_t tid) -> void {
        if (tid >= merge_base && tid < merge_base + max_id_offset) {
            size_t idx = static_cast<size_t>(tid - merge_base);
            if (!done[idx]) {
                auto ab = ab_table[idx];
                if (ab.first != -1) {
                    size_t start_tmp = tmp.size();
                    self(self, ab.first);
                    self(self, ab.second);
                    uint32_t off = static_cast<uint32_t>(eng->expand_pool.size());
                    uint32_t len = static_cast<uint32_t>(tmp.size() - start_tmp);
                    eng->expand_pool.insert(eng->expand_pool.end(), tmp.begin() + start_tmp, tmp.end());
                    eng->expand_off[idx] = off;
                    eng->expand_len[idx] = len;
                    done[idx] = 1;
                    return;
                }
            } else {
                const uint32_t* p = eng->expand_pool.data() + eng->expand_off[idx];
                tmp.insert(tmp.end(), p, p + eng->expand_len[idx]);
                return;
            }
        }
        if (tid >= CP_BASE) {
            int32_t cp = tid - CP_BASE;
            if (cp >= 0 && cp <= 0x10FFFF) {
                tmp.push_back(static_cast<uint32_t>(cp));
            }
        }
    };

    for (int32_t i = 0; i < max_id_offset; ++i) {
        if (!done[i] && ab_table[i].first != -1) {
            tmp.clear();
            resolve(resolve, merge_base + i);
        }
    }

    return PyCapsule_New(eng, "aicl.bpe", destroy_bpe);
}

static PyObject* py_bpe_merge_ids(PyObject*, PyObject* args) {
    PyObject* cap;
    PyObject* ids_obj;
    int with_map = 0;
    if (!PyArg_ParseTuple(args, "OO|p", &cap, &ids_obj, &with_map)) {
        return nullptr;
    }
    auto* eng = static_cast<BPEEngine*>(PyCapsule_GetPointer(cap, "aicl.bpe"));
    if (!eng) return nullptr;

    PyObject* seq = PySequence_Fast(ids_obj, "ids must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    thread_local std::vector<int32_t> in_ids;
    in_ids.resize(static_cast<size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        in_ids[static_cast<size_t>(i)] = static_cast<int32_t>(v);
    }
    Py_DECREF(seq);

    thread_local BPEEngine::Scratch sc;
    thread_local std::vector<int32_t> out_ids;
    thread_local std::vector<int32_t> out_map;
    eng->merge_core(in_ids.data(), in_ids.size(), with_map != 0, out_ids, with_map ? &out_map : nullptr, sc);

    PyObject* py_ids = int32_vec_to_pylist(out_ids);
    if (!py_ids) return nullptr;
    if (!with_map) return py_ids;

    PyObject* py_map = int32_vec_to_pylist(out_map);
    if (!py_map) { Py_DECREF(py_ids); return nullptr; }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, py_ids);
    PyTuple_SET_ITEM(tup, 1, py_map);
    return tup;
}

static PyObject* py_tokenize_str(PyObject*, PyObject* args) {
    PyObject* cap;
    PyObject* text_obj;
    int with_map = 0;
    if (!PyArg_ParseTuple(args, "OO|p", &cap, &text_obj, &with_map)) {
        return nullptr;
    }
    auto* eng = static_cast<BPEEngine*>(PyCapsule_GetPointer(cap, "aicl.bpe"));
    if (!eng) return nullptr;
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "aiclText must be a string");
        return nullptr;
    }

    thread_local std::vector<int32_t> in_ids;
    dispatch_unicode(text_obj, [&](auto reader, size_t n) {
        in_ids.resize(n);
        for (size_t i = 0; i < n; ++i) {
            in_ids[i] = CP_BASE + static_cast<int32_t>(reader(i));
        }
    });

    thread_local BPEEngine::Scratch sc;
    thread_local std::vector<int32_t> out_ids;
    thread_local std::vector<int32_t> out_map;
    eng->merge_core(in_ids.data(), in_ids.size(), with_map != 0, out_ids, with_map ? &out_map : nullptr, sc);

    PyObject* py_ids = int32_vec_to_pylist(out_ids);
    if (!py_ids) return nullptr;
    if (!with_map) return py_ids;

    PyObject* py_map = int32_vec_to_pylist(out_map);
    if (!py_map) { Py_DECREF(py_ids); return nullptr; }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, py_ids);
    PyTuple_SET_ITEM(tup, 1, py_map);
    return tup;
}

static PyObject* py_detokenize_ids(PyObject*, PyObject* args) {
    PyObject* cap;
    PyObject* ids_obj;
    if (!PyArg_ParseTuple(args, "OO", &cap, &ids_obj)) {
        return nullptr;
    }
    auto* eng = static_cast<BPEEngine*>(PyCapsule_GetPointer(cap, "aicl.bpe"));
    if (!eng) return nullptr;

    PyObject* seq = PySequence_Fast(ids_obj, "ids must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    thread_local std::vector<int32_t> in_ids;
    in_ids.resize(static_cast<size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        in_ids[static_cast<size_t>(i)] = static_cast<int32_t>(v);
    }
    Py_DECREF(seq);

    thread_local std::vector<uint32_t> out_cps;
    if (!eng->detokenize_to_cps(in_ids.data(), in_ids.size(), out_cps)) {
        PyErr_SetString(PyExc_ValueError, "token id outside the vocabulary's ranges");
        return nullptr;
    }
    return cps_to_pyunicode(out_cps);
}

// FUSED Stage 1 + Stage 2: text -> list[int] with ZERO intermediate Python string!
static PyObject* py_encode_ids(PyObject*, PyObject* args) {
    PyObject* s1_cap;
    PyObject* bpe_cap;
    PyObject* text_obj;
    if (!PyArg_ParseTuple(args, "OOO", &s1_cap, &bpe_cap, &text_obj)) {
        return nullptr;
    }
    auto* s1 = static_cast<Stage1Engine*>(PyCapsule_GetPointer(s1_cap, "aicl.stage1"));
    auto* bpe = static_cast<BPEEngine*>(PyCapsule_GetPointer(bpe_cap, "aicl.bpe"));
    if (!s1 || !bpe) return nullptr;
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return nullptr;
    }

    thread_local std::vector<uint32_t> aicl_cps;
    thread_local std::vector<int32_t> in_ids;
    thread_local std::vector<int32_t> out_ids;
    thread_local BPEEngine::Scratch sc;
    size_t matches = 0, literals = 0;

    dispatch_unicode(text_obj, [&](auto reader, size_t n) {
        s1->encode_impl(reader, n, aicl_cps, matches, literals, nullptr);
    });
    in_ids.resize(aicl_cps.size());
    for (size_t i = 0; i < aicl_cps.size(); ++i) {
        in_ids[i] = CP_BASE + static_cast<int32_t>(aicl_cps[i]);
    }
    bpe->merge_core(in_ids.data(), in_ids.size(), false, out_ids, nullptr, sc);
    return int32_vec_to_pylist(out_ids);
}

// FUSED Detokenize + Stage 1 Decode: list[int] -> text with ZERO intermediate Python string!
static PyObject* py_decode_ids(PyObject*, PyObject* args) {
    PyObject* s1_cap;
    PyObject* bpe_cap;
    PyObject* ids_obj;
    if (!PyArg_ParseTuple(args, "OOO", &s1_cap, &bpe_cap, &ids_obj)) {
        return nullptr;
    }
    auto* s1 = static_cast<Stage1Engine*>(PyCapsule_GetPointer(s1_cap, "aicl.stage1"));
    auto* bpe = static_cast<BPEEngine*>(PyCapsule_GetPointer(bpe_cap, "aicl.bpe"));
    if (!s1 || !bpe) return nullptr;

    PyObject* seq = PySequence_Fast(ids_obj, "ids must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    thread_local std::vector<int32_t> in_ids;
    in_ids.resize(static_cast<size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        in_ids[static_cast<size_t>(i)] = static_cast<int32_t>(v);
    }
    Py_DECREF(seq);

    if (PyObject* fast = bpe->try_fast_decode_ascii(s1, in_ids.data(), in_ids.size())) {
        return fast;
    }
    if (PyErr_Occurred()) return nullptr;

    thread_local std::vector<uint32_t> aicl_cps;
    thread_local std::vector<uint32_t> out_cps;
    if (!bpe->detokenize_to_cps(in_ids.data(), in_ids.size(), aicl_cps)) {
        PyErr_SetString(PyExc_ValueError, "token id outside the vocabulary's ranges");
        return nullptr;
    }
    size_t expansions = 0, literals = 0;
    s1->decode_impl(
        [&](size_t i) noexcept -> uint32_t { return aicl_cps[i]; },
        aicl_cps.size(), out_cps, expansions, literals
    );
    return cps_to_pyunicode(out_cps);
}

static PyObject* py_encode_batch(PyObject*, PyObject* args) {
    PyObject* s1_cap;
    PyObject* bpe_cap;
    PyObject* texts_obj;
    if (!PyArg_ParseTuple(args, "OOO", &s1_cap, &bpe_cap, &texts_obj)) {
        return nullptr;
    }
    auto* s1 = static_cast<Stage1Engine*>(PyCapsule_GetPointer(s1_cap, "aicl.stage1"));
    auto* bpe = static_cast<BPEEngine*>(PyCapsule_GetPointer(bpe_cap, "aicl.bpe"));
    if (!s1 || !bpe) return nullptr;

    PyObject* seq = PySequence_Fast(texts_obj, "texts must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    PyObject* result = PyList_New(count);
    if (!result) { Py_DECREF(seq); return nullptr; }

    thread_local std::vector<uint32_t> aicl_cps;
    thread_local std::vector<int32_t> in_ids;
    thread_local std::vector<int32_t> out_ids;
    thread_local BPEEngine::Scratch sc;
    PyObject** items = PySequence_Fast_ITEMS(seq);

    for (Py_ssize_t k = 0; k < count; ++k) {
        PyObject* text_obj = items[k];
        if (!PyUnicode_Check(text_obj)) {
            Py_DECREF(result);
            Py_DECREF(seq);
            PyErr_SetString(PyExc_TypeError, "all batch elements must be strings");
            return nullptr;
        }
        size_t matches = 0, literals = 0;
        dispatch_unicode(text_obj, [&](auto reader, size_t n) {
            s1->encode_impl(reader, n, aicl_cps, matches, literals, nullptr);
        });
        in_ids.resize(aicl_cps.size());
        for (size_t i = 0; i < aicl_cps.size(); ++i) {
            in_ids[i] = CP_BASE + static_cast<int32_t>(aicl_cps[i]);
        }
        bpe->merge_core(in_ids.data(), in_ids.size(), false, out_ids, nullptr, sc);
        PyObject* py_ids = int32_vec_to_pylist(out_ids);
        if (!py_ids) {
            Py_DECREF(result);
            Py_DECREF(seq);
            return nullptr;
        }
        PyList_SET_ITEM(result, k, py_ids);
    }
    Py_DECREF(seq);
    return result;
}

static PyObject* py_decode_batch(PyObject*, PyObject* args) {
    PyObject* s1_cap;
    PyObject* bpe_cap;
    PyObject* batch_obj;
    if (!PyArg_ParseTuple(args, "OOO", &s1_cap, &bpe_cap, &batch_obj)) {
        return nullptr;
    }
    auto* s1 = static_cast<Stage1Engine*>(PyCapsule_GetPointer(s1_cap, "aicl.stage1"));
    auto* bpe = static_cast<BPEEngine*>(PyCapsule_GetPointer(bpe_cap, "aicl.bpe"));
    if (!s1 || !bpe) return nullptr;

    PyObject* seq = PySequence_Fast(batch_obj, "batch must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    PyObject* result = PyList_New(count);
    if (!result) { Py_DECREF(seq); return nullptr; }

    thread_local std::vector<int32_t> in_ids;
    thread_local std::vector<uint32_t> aicl_cps;
    thread_local std::vector<uint32_t> out_cps;
    PyObject** outer = PySequence_Fast_ITEMS(seq);

    for (Py_ssize_t k = 0; k < count; ++k) {
        PyObject* inner = PySequence_Fast(outer[k], "each batch item must be a sequence of ints");
        if (!inner) { Py_DECREF(result); Py_DECREF(seq); return nullptr; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(inner);
        in_ids.resize(static_cast<size_t>(n));
        PyObject** elems = PySequence_Fast_ITEMS(inner);
        for (Py_ssize_t i = 0; i < n; ++i) {
            long v = PyLong_AsLong(elems[i]);
            if (v == -1 && PyErr_Occurred()) {
                Py_DECREF(inner); Py_DECREF(result); Py_DECREF(seq);
                return nullptr;
            }
            in_ids[static_cast<size_t>(i)] = static_cast<int32_t>(v);
        }
        Py_DECREF(inner);

        PyObject* out_str = bpe->try_fast_decode_ascii(s1, in_ids.data(), in_ids.size());
        if (!out_str) {
            if (PyErr_Occurred()) { Py_DECREF(result); Py_DECREF(seq); return nullptr; }
            if (!bpe->detokenize_to_cps(in_ids.data(), in_ids.size(), aicl_cps)) {
                Py_DECREF(result); Py_DECREF(seq);
                PyErr_SetString(PyExc_ValueError, "token id outside the vocabulary's ranges");
                return nullptr;
            }
            size_t expansions = 0, literals = 0;
            s1->decode_impl(
                [&](size_t i) noexcept -> uint32_t { return aicl_cps[i]; },
                aicl_cps.size(), out_cps, expansions, literals
            );
            out_str = cps_to_pyunicode(out_cps);
            if (!out_str) { Py_DECREF(result); Py_DECREF(seq); return nullptr; }
        }
        PyList_SET_ITEM(result, k, out_str);
    }
    Py_DECREF(seq);
    return result;
}

// Experimental opt-in shortest-path segmentation of existing merge expansions.
// Edges are keyed by (trie node, Unicode code point), and terminals retain the
// smallest ID for duplicate expansions, matching the Python reference.
struct OptimalEngine {
    std::unordered_map<uint64_t, uint32_t> edges;
    std::vector<int32_t> terminal{-1};
};

static void destroy_optimal(PyObject* cap) {
    delete static_cast<OptimalEngine*>(PyCapsule_GetPointer(cap, "aicl.optimal"));
}

static PyObject* py_build_optimal(PyObject*, PyObject* args) {
    PyObject* pieces;
    if (!PyArg_ParseTuple(args, "O", &pieces)) return nullptr;
    PyObject* items = PyMapping_Items(pieces);
    if (!items) return nullptr;
    auto* eng = new OptimalEngine();
    const Py_ssize_t count = PyList_GET_SIZE(items);
    eng->edges.reserve(static_cast<size_t>(count) * 3);
    for (Py_ssize_t k = 0; k < count; ++k) {
        PyObject* pair = PyList_GET_ITEM(items, k);
        PyObject* text = PyTuple_GET_ITEM(pair, 0);
        PyObject* value = PyTuple_GET_ITEM(pair, 1);
        if (!PyUnicode_Check(text) || !PyLong_Check(value)) {
            Py_DECREF(items); delete eng;
            PyErr_SetString(PyExc_TypeError, "pieces must map strings to integer token IDs");
            return nullptr;
        }
        long id = PyLong_AsLong(value);
        if (PyErr_Occurred() || id < 0 || id > INT32_MAX) {
            Py_DECREF(items); delete eng;
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid token ID");
            return nullptr;
        }
        dispatch_unicode(text, [&](auto reader, size_t n) {
            if (n < 2) return;
            uint32_t node = 0;
            for (size_t i = 0; i < n; ++i) {
                uint64_t key = (static_cast<uint64_t>(node) << 32) | reader(i);
                auto edge = eng->edges.find(key);
                if (edge == eng->edges.end()) {
                    uint32_t next = static_cast<uint32_t>(eng->terminal.size());
                    eng->terminal.push_back(-1);
                    eng->edges.emplace(key, next);
                    node = next;
                } else node = edge->second;
            }
            int32_t& token = eng->terminal[node];
            if (token < 0 || id < token) token = static_cast<int32_t>(id);
        });
    }
    Py_DECREF(items);
    PyObject* cap = PyCapsule_New(eng, "aicl.optimal", destroy_optimal);
    if (!cap) delete eng;
    return cap;
}

static PyObject* optimal_segment(const OptimalEngine* eng, const std::vector<uint32_t>& cps) {
    const size_t n = cps.size();
    std::vector<size_t> cost(n + 1, 0), next(n);
    std::vector<int32_t> chosen(n), out;
    for (size_t i = n; i-- > 0;) {
        cost[i] = 1 + cost[i + 1];
        chosen[i] = CP_BASE + static_cast<int32_t>(cps[i]);
        next[i] = i + 1;
        uint32_t node = 0;
        for (size_t j = i; j < n; ++j) {
            uint64_t key = (static_cast<uint64_t>(node) << 32) | cps[j];
            auto edge = eng->edges.find(key);
            if (edge == eng->edges.end()) break;
            node = edge->second;
            int32_t token = eng->terminal[node];
            if (token >= 0 && 1 + cost[j + 1] < cost[i]) {
                cost[i] = 1 + cost[j + 1];
                chosen[i] = token;
                next[i] = j + 1;
            }
        }
    }
    out.reserve(cost[0]);
    for (size_t i = 0; i < n; i = next[i]) out.push_back(chosen[i]);
    return int32_vec_to_pylist(out);
}

static PyObject* py_optimal_segment(PyObject*, PyObject* args) {
    PyObject *cap, *text;
    if (!PyArg_ParseTuple(args, "OO", &cap, &text)) return nullptr;
    auto* eng = static_cast<OptimalEngine*>(PyCapsule_GetPointer(cap, "aicl.optimal"));
    if (!eng) return nullptr;
    if (!PyUnicode_Check(text)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string"); return nullptr;
    }
    std::vector<uint32_t> cps;
    dispatch_unicode(text, [&](auto reader, size_t n) {
        cps.resize(n);
        for (size_t i = 0; i < n; ++i) cps[i] = reader(i);
    });
    return optimal_segment(eng, cps);
}

static PyObject* py_encode_optimal(PyObject*, PyObject* args) {
    PyObject *s1_cap, *opt_cap, *text;
    if (!PyArg_ParseTuple(args, "OOO", &s1_cap, &opt_cap, &text)) return nullptr;
    auto* s1 = static_cast<Stage1Engine*>(PyCapsule_GetPointer(s1_cap, "aicl.stage1"));
    auto* opt = static_cast<OptimalEngine*>(PyCapsule_GetPointer(opt_cap, "aicl.optimal"));
    if (!s1 || !opt) return nullptr;
    if (!PyUnicode_Check(text)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string"); return nullptr;
    }
    std::vector<uint32_t> cps;
    size_t matches = 0, literals = 0;
    dispatch_unicode(text, [&](auto reader, size_t n) {
        s1->encode_impl(reader, n, cps, matches, literals, nullptr);
    });
    return optimal_segment(opt, cps);
}

static PyMethodDef NativeMethods[] = {
    {"build_optimal", py_build_optimal, METH_VARARGS, "Build an experimental shortest-path index."},
    {"optimal_segment", py_optimal_segment, METH_VARARGS, "Shortest-path segmentation of Stage 1 text."},
    {"encode_optimal", py_encode_optimal, METH_VARARGS, "Opt-in fused shortest-path encoding."},
    {"build_stage1", py_build_stage1, METH_VARARGS, "Compile Stage 1 dictionary engine."},
    {"encode_stage1", py_encode_stage1, METH_VARARGS, "Fast Stage 1 encode."},
    {"decode_stage1", py_decode_stage1, METH_VARARGS, "Fast Stage 1 decode."},
    {"build_bpe", py_build_bpe, METH_VARARGS, "Compile Stage 2 BPE engine."},
    {"bpe_merge_ids", py_bpe_merge_ids, METH_VARARGS, "Fast Stage 2 BPE merge over integer IDs."},
    {"tokenize_str", py_tokenize_str, METH_VARARGS, "Fast Stage 2 BPE tokenize over AICL string."},
    {"detokenize_ids", py_detokenize_ids, METH_VARARGS, "Fast Stage 2 detokenize."},
    {"encode_ids", py_encode_ids, METH_VARARGS, "Fused Stage 1 + Stage 2 text -> token IDs."},
    {"decode_ids", py_decode_ids, METH_VARARGS, "Fused detokenize + Stage 1 token IDs -> text."},
    {"encode_batch", py_encode_batch, METH_VARARGS, "Fused batch text -> token IDs."},
    {"decode_batch", py_decode_batch, METH_VARARGS, "Fused batch token IDs -> text."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef nativemodule = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native C++17 accelerator for AICL Stage 1 & Stage 2 tokenization.",
    -1,
    NativeMethods
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    init_static_tables();
    return PyModule_Create(&nativemodule);
}
