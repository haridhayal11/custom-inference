// Prompt cache. Finds which part of a new prompt is already in the KV caches, and saves states so that more
// prompts can be reused.
//  - Full-attention layers can be cut back to any position, sliding-window layers only a little (see
//    engine.h). Their window is therefore saved to host memory after every prompt and every answer.
//  - When another conversation takes over, the state of the current one is parked in host memory.
#pragma once
#include "engine.h"
#include <algorithm>
#include <list>

struct HostBuf {
    static inline size_t total = 0;
    void * m;
    size_t n;

    explicit HostBuf(size_t n) : m(Engine::host_alloc(n)), n(n) { total += n; }

    ~HostBuf() {
        total -= n;
        Engine::host_free(m);
    }

    HostBuf(const HostBuf &) = delete;
};

using Buf = std::shared_ptr<HostBuf>;

struct PromptCache {
    static constexpr int WORTH = 1024;  // shorter states are cheaper to recompute (~0.25 s) than to manage

    // restores any position in [hw - slack, n]
    struct Window {
        int n, hw;
        Buf b;
    };

    struct Session {
        std::vector<int> toks;
        std::vector<Window> win;
        Buf global;
    };

    Engine & e;
    size_t budget;
    Session cur;
    std::list<Session> parked;  // most recently used first

    PromptCache(Engine & e, size_t budget) : e(e), budget(budget) {}

    static int common(const std::vector<int> & a, const std::vector<int> & b) {
        size_t i = 0, n = std::min(a.size(), b.size());
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    // longest reusable prefix of a session (at most cp) through its saved windows
    int reach(const Session & s, int cp, const Window ** via) const {
        int best = 0;
        for (auto & w : s.win) {
            const int p = std::min(w.n, cp);
            if (p >= w.hw - e.rewind_slack() && p > best) {
                best = p;
                *via = &w;
            }
        }
        return best;
    }

    void trim(Session & s, int cp) {
        for (auto & w : s.win) w.n = std::min(w.n, cp);
        s.win.erase(
            std::remove_if(s.win.begin(), s.win.end(),
                           [&](const Window & w) { return w.n < w.hw - e.rewind_slack() || w.n == 0; }),
            s.win.end());
    }

    void save_window() {
        const int n = e.n_past();
        if (!budget || n < WORTH) return;
        for (auto & w : cur.win)
            if (w.n == n) return;
        if (cur.win.size() >= 8) cur.win.erase(cur.win.begin());
        make_room(e.window_bytes());
        auto b = std::make_shared<HostBuf>(e.window_bytes());
        e.save_window(b->m);
        cur.win.push_back({n, e.high_water(), b});
    }

    void make_room(size_t need) {
        while (HostBuf::total + need > budget && (!parked.empty() || !cur.win.empty())) {
            e.sync();
            if (!parked.empty())
                parked.pop_back();
            else
                cur.win.erase(cur.win.begin());
        }
    }

    // keeps the current conversation before its positions are overwritten
    void park() {
        const int n = cur.toks.size();
        const size_t need = e.global_bytes(n);
        if (n < WORTH || cur.win.empty() || need + e.window_bytes() > budget) return;
        // drop older copies of this conversation
        for (auto it = parked.begin(); it != parked.end();) {
            if (common(it->toks, cur.toks) == (int)it->toks.size()) {
                e.sync();
                it = parked.erase(it);
            } else
                ++it;
        }
        make_room(need);
        if (HostBuf::total + need > budget) return;
        cur.global = std::make_shared<HostBuf>(need);
        e.save_global(cur.global->m, n);
        parked.push_front(cur);
        cur.global.reset();
    }

    // Brings the longest cached prefix of the prompt onto the GPU. Returns its length, which is always less
    // than the prompt length.
    int place(const std::vector<int> & prompt) {
        const int lim = prompt.size() - 1, cp = std::min(lim, common(cur.toks, prompt));
        const Window * via = nullptr;
        int best = e.can_rewind(cp) ? cp : reach(cur, cp, &via);
        auto from = parked.end();
        for (auto it = parked.begin(); it != parked.end(); ++it) {
            const Window * w = nullptr;
            const int r = reach(*it, std::min(lim, common(it->toks, prompt)), &w);
            if (r > best + WORTH / 2) {
                best = r;
                via = w;
                from = it;
            }
        }
        if (from != parked.end()) {
            const Window w = *via;
            Session next = *from;
            parked.splice(parked.begin(), parked, from);
            park();
            e.sync();
            e.load_global(next.global->m, best);
            e.load_window(w.b->m, w.hw, best);
            next.global.reset();
            cur = std::move(next);
        } else {
            if (via) {
                const Window w = *via;
                if ((int)cur.toks.size() - best > WORTH) park();
                e.load_window(w.b->m, w.hw, best);
            } else {
                if ((int)cur.toks.size() - best > WORTH) park();
                e.rewind(best);
            }
        }
        trim(cur, best);
        cur.toks.assign(prompt.begin(), prompt.begin() + best);
        return best;
    }
};
