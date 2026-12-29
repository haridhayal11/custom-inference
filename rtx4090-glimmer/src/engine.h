// Muse Glimmer 1.5 30B + DFlash-2 drafter on one RTX 4090. One sequence, one caller thread.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// top_k: at most 64 candidates are kept (0 = 64); temp 0 = greedy
struct SampleParams {
    float temp = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
};

// how the drafter's lattice becomes branch probabilities, fitted offline on recorded steps
struct DraftParams {
    float tau = 0.54f;   // lattice temperature
    float beta = 2.86f;  // softness of the prediction
    float cut = 0.0f;    // how much of the tail that top_p cuts is left out, 1 = all of it
};

struct Engine {
    struct Impl;
    std::unique_ptr<Impl> p;
    Engine(const std::string & target, const std::string & draft, int n_ctx);
    ~Engine();
    int n_ctx() const;
    int n_past() const;  // cached positions
    size_t vram() const;

    // ---- generation
    // prefill() returns the first token. Then submit() and collect() steps, keeping two in flight.
    // n_end: total prompt length when a prompt is fed in pieces
    int prefill(const std::vector<int> & tokens, const SampleParams & sp, int n_end = 0);
    void submit();                                 // enqueue one step, returns immediately
    int collect(std::vector<int> & out);           // wait for the oldest step and append its tokens
    void drain(std::vector<int> * out = nullptr);  // finish all submitted steps

    // ---- constrained sampling
    // after prefill(), look at the logits and replace the sampled token
    std::vector<float> last_logits();
    void set_next(int token);
    // Tokens at positions at, at+1, ... for drafting by lookup. prefill() does this for its own tokens, so it
    // is only needed for a prompt whose start was cached.
    void history(const std::vector<int> & tokens, int at = 0);

    // ---- cache control
    // Sliding-window layers keep a ring, so only short rewinds are possible without a saved window.
    bool can_rewind(int n) const;
    void rewind(int n);        // drop cached positions >= n
    int high_water() const;    // highest position written; belongs to a saved window
    int rewind_slack() const;  // a window saved at high water h can restore any n in [h - slack, h]
    size_t window_bytes() const, global_bytes(int n) const;
    void save_window(void * host), load_window(const void * host, int high_water, int n);
    void save_global(void * host, int n), load_global(const void * host, int n);
    void sync();
    static void * host_alloc(size_t bytes);  // page-locked memory for the saves
    static void host_free(void * m);

    // ---- test hooks
    void set_draft(const DraftParams & d);
    // append every step's lattice and accepted tokens to a file, also with GLIM_REC=<file>
    void record(const char * path);
    // logits of the first and last 64 positions
    std::vector<float> logits(const std::vector<int> & tokens);
    // drafter output for an anchor after prefill
    void lattice(int anchor, std::vector<int> & ids, std::vector<float> & lat);
};
