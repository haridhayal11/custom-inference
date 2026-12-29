// OpenAI-compatible HTTP server for the engine. The tokenizer, chat templates, grammars and the parsing of
// tool calls and reasoning come from llama.cpp.
#include "cache.h"
#include "chat.h"
#include "common.h"
#include "httplib.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "reasoning-budget.h"
#include "sampling.h"
#include <nlohmann/json.hpp>
#include <netinet/in.h>
#include <sys/socket.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <ctime>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>

using json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

struct Args {
    std::string model, draft, host = "127.0.0.1", alias = "muse-glimmer-1.5-30b";
    int port = 8080, ctx = 32768;
    size_t cache_mib = 8192;
    SampleParams sp;
    std::vector<std::string> keys;
} args;

static const llama_vocab * vocab;
static llama_model * vmodel;
static common_chat_templates_ptr tmpls;
static std::unique_ptr<Engine> engine;
static std::unique_ptr<PromptCache> cache;

struct HttpError : std::runtime_error {
    int code;
    std::string type;

    HttpError(int c, const std::string & m, const std::string & t = "invalid_request_error")
        : std::runtime_error(m), code(c), type(t) {}
};

// one request at a time on the GPU, first come first served
struct Turnstile {
    std::mutex m;
    std::condition_variable cv;
    uint64_t next = 0, serving = 0;

    struct Hold {
        Turnstile & t;

        explicit Hold(Turnstile & t) : t(t) {
            std::unique_lock<std::mutex> l(t.m);
            const uint64_t me = t.next++;
            t.cv.wait(l, [&] { return t.serving == me; });
        }

        ~Hold() {
            {
                std::lock_guard<std::mutex> l(t.m);
                ++t.serving;
            }
            t.cv.notify_all();
        }
    };
} turnstile;

// ---- constrained decoding
// The GPU samples freely and the grammar checks the tokens afterwards. A rejected token is resampled from the
// same distribution with the grammar applied, which gives exactly the constrained distribution:
//     p(x) + P(rejected)*p(x)/P(allowed) = p(x)/P(allowed)
// Lazy grammars (tool calls) only start at a trigger and never inside the reasoning block, as in llama.cpp's
// common_sampler.
struct Grammar {
    llama_sampler *g = nullptr, *think = nullptr;

    explicit Grammar(const std::string & text) : g(llama_sampler_init_grammar(vocab, text.c_str(), "root")) {
        if (!g) throw HttpError(400, "failed to parse grammar");
    }

    explicit Grammar(const common_chat_session & ses) {
        common_params_sampling sm;
        ses.apply_sampling(sm);
        const auto prefix = common_tokenize(vocab, ses.generation_prompt(), false, true);
        if (!sm.grammar_lazy) {
            g = llama_sampler_init_grammar(vocab, ses.grammar().c_str(), "root");
            if (g)
                for (int t : prefix) llama_sampler_accept(g, t);
        } else {
            std::vector<std::string> pat;
            std::vector<llama_token> tok;
            std::vector<const char *> pc;
            for (auto & t : sm.grammar_triggers) {
                switch (t.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD: pat.push_back(regex_escape(t.value)); break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN: pat.push_back(t.value); break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                    pat.push_back((t.value.empty() || t.value.front() != '^' ? "^" : "") + t.value +
                                  (t.value.empty() || t.value.back() != '$' ? "$" : ""));
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN: tok.push_back(t.token); break;
                }
            }
            for (auto & x : pat) pc.push_back(x.c_str());
            g = llama_sampler_init_grammar_lazy_patterns(vocab, ses.grammar().c_str(), "root", pc.data(),
                                                         pc.size(), tok.data(), tok.size());
            std::vector<llama_tokens> ends;
            for (auto & e : ses.thinking_end_tags())
                if (!e.empty()) ends.push_back(common_tokenize(vocab, e, false, true));
            if (g && !ses.thinking_start_tag().empty() && !ends.empty()) {
                think = common_reasoning_budget_init(
                    vocab, {common_tokenize(vocab, ses.thinking_start_tag(), false, true)}, ends, {},
                    INT32_MAX);
                for (int t : prefix) llama_sampler_accept(think, t);
            }
        }
        if (!g) throw HttpError(400, "failed to parse grammar");
    }

    ~Grammar() {
        llama_sampler_free(g);
        if (think) llama_sampler_free(think);
    }

    Grammar(const Grammar &) = delete;

    bool active() const {
        if (!think) return true;
        const auto s = common_reasoning_budget_get_state(think);
        return s == REASONING_BUDGET_IDLE || s == REASONING_BUDGET_DONE;
    }

    bool allows(int t) {
        if (!active()) return true;
        llama_token_data d{t, 1.0f, 0.0f};
        llama_token_data_array a{&d, 1, -1, false};
        llama_sampler_apply(g, &a);
        return d.logit != -INFINITY;
    }

    void accept(int t) {
        const bool on = active();
        if (think) {
            llama_sampler_accept(think, t);
            if (!on && common_reasoning_budget_get_state(think) == REASONING_BUDGET_DONE)
                if (auto * e = common_reasoning_budget_get_end_match(think))
                    for (int x : *e) llama_sampler_accept(g, x);
        }
        if (on) llama_sampler_accept(g, t);
    }

    // Samples from the candidates the GPU would have kept (top-k, top-p, min-p), minus the forbidden ones.
    // The whole vocabulary is used only if none is left.
    int sample(const std::vector<float> & lg, const SampleParams & sp, std::mt19937_64 & rng) {
        std::vector<llama_token_data> d(lg.size());
        for (size_t i = 0; i < lg.size(); ++i) d[i] = {(llama_token)i, lg[i], 0.0f};
        const size_t k = std::min<size_t>(sp.top_k > 0 ? sp.top_k : 64, 64);
        auto more = [](const llama_token_data & x, const llama_token_data & y) { return x.logit > y.logit; };
        auto kept = [&] {
            std::partial_sort(d.begin(), d.begin() + k, d.end(), more);
            double s = 0, c = 0;
            for (size_t i = 0; i < k; ++i) s += d[i].p = std::exp(d[i].logit - d[0].logit);
            size_t n = 0;
            while (n < k && c < sp.top_p * s && d[n].p >= sp.min_p && d[n].p > 0) c += d[n++].p;
            return std::max<size_t>(1, n);
        };
        auto mask = [&](size_t n) {
            llama_token_data_array a{d.data(), n, -1, false};
            llama_sampler_apply(g, &a);
        };
        size_t n = kept();
        auto all = d;
        mask(n);
        if (std::none_of(d.begin(), d.begin() + n, [](auto & x) { return x.logit != -INFINITY; })) {
            d = std::move(all);
            mask(d.size());
            n = kept();
        }
        const auto best =
            std::max_element(d.begin(), d.begin() + n, [](auto & x, auto & y) { return x.logit < y.logit; });
        const float top = best->logit;
        if (top == -INFINITY) throw std::runtime_error("the grammar allows no token");
        if (sp.temp <= 0) return best->id;
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += d[i].p = std::exp((d[i].logit - top) / sp.temp);
        double u = std::uniform_real_distribution<double>(0, s)(rng);
        for (size_t i = 0; i < n; ++i)
            if (d[i].p > 0 && (u -= d[i].p) < 0) return d[i].id;
        return best->id;
    }
};

struct Job {
    std::vector<int> prompt;
    SampleParams sp;
    int max_tokens = -1;
    std::unique_ptr<Grammar> grammar;
    bool reuse = true;
};

struct Stats {
    int prompt = 0, cached = 0, n = 0, steps = 0, accepted = 0, resampled = 0;
    double prompt_ms = 0, gen_ms = 0;
    const char * finish = "length";

    json usage() const {
        return {{"completion_tokens", n},
                {"prompt_tokens", prompt},
                {"total_tokens", prompt + n},
                {"prompt_tokens_details", {{"cached_tokens", cached}}}};
    }

    json timings() const {
        const int e = prompt - cached;
        return {{"cache_n", cached},
                {"prompt_n", e},
                {"prompt_ms", prompt_ms},
                {"prompt_per_token_ms", prompt_ms / std::max(1, e)},
                {"prompt_per_second", e / std::max(1e-3, prompt_ms) * 1e3},
                {"predicted_n", n},
                {"predicted_ms", gen_ms},
                {"predicted_per_token_ms", gen_ms / std::max(1, n)},
                {"predicted_per_second", n / std::max(1e-3, gen_ms) * 1e3},
                {"draft_n", steps * 31},
                {"draft_n_accepted", accepted},
                {"grammar_resampled", resampled}};
    }
};

// Runs one request. The generation stops when on_token() returns false (stop string) or when alive(), which
// is polled between steps, returns false.
static Stats generate(Job & j, const std::function<bool(int)> & on_token,
                      const std::function<bool()> & alive) {
    Turnstile::Hold hold(turnstile);
    Engine & e = *engine;
    Stats st;
    const int N = st.prompt = j.prompt.size();
    std::mt19937_64 rng(j.sp.seed ^ 0x5DEECE66Dull);
    auto t0 = Clock::now();
    if (N >= e.n_ctx())
        throw HttpError(400,
                        "the request (" + std::to_string(N) +
                            " tokens) exceeds the available context size (" + std::to_string(e.n_ctx()) +
                            " tokens)",
                        "exceed_context_size_error");
    const int limit = std::min(j.max_tokens < 0 ? 1 << 30 : j.max_tokens, e.n_ctx() - N - 96);
    std::vector<int> g;
    bool running = true;

    // the cache must describe the GPU state whatever happens, or later requests would reuse wrong positions
    struct Settle {
        Engine & e;
        std::vector<int> & g;
        int N;
        bool ok = false;

        ~Settle() {
            try {
                e.drain(&g);
                auto & t = cache->cur.toks;
                const int n = e.n_past();
                if (ok) {
                    t.resize(N);
                    t.insert(t.end(), g.begin(), g.begin() + std::min<size_t>(g.size(), std::max(0, n - N)));
                    cache->save_window();
                } else if ((int)t.size() > n)
                    t.resize(n);
            } catch (const std::exception & x) {
                fprintf(stderr, "cache reset: %s\n", x.what());
                cache->cur = {};
                try {
                    e.rewind(0);
                } catch (...) {
                }
            }
        }
    };

    if (!j.reuse) {
        cache->place(j.prompt);
        e.rewind(0);
        cache->trim(cache->cur, 0);
        cache->cur.toks.clear();
    } else if ((st.cached = cache->place(j.prompt)))
        e.history({j.prompt.begin(), j.prompt.begin() + st.cached});
    Settle settle{e, g, N};
    for (int at = st.cached; at < N;) {
        const int c = std::min(8192, N - at);
        const int t = e.prefill({j.prompt.begin() + at, j.prompt.begin() + at + c}, j.sp, N);
        at += c;
        cache->cur.toks.assign(j.prompt.begin(), j.prompt.begin() + at);
        if (at == N)
            g.push_back(t);
        else if (!alive()) {
            st.finish = "cancelled";
            return st;
        }
    }
    settle.ok = true;
    st.prompt_ms = ms_since(t0);
    auto t1 = Clock::now();
    size_t done = 0;
    if (limit <= 0) return st;
    // returns false when the generation is over
    auto take = [&]() -> bool {
        while (done < g.size()) {
            int t = g[done];
            if (j.grammar && !j.grammar->allows(t)) {  // redo this position under the grammar
                if (done) {
                    e.drain();
                    g.resize(done);
                    e.rewind(N + done - 1);
                    e.prefill({g.back()}, j.sp, N);
                }
                t = j.grammar->sample(e.last_logits(), j.sp, rng);
                e.set_next(t);
                g.resize(done);
                g.push_back(t);
                ++st.resampled;
                running = false;
            }
            ++done;
            ++st.n;
            if (llama_vocab_is_eog(vocab, t)) {
                st.finish = "stop";
                return false;
            }
            if (j.grammar) j.grammar->accept(t);
            if (!on_token(t)) {
                st.finish = "stop";
                return false;
            }
            if (st.n >= limit) return false;
        }
        return true;
    };
    running = false;
    bool more = take();
    if (more) cache->save_window();  // state at the end of the prompt; copied while decoding starts
    while (more) {
        if (!running) {
            e.submit();
            running = true;
        }
        e.submit();
        const int c = e.collect(g);
        ++st.steps;
        st.accepted += c - 1;
        more = take();
        st.gen_ms = ms_since(t1);
        if (more && !alive()) {
            st.finish = "cancelled";
            break;
        }
    }
    st.gen_ms = ms_since(t1);
    return st;
}

// ---- text side
// pieces are released once they are complete UTF-8 and cannot be the start of a stop string
struct Text {
    std::vector<std::string> stops;
    std::set<llama_token> special;
    std::vector<std::pair<std::string, int>> held;
    bool stopped = false;

    static size_t utf8_cut(const std::string & s) {
        for (size_t i = 1; i <= std::min<size_t>(4, s.size()); ++i) {
            const uint8_t c = s[s.size() - i];
            if ((c & 0xC0) == 0x80) continue;
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > i ? s.size() - i : s.size();
        }
        return s.size();
    }

    // feeds one token; returns what can be shown now
    common_chat_input push(int t) {
        held.push_back({common_token_to_piece(vocab, t, special.count(t) > 0), t});
        return flush(false);
    }

    common_chat_input flush(bool end) {
        std::string s;
        for (auto & h : held) s += h.first;
        size_t show = end ? s.size() : utf8_cut(s);
        for (auto & w : stops) {
            const size_t p = s.find(w);
            if (p != std::string::npos) {
                stopped = true;
                show = std::min(show, p);
            }
        }
        if (!stopped && !end)
            for (auto & w : stops)
                for (size_t k = std::min(w.size() - 1, s.size()); k > 0; --k)
                    if (!s.compare(s.size() - k, k, w, 0, k)) {
                        show = std::min(show, s.size() - k);
                        break;
                    }
        common_chat_input out;
        size_t at = 0, i = 0;
        for (; i < held.size() && at + held[i].first.size() <= show; ++i) {
            out.append(held[i].first, held[i].second);
            at += held[i].first.size();
        }
        if (stopped) {
            if (i < held.size() && at < show)
                out.append(held[i].first.substr(0, show - at), LLAMA_TOKEN_NULL);
            held.clear();
        } else
            held.erase(held.begin(), held.begin() + i);
        return out;
    }
};

template <class T>
static T val(const json & b, const char * k, T d) {
    auto it = b.find(k);
    if (it == b.end() || it->is_null()) return d;
    try {
        return it->get<T>();
    } catch (...) {
        throw HttpError(400, std::string("wrong type for '") + k + "'");
    }
}

static std::string random_id(const char * pre) {
    static const char c[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    static thread_local std::mt19937_64 r(std::random_device{}());
    std::string s = pre;
    for (int i = 0; i < 32; ++i) s += c[r() % 62];
    return s;
}

static void common_params_from(const json & b, Job & j, Text & tx) {
    j.sp = args.sp;
    j.sp.temp = val(b, "temperature", j.sp.temp);
    j.sp.top_p = val(b, "top_p", j.sp.top_p);
    j.sp.min_p = val(b, "min_p", j.sp.min_p);
    j.sp.top_k = val(b, "top_k", j.sp.top_k);
    const int64_t seed = val<int64_t>(b, "seed", -1);
    j.sp.seed = seed < 0 ? (uint64_t)std::random_device{}() << 32 | std::random_device{}() : (uint64_t)seed;
    j.max_tokens = val(b, "max_completion_tokens", val(b, "max_tokens", val(b, "n_predict", -1)));
    j.reuse = val(b, "cache_prompt", true);
    if (val(b, "n", 1) != 1) throw HttpError(400, "only n = 1 is supported");
    if (val(b, "logprobs", json(false)) != json(false)) throw HttpError(400, "logprobs are not supported");
    for (const char * k : {"frequency_penalty", "presence_penalty"})
        if (val(b, k, 0.0) != 0) throw HttpError(400, std::string(k) + " is not supported");
    if (val(b, "repeat_penalty", 1.0) != 1) throw HttpError(400, "repeat_penalty is not supported");
    if (b.contains("logit_bias") && !b["logit_bias"].empty())
        throw HttpError(400, "logit_bias is not supported");
    if (b.contains("stop") && !b["stop"].is_null()) {
        if (b["stop"].is_string())
            tx.stops = {b["stop"].get<std::string>()};
        else
            tx.stops = val(b, "stop", std::vector<std::string>{});
        tx.stops.erase(std::remove(tx.stops.begin(), tx.stops.end(), std::string()), tx.stops.end());
    }
}

// response_format or json_schema -> schema or null
static json schema_of(const json & b) {
    json s = val(b, "json_schema", json());
    if (b.contains("response_format") && b["response_format"].is_object()) {
        const json & f = b["response_format"];
        const std::string t = val(f, "type", std::string());
        if (t == "json_object")
            s = val(f, "schema", json::object());
        else if (t == "json_schema")
            s = f.contains("json_schema") ? val(f["json_schema"], "schema", json::object())
                                          : val(f, "schema", json::object());
        else if (!t.empty() && t != "text")
            throw HttpError(400, "unknown response_format type '" + t + "'");
    }
    if (s.is_object() && s.empty()) s["type"] = "object";
    return s;
}

static json delta_json(const common_chat_msg_diff & d) {
    json o = json::object();
    if (!d.reasoning_content_delta.empty()) o["reasoning_content"] = d.reasoning_content_delta;
    if (!d.content_delta.empty()) o["content"] = d.content_delta;
    if (d.tool_call_index != std::string::npos) {
        json t = {{"index", d.tool_call_index}};
        if (!d.tool_call_delta.id.empty()) {
            t["id"] = d.tool_call_delta.id;
            t["type"] = "function";
        }
        json f = json::object();
        if (!d.tool_call_delta.name.empty()) f["name"] = d.tool_call_delta.name;
        if (!d.tool_call_delta.name.empty() || !d.tool_call_delta.arguments.empty())
            f["arguments"] = d.tool_call_delta.arguments;
        t["function"] = f;
        o["tool_calls"] = json::array({t});
    }
    return o;
}

static void send(httplib::Response & r, int code, const json & b) {
    r.status = code;
    r.set_content(b.dump(-1, ' ', false, json::error_handler_t::replace), "application/json; charset=utf-8");
}

static void fail(httplib::Response & r, int code, const std::string & m, const std::string & type) {
    send(r, code, {{"error", {{"code", code}, {"message", m}, {"type", type}}}});
}

static void log_line(const char * what, const Stats & s) {
    fprintf(
        stderr,
        "%s: prompt %d (%d cached) %.0f ms, %.0f t/s | %d tokens %.0f ms, %.1f t/s, %.2f per step | %s%s\n",
        what, s.prompt, s.cached, s.prompt_ms, (s.prompt - s.cached) / std::max(1e-3, s.prompt_ms) * 1e3, s.n,
        s.gen_ms, s.n / std::max(1e-3, s.gen_ms) * 1e3, (double)s.n / std::max(1, s.steps), s.finish,
        s.resampled ? (", " + std::to_string(s.resampled) + " resampled by grammar").c_str() : "");
}

struct Request {
    Job job;
    Text text;
    common_chat_session session;
    bool chat = false, usage = false;
    std::string id, model;
};

// Shared by chat and plain completions. When streaming, emit() receives finished JSON chunks.
static json run(Request & q, const std::function<bool(const json &)> & emit,
                const std::function<bool()> & alive) {
    const std::time_t t = std::time(nullptr);
    common_chat_msg msg;
    msg.role = "assistant";
    std::vector<std::string> ids;
    std::string plain;
    bool ok = true;
    double parse_ms = 0;
    auto last = Clock::now();
    common_chat_input wait;
    auto chunk = [&](json choice) {
        return json{{"choices", json::array({std::move(choice)})},
                    {"created", t},
                    {"id", q.id},
                    {"model", q.model},
                    {"object", q.chat ? "chat.completion.chunk" : "text_completion"}};
    };
    // the parser rereads the whole message each time, so long answers are parsed less often to stay ahead of
    // the GPU
    auto show = [&](common_chat_input in, bool end) {
        wait.append(in);
        if (!end && (!emit || wait.empty() || ms_since(last) < 3 * parse_ms)) return;
        auto a = Clock::now();
        if (q.chat) {
            common_chat_msg now = end ? q.session.finish(wait) : q.session.feed(wait);
            now.set_tool_call_ids(ids, [] { return random_id("call_"); });
            if (emit)
                for (auto & d : common_chat_msg_diff::compute_diffs(msg, now))
                    ok = ok &&
                         emit(chunk({{"finish_reason", nullptr}, {"index", 0}, {"delta", delta_json(d)}}));
            msg = now;
        } else {
            plain += wait.text;
            if (emit && !wait.empty())
                ok = ok && emit(chunk({{"finish_reason", nullptr}, {"index", 0}, {"text", wait.text}}));
        }
        wait = {};
        last = Clock::now();
        parse_ms = ms_since(a);
    };
    if (emit && q.chat)
        emit(chunk({{"finish_reason", nullptr},
                    {"index", 0},
                    {"delta", {{"role", "assistant"}, {"content", nullptr}}}}));
    Stats s = generate(
        q.job,
        [&](int tok) {
            show(q.text.push(tok), false);
            return !q.text.stopped;
        },
        [&] { return ok && alive(); });
    show(q.text.stopped ? common_chat_input() : q.text.flush(true), true);
    log_line(q.chat ? "chat" : "completion", s);
    std::string fin = s.finish;
    if (fin == "stop" && !msg.tool_calls.empty()) fin = "tool_calls";
    if (fin == "cancelled") fin = "stop";
    if (emit) {
        json e = chunk({{"finish_reason", fin}, {"index", 0}});
        if (q.chat)
            e["choices"][0]["delta"] = json::object();
        else
            e["choices"][0]["text"] = "";
        if (q.usage) {
            emit(e);
            e["choices"] = json::array();
            e["usage"] = s.usage();
        }
        e["timings"] = s.timings();
        emit(e);
        return {};
    }
    json c = {{"finish_reason", fin}, {"index", 0}};
    if (q.chat)
        c["message"] = json::parse(msg.to_json_oaicompat().dump());
    else
        c["text"] = plain;
    return {{"choices", json::array({c})},
            {"created", t},
            {"model", q.model},
            {"object", q.chat ? "chat.completion" : "text_completion"},
            {"usage", s.usage()},
            {"id", q.id},
            {"timings", s.timings()}};
}

static std::shared_ptr<Request> parse_chat(const json & b) {
    auto q = std::make_shared<Request>();
    q->chat = true;
    common_params_from(b, q->job, q->text);
    if (!b.contains("messages") || !b["messages"].is_array())
        throw HttpError(400, "'messages' must be an array");
    for (auto & m : b["messages"])
        if (m.contains("content") && m["content"].is_array())
            for (auto & p : m["content"])
                if (val(p, "type", std::string()) != "text")
                    throw HttpError(400, "this engine only accepts text input, got a content part of type '" +
                                             val(p, "type", std::string()) + "'");
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(b["messages"].dump()));
    if (b.contains("tools") && !b["tools"].is_null())
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(b["tools"].dump()));
    in.tool_choice = common_chat_tool_choice_parse_oaicompat(
        common_json::parse(val(b, "tool_choice", json("auto")).dump()), in.tools);
    const json schema = schema_of(b);
    if (!schema.is_null()) {
        if (!in.tools.empty() && !in.tool_choice.is_none())
            throw HttpError(400, "response_format cannot be combined with tools");
        in.json_schema = schema.dump();
    }
    in.parallel_tool_calls = val(b, "parallel_tool_calls", true);
    in.reasoning_format = b.contains("reasoning_format")
                              ? common_reasoning_format_from_name(b["reasoning_format"].get<std::string>())
                              : COMMON_REASONING_FORMAT_DEEPSEEK;
    in.add_generation_prompt = val(b, "add_generation_prompt", true);
    if (!in.messages.empty() && in.messages.back().role == "assistant" &&
        in.messages.back().tool_calls.empty()) {
        in.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        in.add_generation_prompt = false;
    }
    const json kw = val(b, "chat_template_kwargs", json::object());
    for (auto & i : kw.items()) in.chat_template_kwargs[i.key()] = i.value().dump();
    if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean())
        in.enable_thinking = kw["enable_thinking"];
    const std::string eff = val(b, "reasoning_effort", std::string());
    if (eff == "none" || eff == "off")
        in.enable_thinking = false;
    else if (!eff.empty())
        in.chat_template_kwargs["reasoning_effort"] = json(eff).dump();
    q->session = common_chat_session(tmpls.get(), vocab, in);
    common_params_sampling sm;
    q->session.apply_sampling(sm);
    q->text.special = sm.preserved_tokens;
    for (auto & s : q->session.additional_stops()) q->text.stops.push_back(s);
    if (!q->session.grammar().empty()) q->job.grammar = std::make_unique<Grammar>(q->session);
    if (llama_vocab_get_add_bos(vocab)) q->job.prompt.push_back(llama_vocab_bos(vocab));
    for (auto & p : q->session.prompt().parts) {
        auto t = common_tokenize(vocab, p.text, false, !p.is_input());
        q->job.prompt.insert(q->job.prompt.end(), t.begin(), t.end());
    }
    return q;
}

static std::shared_ptr<Request> parse_completion(const json & b) {
    auto q = std::make_shared<Request>();
    common_params_from(b, q->job, q->text);
    if (!b.contains("prompt")) throw HttpError(400, "'prompt' is required");
    const json & p = b["prompt"];
    if (p.is_string())
        q->job.prompt = common_tokenize(vocab, p.get<std::string>(), true, true);
    else if (p.is_array() && !p.empty() && p[0].is_number_integer())
        q->job.prompt = p.get<std::vector<int>>();
    else
        throw HttpError(400, "'prompt' must be a string or an array of token ids");
    for (int t : q->job.prompt)
        if (t < 0 || t >= llama_vocab_n_tokens(vocab)) throw HttpError(400, "token id out of range");
    const json s = schema_of(b);
    std::string g = val(b, "grammar", std::string());
    if (!s.is_null()) g = json_schema_to_grammar(common_json::parse(s.dump()));
    if (!g.empty()) q->job.grammar = std::make_unique<Grammar>(g);
    return q;
}

static void handle(const httplib::Request & r, httplib::Response & res,
                   std::shared_ptr<Request> (*parse)(const json &)) {
    try {
        json b;
        try {
            b = json::parse(r.body);
        } catch (const std::exception & e) {
            throw HttpError(400, std::string("invalid JSON: ") + e.what());
        }
        auto q = parse(b);
        if (q->job.prompt.empty()) throw HttpError(400, "empty prompt");
        q->id = random_id(q->chat ? "chatcmpl-" : "cmpl-");
        q->model = val(b, "model", args.alias);
        if (!val(b, "stream", false)) {
            send(res, 200, run(*q, nullptr, [&] { return !r.is_connection_closed(); }));
            return;
        }
        if ((int)q->job.prompt.size() >= engine->n_ctx())
            throw HttpError(400, "the request exceeds the available context size",
                            "exceed_context_size_error");
        q->usage = b.contains("stream_options") && b["stream_options"].is_object() &&
                   val(b["stream_options"], "include_usage", false);
        res.set_chunked_content_provider("text/event-stream", [q](size_t, httplib::DataSink & sink) {
            auto put = [&](const std::string & s) {
                const std::string m = "data: " + s + "\n\n";
                return sink.write(m.data(), m.size());
            };
            try {
                run(
                    *q,
                    [&](const json & j) {
                        return put(j.dump(-1, ' ', false, json::error_handler_t::replace));
                    },
                    [&] { return sink.is_writable(); });
                put("[DONE]");
            } catch (const std::exception & e) {
                fprintf(stderr, "request failed: %s\n", e.what());
                put(json{{"error", {{"code", 500}, {"message", e.what()}, {"type", "server_error"}}}}.dump());
            }
            sink.done();
            return true;
        });
    } catch (const HttpError & e) {
        fail(res, e.code, e.what(), e.type);
    } catch (const std::invalid_argument & e) {
        fail(res, 400, e.what(), "invalid_request_error");
    } catch (const common_json_error & e) {
        fail(res, 400, e.what(), "invalid_request_error");
    } catch (const std::exception & e) {
        fprintf(stderr, "request failed: %s\n", e.what());
        fail(res, 500, e.what(), "server_error");
    }
}

// ---- API keys
// "Authorization: Bearer <key>" or "x-api-key: <key>", checked before the body is read
static void read_keys(const std::string & path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    for (std::string l; std::getline(f, l);) {
        while (!l.empty() && isspace((unsigned char)l.back())) l.pop_back();
        if (!l.empty() && l[0] != '#') args.keys.push_back(l);
    }
    if (args.keys.empty()) throw std::runtime_error("no keys in " + path);
}

static bool authorized(const httplib::Request & r) {
    if (args.keys.empty()) return true;
    std::string k = r.get_header_value("Authorization");
    if (k.compare(0, 7, "Bearer ") == 0)
        k = k.substr(7);
    else
        k = r.get_header_value("x-api-key");
    // compared in constant time
    bool ok = false;
    for (auto & x : args.keys) {
        unsigned d = x.size() != k.size();
        for (size_t i = 0; i < x.size(); ++i)
            d |= (unsigned char)x[i] ^ (unsigned char)(i < k.size() ? k[i] : 0);
        ok |= d == 0;
    }
    return ok;
}

static std::vector<std::unique_ptr<httplib::Server>> servers;

static void on_signal(int) {
    for (auto & s : servers) s->stop();
}

int main(int n, char ** v) {
    auto usage = [&] {
        fprintf(
            stderr,
            "usage: %s -m target.gguf -md drafter.gguf [-c ctx] [--host h[,h2...]] [--port p] [--alias name] "
            "[--api-key-file f] [--cache-ram MiB] [--temp t] [--top-p p] [--top-k k] [--min-p p]\n",
            v[0]);
        exit(2);
    };
    std::string key_file;
    for (int i = 1; i < n; ++i) {
        const std::string a = v[i];
        if (i + 1 >= n) usage();
        const std::string x = v[++i];
        try {
            if (a == "-m")
                args.model = x;
            else if (a == "-md")
                args.draft = x;
            else if (a == "-c")
                args.ctx = std::stoi(x);
            else if (a == "--host")
                args.host = x;
            else if (a == "--port")
                args.port = std::stoi(x);
            else if (a == "--alias")
                args.alias = x;
            else if (a == "--api-key-file")
                key_file = x;
            else if (a == "--cache-ram")
                args.cache_mib = std::stoul(x);
            else if (a == "--temp")
                args.sp.temp = std::stof(x);
            else if (a == "--top-p")
                args.sp.top_p = std::stof(x);
            else if (a == "--top-k")
                args.sp.top_k = std::stoi(x);
            else if (a == "--min-p")
                args.sp.min_p = std::stof(x);
            else
                usage();
        } catch (const std::exception &) {
            usage();
        }
    }
    if (args.model.empty() || args.draft.empty()) usage();
    try {
        if (!key_file.empty()) read_keys(key_file);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    {
        std::stringstream hs(args.host);
        for (std::string h; std::getline(hs, h, ',');) {
            auto s = std::make_unique<httplib::Server>();
            // FREEBIND lets the server start at boot before the network address exists. REUSEPORT is left out
            // so that a second server on the same port fails.
            s->set_socket_options([](socket_t k) {
                const int on = 1;
                setsockopt(k, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
                setsockopt(k, IPPROTO_IP, IP_FREEBIND, &on, sizeof on);
            });
            if (!s->bind_to_port(h, args.port)) {
                fprintf(stderr, "error: cannot listen on %s:%d\n", h.c_str(), args.port);
                return 1;
            }
            servers.push_back(std::move(s));
        }
        if (servers.empty()) usage();
    }
    try {
        auto t = Clock::now();
        llama_log_set(
            [](ggml_log_level l, const char * s, void *) {
                if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
            },
            nullptr);
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        vmodel = llama_model_load_from_file(args.model.c_str(), mp);
        if (!vmodel) throw std::runtime_error("cannot read " + args.model);
        vocab = llama_model_get_vocab(vmodel);
        tmpls = common_chat_templates_init(vmodel, "");
        engine = std::make_unique<Engine>(args.model, args.draft, args.ctx);
        cache = std::make_unique<PromptCache>(*engine, args.cache_mib << 20);
        fprintf(stderr, "loaded in %.1f s, %.2f GB of GPU memory, context %d\n", ms_since(t) / 1e3,
                engine->vram() / 1e9, engine->n_ctx());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    for (auto & sp : servers) {
        httplib::Server & s = *sp;
        s.set_pre_routing_handler([](const httplib::Request & r, httplib::Response & w) {
            if (r.path == "/health" || authorized(r)) return httplib::Server::HandlerResponse::Unhandled;
            fail(w, 401, "invalid or missing API key", "authentication_error");
            return httplib::Server::HandlerResponse::Handled;
        });
        s.set_logger([](const httplib::Request & r, const httplib::Response & w) {
            if (w.status >= 400)
                fprintf(stderr, "refused: %s %s %s -> %d %s\n", r.remote_addr.c_str(), r.method.c_str(),
                        r.path.substr(0, 80).c_str(), w.status, w.body.substr(0, 200).c_str());
        });
        s.new_task_queue = [] { return new httplib::ThreadPool(16); };
        s.set_payload_max_length(256u << 20);
        s.Get("/health",
              [](const httplib::Request &, httplib::Response & r) { send(r, 200, {{"status", "ok"}}); });
        auto models = [](const httplib::Request &, httplib::Response & r) {
            send(r, 200,
                 {{"object", "list"},
                  {"data", json::array({{{"id", args.alias},
                                         {"object", "model"},
                                         {"created", std::time(nullptr)},
                                         {"owned_by", "local"},
                                         {"meta",
                                          {{"n_ctx", engine->n_ctx()},
                                           {"n_vocab", llama_vocab_n_tokens(vocab)}}}}})}});
        };
        s.Get("/v1/models", models);
        s.Get("/models", models);
        for (const char * p : {"/v1/chat/completions", "/chat/completions"})
            s.Post(p, [](const httplib::Request & r, httplib::Response & w) { handle(r, w, parse_chat); });
        for (const char * p : {"/v1/completions", "/completions"})
            s.Post(p,
                   [](const httplib::Request & r, httplib::Response & w) { handle(r, w, parse_completion); });
    }
    fprintf(stderr, "listening on %s, port %d, %s\n", args.host.c_str(), args.port,
            args.keys.empty() ? "no API key" : "API key required");
    std::vector<std::thread> th;
    for (auto & s : servers)
        th.emplace_back([&s] {
            s->listen_after_bind();
            on_signal(0);
        });
    for (auto & t : th) t.join();
    return 0;
}
