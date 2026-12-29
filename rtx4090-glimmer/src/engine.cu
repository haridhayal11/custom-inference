#include "engine.h"
#include "gguf.h"
#include "draft.cuh"
#include <sched.h>
#include <time.h>
#include <cstdio>
#include <algorithm>
#include <chrono>

#define CK(x)                                                                                                \
    do {                                                                                                     \
        cudaError_t e_ = (x);                                                                                \
        if (e_)                                                                                              \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " +          \
                                     cudaGetErrorString(e_));                                                \
    } while (0)

struct Mat {
    MMShape sh{};
    uint8_t * w = nullptr;
};

struct Engine::Impl {
    cudaStream_t s;
    size_t used = 0;
    int ctx;
    std::vector<void *> allocs;
    // target
    ggml_q4k * emb;
    Mat lm;
    float * out_norm;

    struct Layer {
        Mat qkvg, o, gu, down;
        float *n1, *p1, *n2, *p2, *qn, *kn;
        half * kv;
        bool swa;
        int cap;
    } T[L];

    // drafter
    struct MatF {
        MMShape sh{};
        half * w = nullptr;
    };

    struct DLayer {
        Mat qkv, o, gu, down;
        MatF ca, cf;
        float *ba, *bf_, *n1, *n2, *qn, *kn;
        half * kv;
    } dl[DL];

    Mat fc, kvx;
    MatF sel;
    float *enc_norm, *dnorm;
    uint16_t *prev, *next;
    float ** dkn;
    half ** dkv;
    half ** tkv;
    int * tcap;
    float *dyn, *z, *dres, *lat, *prob, *gate;
    half * F;
    Cand * dtop;
    DraftParams dp;

    struct Rec {
        int n, req, count, tok[NODES];
        int64_t seed;
        Cand top[BLK * TOPC];
        float lat[BLK * TOPC * TOPC];
    } * rec = nullptr;

    FILE *rec_f = nullptr, *rec_p = nullptr;
    int req = 0;
    StepOut * ring = nullptr;
    int submitted = 0, collected = 0, hw = 0;
    SampleParams sp;
    // work
    State * st;
    State hst{};
    Cand * top;
    TopkWork * tw;
    int * hist;
    unsigned long long * look;
    uint8_t *Y, *YF;
    float *o1, *res, *taps;
    uint8_t * part;
    half * Q;
    float * lo;

    template <class X>
    X * alloc(size_t n) {
        void * p;
        CK(cudaMalloc(&p, n * sizeof(X)));
        used += n * sizeof(X);
        allocs.push_back(p);
        return (X *)p;
    }

    // caches must start finite: a masked key has weight 0, but 0*NaN would still poison the sum
    half * kv_alloc(size_t n) {
        half * p = alloc<half>(n);
        CK(cudaMemset(p, 0, n * 2));
        return p;
    }

    uint8_t * stage = nullptr;
    size_t stage_n = 0;

    float * f32(const GGUF & g, const std::string & n) {
        auto & t = g.get(n, GT_F32);
        size_t c = 1;
        for (auto e : t.ne) c *= e;
        float * p = alloc<float>(c);
        CK(cudaMemcpy(p, t.data, c * 4, cudaMemcpyHostToDevice));
        return p;
    }

    // Concatenates matrices with the same input width along the rows. rb (rows per block) and nctas come from
    // sweeps with cold caches.
    Mat mat(const GGUF & g, const std::vector<std::string> & names, int rb, int nctas) {
        Mat m;
        int tiles = 0, nsb = 0;
        for (auto & n : names) {
            auto & t = g.get(n, GT_Q4_K);
            nsb = t.ne[0] / 256;
            tiles += (t.ne[1] + 127) / 128 * (128 / rb);
        }
        m.sh = {tiles, nsb, nctas, rb};
        m.w = alloc<uint8_t>((size_t)tiles * nsb * (rb / 16) * WARP_BYTES);
        int at = 0;
        for (auto & n : names) {
            auto & t = g.get(n, GT_Q4_K);
            if ((int)(t.ne[0] / 256) != nsb) throw std::runtime_error("shape mismatch " + n);
            const int rows = t.ne[1];
            const int step = 128 * std::max<int>(1, (int)(stage_n / ((size_t)nsb * 144 * 128)));
            for (int r = 0; r < rows; r += step) {
                const int c = std::min(step, rows - r);
                CK(cudaMemcpy(stage, t.data + (size_t)r * nsb * 144, (size_t)c * nsb * 144,
                              cudaMemcpyHostToDevice));
                q4k_repack<<<dim3(nsb, (c + 127) / 128 * (128 / rb)), rb * 2, 0, s>>>(
                    (const ggml_q4k *)stage, m.w, c, nsb, at + r / rb, rb);
                CK(cudaStreamSynchronize(s));
            }
            at += (rows + 127) / 128 * (128 / rb);
        }
        return m;
    }

    // the split over blocks depends on the batch width (register pressure), the stored layout does not
    static MMShape shape(const Mat & m, int ncg) {
        MMShape r = m.sh;
        if (ncg >= 8) r.nctas = r.rb == 64 ? 256 : 128;
        return r;
    }

    void mm(const Mat & m, int ncg, const uint8_t * y, float * o) {
        const MMShape r = shape(m, ncg);
        const int c = r.nctas, t = r.rb * 2;
        switch (ncg) {
        case 1: mm_kernel<1><<<c, t, 0, s>>>(m.w, y, o, r); break;
        case 2: mm_kernel<2><<<c, t, 0, s>>>(m.w, y, o, r); break;
        case 4: mm_kernel<4><<<c, t, 0, s>>>(m.w, y, o, r); break;
        case 8: mm_kernel<8><<<c, t, 0, s>>>(m.w, y, o, r); break;
        case WIDE: mm_wide<WIDE><<<c, t, 0, s>>>(m.w, y, o, r); break;
        default: throw std::runtime_error("bad ncg");
        }
    }

    // Extra blocks (or grid rows) of a small kernel fetch unit u0 of every block of the next matmul. Prompt
    // batches do not gain from it.
    Pull pull(const Mat & m, int ncg, int blocks, int u0 = 0) const {
        const int on = ncg <= NODES / 8;
        return {m.w, shape(m, ncg), m.sh.rb * 144, u0, on, on * blocks};
    }

    void load_target(const std::string & path) {
        GGUF g(path);
        stage_n = 256u << 20;
        CK(cudaMalloc(&stage, stage_n));
        auto & e = g.get("token_embd.weight", GT_Q4_K);
        if (e.ne[0] != D || e.ne[1] != V)
            throw std::runtime_error("this engine only runs Muse Glimmer 1.5 30B");
        emb = (ggml_q4k *)alloc<uint8_t>((size_t)V * DSB * 144);
        CK(cudaMemcpy(emb, e.data, (size_t)V * DSB * 144, cudaMemcpyHostToDevice));
        lm = mat(g, {"output.weight"}, 128, 256);
        out_norm = f32(g, "output_norm.weight");
        auto & pat = g.arr.at("muse-glimmer.attention.sliding_window_pattern");
        for (int i = 0; i < L; ++i) {
            auto b = "blk." + std::to_string(i) + ".";
            Layer & l = T[i];
            l.qkvg = mat(
                g, {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "attn_gate.weight"},
                128, 204);
            l.o = mat(g, {b + "attn_output.weight"}, 64, 416);
            l.gu = mat(g, {b + "ffn_gate.weight", b + "ffn_up.weight"}, 128, 256);
            l.down = mat(g, {b + "ffn_down.weight"}, 64, 416);
            l.n1 = f32(g, b + "attn_norm.weight");
            l.p1 = f32(g, b + "post_attention_norm.weight");
            l.n2 = f32(g, b + "ffn_norm.weight");
            l.p2 = f32(g, b + "post_ffw_norm.weight");
            l.qn = f32(g, b + "attn_q_norm.weight");
            l.kn = f32(g, b + "attn_k_norm.weight");
            l.swa = pat.at(i) != 0;
            l.cap = l.swa ? RING : ctx;
            l.kv = kv_alloc((size_t)KVH * (l.cap / 16) * (KVT / 2));
        }
        CK(cudaFree(stage));
        stage = nullptr;
    }

    uint8_t * upload(const GTensor & t, size_t n) {
        uint8_t * p = alloc<uint8_t>(n);
        CK(cudaMemcpy(p, t.data, n, cudaMemcpyHostToDevice));
        return p;
    }

    MatF matf(const GGUF & g, const std::string & n) {
        auto & t = g.get(n, GT_BF16);
        const int K = t.ne[0], rows = t.ne[1];
        if (K % 256 || rows % 16) throw std::runtime_error("shape " + n);
        MatF m;
        m.sh = {rows / 16, K / 256, std::min(512, rows / 16 * (K / 256) / 2), 16};
        m.w = alloc<half>((size_t)rows * K);
        void * tmp;
        CK(cudaMalloc(&tmp, (size_t)rows * K * 2));
        CK(cudaMemcpy(tmp, t.data, (size_t)rows * K * 2, cudaMemcpyHostToDevice));
        f16_repack<<<dim3(K / 256, rows / 16), 256, 0, s>>>((const uint16_t *)tmp, m.w, rows, K);
        CK(cudaStreamSynchronize(s));
        CK(cudaFree(tmp));
        return m;
    }

    void mmf(const MatF & m, float * o) { mm_f16<2><<<(m.sh.nctas + 3) / 4, 128, 0, s>>>(m.w, F, o, m.sh); }

    template <class X>
    X * dev(const std::vector<X> & v) {
        X * p = alloc<X>(v.size());
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice));
        return p;
    }

    void load_draft(const std::string & path) {
        GGUF g(path);
        stage_n = 256u << 20;
        CK(cudaMalloc(&stage, stage_n));
        std::vector<std::string> kvn;
        std::vector<float *> kn;
        std::vector<half *> kv, tk;
        std::vector<int> tc;
        if (g.num.at("dflash.block_size") != BLK || g.num.at("dflash.selector_top_k") != TOPC ||
            g.num.at("dflash.block_count") != DL ||
            g.arr.at("dflash.target_layers") != std::vector<double>{2, 14, 26, 38, 50})
            throw std::runtime_error("unsupported drafter");
        for (int i = 0; i < DL; ++i) {
            auto b = "blk." + std::to_string(i) + ".";
            DLayer & l = dl[i];
            l.qkv = mat(g, {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}, 128, 144);
            l.o = mat(g, {b + "attn_output.weight"}, 64, 416);
            l.gu = mat(g, {b + "ffn_gate.weight", b + "ffn_up.weight"}, 128, 256);
            l.down = mat(g, {b + "ffn_down.weight"}, 64, 416);
            l.ca = matf(g, b + "attn_conv_proj.weight");
            l.cf = matf(g, b + "ffn_conv_proj.weight");
            l.ba = f32(g, b + "attn_conv_base");
            l.bf_ = f32(g, b + "ffn_conv_base");
            l.n1 = f32(g, b + "attn_norm.weight");
            l.n2 = f32(g, b + "ffn_norm.weight");
            l.qn = f32(g, b + "attn_q_norm.weight");
            l.kn = f32(g, b + "attn_k_norm.weight");
            l.kv = kv_alloc((size_t)DKVH * (RING / 16) * (KVT / 2));
            kn.push_back(l.kn);
            kv.push_back(l.kv);
            kvn.push_back(b + "attn_k.weight");
            kvn.push_back(b + "attn_v.weight");
        }
        kvx = mat(g, kvn, 128, 240);
        fc = mat(g, {"fc.weight"}, 128, 208);
        enc_norm = f32(g, "enc.output_norm.weight");
        dnorm = f32(g, "output_norm.weight");
        sel = matf(g, "selector_hidden.weight");
        prev = (uint16_t *)upload(g.get("selector_predecessor.weight", GT_BF16), (size_t)V * RANK * 2);
        next = (uint16_t *)upload(g.get("selector_successor.weight", GT_BF16), (size_t)V * RANK * 2);
        for (auto & l : T) {
            tk.push_back(l.kv);
            tc.push_back(l.cap);
        }
        dkn = dev(kn);
        dkv = dev(kv);
        tkv = dev(tk);
        tcap = dev(tc);
        CK(cudaFree(stage));
        stage = nullptr;
        dyn = alloc<float>((size_t)16 * BLK * CONV);
        z = alloc<float>(BLK * D);
        dres = alloc<float>(BLK * D);
        lat = alloc<float>(BLK * TOPC * TOPC);
        prob = alloc<float>(BLK * TOPC * TOPC);
        gate = alloc<float>((size_t)32 * BLK * RANK);
        F = alloc<half>(BLK * D);
        dtop = alloc<Cand>(BLK * TOPC);
        CK(cudaHostAlloc((void **)&ring, 64 * sizeof(StepOut), cudaHostAllocDefault));
        memset(ring, 0xff, 64 * sizeof(StepOut));
        if ((size_t)mm_slots(fc.sh) * MAXN * fc.sh.ntiles * fc.sh.rb > (size_t)2 * FF * MAXN * 2 ||
            (size_t)mm_slots(kvx.sh) * MAXN * kvx.sh.ntiles * kvx.sh.rb > (size_t)2 * FF * MAXN * 2 ||
            mm_slots(dl[0].ca.sh) > 16 || mm_slots(sel.sh) > 32)
            throw std::runtime_error("draft work buffer too small");
    }

    void inject(int ncg, int from_path) {
        const int N = ncg * 8;
        k_feat<<<dim3(NTAP * DSB, N), 256, 32, s>>>(st, taps, Y, ncg, from_path);
        mm(fc, ncg, Y, o1);
        k_fcnorm<<<N, DSB * 32, 128, s>>>(o1, shape(fc, ncg), enc_norm, Y, ncg);
        mm(kvx, ncg, Y, o1);
        k_inject<<<dim3(N, DL, DKVH), 64, 0, s>>>(st, o1, shape(kvx, ncg), dkn, dkv, ncg, from_path);
    }

    void draft(int n_hi) {
        k_dembed<<<BLK, DSB * 32, 128, s>>>(st, emb, dres, dl[0].n1, z, F);
        for (int i = 0; i < DL; ++i) {
            DLayer & l = dl[i];
            const Conv ca{dyn, l.ba, l.ca.sh}, cf{dyn, l.bf_, l.cf.sh};
            mmf(l.ca, dyn);
            k_conv_in<<<dim3(DSB, BLK), 256, 0, s>>>(z, ca, Y);
            mm(l.qkv, 2, Y, o1);
            k_qkv<<<dim3(BLK, DKVH), 6 * 32, 0, s>>>(
                st, o1, l.qn, l.kn, Q, l.kv,
                QKVArgs{l.qkv.sh, 2, H / DKVH, DKVH, 0, H * HD, H * HD + DKVH * HD, RING, 1, M_BLOCK, 1},
                Pull{});
            const int splits = n_hi > 700 ? 16 : 8;
            k_attn<<<dim3(splits, DKVH), 128, 0, s>>>(
                st, Q, l.kv, part, AttnArgs{2, H / DKVH, DKVH, RING, 1, M_BLOCK, splits, 4}, Pull{});
            k_attn_out<<<dim3(H * HD / 256, BLK), 256, 32, s>>>(part, splits, H / DKVH, nullptr, l.qkv.sh, -1,
                                                                YF, 2, Pull{});
            mm(l.o, 2, YF, o1);
            k_dres<<<BLK, DSB * 32, 128, s>>>(o1, l.o.sh, ca, dres, l.n2, z, F, nullptr);
            mmf(l.cf, dyn);
            k_conv_in<<<dim3(DSB, BLK), 256, 0, s>>>(z, cf, Y);
            mm(l.gu, 2, Y, o1);
            k_glu<<<dim3(FF / 256, BLK), 256, 32, s>>>(o1, l.gu.sh, YF, 2, Pull{});
            mm(l.down, 2, YF, o1);
            k_dres<<<BLK, DSB * 32, 128, s>>>(o1, l.down.sh, cf, dres, i == DL - 1 ? dnorm : dl[i + 1].n1, z,
                                              F, i == DL - 1 ? Y : nullptr);
        }
        mm(lm, 2, Y, lo);
        mmf(sel, gate);
        k_topk<<<dim3(TK_PARTS, BLK), 512, 512 * 8 + 16, s>>>(lo, lm.sh, 2, TOPC, dtop, TOPC, tw);
        k_lattice<<<BLK - 1, 256, RANK * 4, s>>>(st, dtop, gate, sel.sh, prev, next, lat, prob, samp(), dp);
        k_lookup<<<128, 256, 0, s>>>(st, hist, look);
        k_tree<<<1, 512, 16 * 8 + NODES * 16, s>>>(st, dtop, prob, hist, look);
    }

    Sampling samp() const { return {sp.temp, sp.top_p, sp.min_p, sp.top_k, sp.seed}; }

    void step(int n_hi) {
        draft(n_hi);
        if (rec) {
            Rec & r = rec[submitted % 64];
            CK(cudaMemcpyAsync(r.top, dtop, sizeof r.top, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(r.lat, lat, sizeof r.lat, cudaMemcpyDeviceToHost, s));
        }
        target(4, M_TREE, n_hi, -1);
        k_topk<<<dim3(TK_PARTS, NODES), 512, 512 * 8 + 16, s>>>(lo, lm.sh, 4, TOPK, top, TOPK, tw);
        k_accept<<<1, 64, 64 * 4, s>>>(st, top, samp(), ring, NODES, hist);
        k_compact<<<dim3(L, KVH), HD, NODES * 2 * HD * 2, s>>>(st, tkv, tcap, L, KVH);
        inject(NODES / 8, 1);
        CK(cudaGetLastError());
    }

    void init_work() {
        st = alloc<State>(1);
        tw = alloc<TopkWork>(1);
        CK(cudaMemset(tw, 0, sizeof(TopkWork)));
        hist = alloc<int>(ctx + 2 * MAXN);
        look = alloc<unsigned long long>(1);
        CK(cudaMemset(look, 0, 8));
        CK(cudaMemset(hist, 0xff, (size_t)(ctx + 2 * MAXN) * 4));
        top = alloc<Cand>(MAXN * TOPK);
        Y = alloc<uint8_t>((size_t)(NTAP * DSB) * WIDE * YG_BYTES);
        YF = alloc<uint8_t>((size_t)FF / 256 * WIDE * YG_BYTES);
        o1 = alloc<float>((size_t)2 * FF * MAXN * 2);
        res = alloc<float>((size_t)MAXN * D);
        part = alloc<uint8_t>((size_t)MAXN * H / 16 * 32 * ATTN_REC);
        Q = alloc<half>((size_t)MAXN * H * HD);
        lo = alloc<float>((size_t)mm_slots(lm.sh) * (getenv("GLIM_WIDTH") ? MAXN : NODES) * lm.sh.ntiles *
                              lm.sh.rb +
                          8 * 512);
        taps = alloc<float>((size_t)NTAP * MAXN * D);
        for (auto * m : {&T[0].qkvg, &T[0].o, &T[0].gu, &T[0].down})
            if ((size_t)mm_slots(m->sh) * MAXN * m->sh.ntiles * m->sh.rb > (size_t)2 * FF * MAXN * 2)
                throw std::runtime_error("work buffer too small");
    }

    // One target pass over the columns described by *st. last_only >= 0 gives logits for that column only,
    // -2 gives none.
    void target(int ncg, int mode, int n_hi, int last_only) {
        const int N = ncg * 8;
        const dim3 G(N);
        static const int tapl[NTAP] = {2, 14, 26, 38, 50};
        const size_t sm = 32 * 4;
        k_embed<<<G, DSB * 32, sm, s>>>(st, emb, res, T[0].n1, Y, ncg);
        if (dbg) dump(-1);
        for (int i = 0; i < L; ++i) {
            Layer & l = T[i];
            const bool last = i == L - 1;
            mm(l.qkvg, ncg, Y, o1);
            QKVArgs qa{shape(l.qkvg, ncg), ncg, H / KVH, KVH, 0, H * HD, H * HD + KVH * HD, l.cap, 0, mode, l.swa};
            const Pull p1 = pull(l.o, ncg, 2, 0), p2 = pull(l.o, ncg, 8, 1), p3 = pull(l.o, ncg, 8, 2);
            const Pull p4 = pull(l.gu, ncg, 96), p5 = pull(l.down, ncg, 2);
            const Pull p6 = last && last_only >= 0 ? Pull{} : pull(last ? lm : T[i + 1].qkvg, ncg, 96);
            k_qkv<<<dim3(N, KVH + p1.blocks), (H / KVH + 2) * 32, 0, s>>>(st, o1, l.qn, l.kn, Q, l.kv, qa,
                                                                          p1);
            // longer key ranges are split over more blocks
            const int span = std::min(l.swa ? SWA : n_hi, n_hi) + N;
            const int sp1 = span > 8192 ? 32 : (span > 700 ? 16 : 8);
            const int splits = ncg == WIDE ? sp1 / 4 : (ncg == 8 ? sp1 / 2 : sp1);
            AttnArgs aa{ncg, H / KVH, KVH, l.cap, l.swa, mode, splits, 8};
            k_attn<<<dim3(splits, N * H / 16 / 8 + p2.blocks), 256, 0, s>>>(st, Q, l.kv, part, aa, p2);
            k_attn_out<<<dim3(H * HD / 256, N + p3.blocks), 256, 32, s>>>(
                part, splits, H / KVH, o1, shape(l.qkvg, ncg), H * HD + 2 * KVH * HD, YF, ncg, p3);
            mm(l.o, ncg, YF, o1);
            k_res<<<N + p4.blocks, DSB * 32, sm, s>>>(o1, shape(l.o, ncg), l.p1, res, nullptr, l.n2, Y, ncg,
                                                      -1, p4);
            if (dbg && i == 0) dump(1000);
            mm(l.gu, ncg, Y, o1);
            k_glu<<<dim3(FF / 256, N + p5.blocks), 256, 32, s>>>(o1, shape(l.gu, ncg), YF, ncg, p5);
            mm(l.down, ncg, YF, o1);
            float * tap = nullptr;
            for (int k = 0; k < NTAP; ++k)
                if (tapl[k] == i + 1) tap = taps + (size_t)k * MAXN * D;
            k_res<<<(last && last_only >= 0 ? 1 : N) + p6.blocks, DSB * 32, sm, s>>>(
                o1, shape(l.down, ncg), l.p2, res, tap, last ? out_norm : T[i + 1].n1, Y, ncg,
                last ? last_only : -1, p6);
            if (dbg) dump(i);
        }
        if (last_only != -2) mm(lm, last_only >= 0 ? 1 : ncg, Y, lo);
        CK(cudaGetLastError());
    }

    FILE * dbg = nullptr;

    void dump(int i) {
        CK(cudaStreamSynchronize(s));
        std::vector<float> v((size_t)32 * D);
        CK(cudaMemcpy(v.data(), res, v.size() * 4, cudaMemcpyDeviceToHost));
        fwrite(&i, 4, 1, dbg);
        fwrite(v.data(), 4, v.size(), dbg);
    }

    void put_state() { CK(cudaMemcpyAsync(st, &hst, sizeof(State), cudaMemcpyHostToDevice, s)); }
};

Engine::Engine(const std::string & t, const std::string & d, int n_ctx) : p(new Impl) {
    p->ctx = (n_ctx + MAXN + 15) / 16 * 16;
    CK(cudaStreamCreate(&p->s));
    if (getenv("GLIM_DUMP")) p->dbg = fopen(getenv("GLIM_DUMP"), "wb");
    p->load_target(t);
    p->init_work();
    if (!d.empty()) p->load_draft(d);
    if (getenv("GLIM_REC")) record(getenv("GLIM_REC"));
}

Engine::~Engine() {
    cudaStreamSynchronize(p->s);
    if (p->ring) cudaFreeHost(p->ring);
    for (auto * a : p->allocs) cudaFree(a);
}

size_t Engine::vram() const {
    return p->used;
}

std::vector<float> Engine::logits(const std::vector<int> & tk) {
    auto & e = *p;
    const int n = tk.size();
    State & h = e.hst;
    std::vector<float> r;
    // columns per batch: 32 uses the decode kernels, 128 the prompt kernels
    const int w = getenv("GLIM_WIDTH") ? atoi(getenv("GLIM_WIDTH")) : 32;
    for (int at = 0; at < n; at += w) {
        const int c = std::min(w, n - at);
        h.n = at;
        h.nact = c;
        for (int i = 0; i < c; ++i) {
            h.tok[i] = tk[at + i];
            h.depth[i] = i;
        }
        e.put_state();
        e.target(w / 8, M_CAUSAL, at + c, -1);
        CK(cudaStreamSynchronize(e.s));
        const MMShape lsh = Impl::shape(e.lm, w / 8);
        const int sl = mm_slots(lsh), nr = lsh.ntiles * lsh.rb;
        std::vector<float> lo((size_t)sl * w * nr);
        CK(cudaMemcpy(lo.data(), e.lo, lo.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < c; ++i)
            if (at + i < 64 || at + i >= n - 64)
                for (int v = 0; v < V; ++v) {
                    const int rt = v / lsh.rb, u = rt * DSB;
                    const int ns = mm_owner(lsh, u + DSB - 1) - mm_owner(lsh, u) + 1;
                    float x = 0;
                    for (int q = 0; q < ns; ++q) x += lo[((size_t)q * w + i) * nr + v];
                    r.push_back(SOFTCAP * tanhf(x * LOGIT_SCALE / SOFTCAP));
                }
    }
    return r;
}

int Engine::n_ctx() const {
    return p->ctx - MAXN;
}

int Engine::n_past() const {
    return p->hst.n;
}

// The sliding-window rings hold the last RING positions before hw, the highest position written so far,
// drafts included.
bool Engine::can_rewind(int n) const {
    return n <= p->hst.n && (n == 0 || p->hw <= RING || n >= p->hw - (RING - SWA));
}

void Engine::rewind(int n) {
    if (!can_rewind(n)) throw std::runtime_error("rewind beyond the sliding window");
    p->hst.n = n;
    if (!n) p->hw = 0;
}

int Engine::prefill(const std::vector<int> & tk, const SampleParams & sp, int n_end) {
    auto & e = *p;
    State & h = e.hst;
    const int n0 = h.n, nt = tk.size();
    e.sp = sp;
    ++e.req;
    if (e.rec_p) {
        fprintf(e.rec_p, "%d %d", e.req, n0);
        for (int t : tk) fprintf(e.rec_p, " %d", t);
        fprintf(e.rec_p, "\n");
        fflush(e.rec_p);
    }
    if (!nt || n0 + nt > n_ctx()) throw std::runtime_error("prompt does not fit the context");
    n_end = std::max(n_end, n0 + nt);
    history(tk, n0);
    for (int at = 0; at < nt; at += MAXN) {
        const int c = std::min(MAXN, nt - at);
        const bool last = at + c == nt;
        h.n = n0 + at;
        h.nact = c;
        for (int i = 0; i < c; ++i) {
            h.tok[i] = tk[at + i];
            h.depth[i] = i;
        }
        const int ncg = c > 64 ? WIDE : c > 32 ? 8 : 4;
        e.put_state();
        e.target(ncg, M_CAUSAL, h.n + c, last ? c - 1 : -2);
        // the drafter only looks back one window, plus what a rewind may uncover
        if (e.ring && n_end - (h.n + c) < RING) e.inject(ncg, 0);
    }
    e.hw = std::max(e.hw, n0 + nt);
    h.n = n0 + nt - 1;
    h.nact = 1;
    h.depth[0] = 0;
    h.step = 0;
    e.put_state();
    k_topk<<<dim3(TK_PARTS, 1), 512, 512 * 8 + 16, e.s>>>(e.lo, e.lm.sh, 1, TOPK, e.top, TOPK, e.tw);
    k_accept<<<1, 64, 64 * 4, e.s>>>(e.st, e.top, e.samp(), nullptr, 1, e.hist);
    CK(cudaMemcpyAsync(&h, e.st, sizeof(State), cudaMemcpyDeviceToHost, e.s));
    CK(cudaStreamSynchronize(e.s));
    e.submitted = e.collected = 1;
    if (e.ring) memset(e.ring, 0xff, 64 * sizeof(StepOut));
    return h.bonus;
}

std::vector<float> Engine::last_logits() {
    auto & e = *p;
    const MMShape & h = e.lm.sh;
    const int sl = mm_slots(h), nr = h.ntiles * h.rb;
    std::vector<float> a((size_t)sl * nr), r(V);
    for (int q = 0; q < sl; ++q)
        CK(cudaMemcpy(a.data() + (size_t)q * nr, e.lo + (size_t)q * 8 * nr, (size_t)nr * 4,
                      cudaMemcpyDeviceToHost));
    for (int v = 0; v < V; ++v) {
        const int rt = v / h.rb, u = rt * DSB, ns = mm_owner(h, u + DSB - 1) - mm_owner(h, u) + 1;
        float x = 0;
        for (int q = 0; q < ns; ++q) x += a[(size_t)q * nr + v];
        r[v] = SOFTCAP * tanhf(x * LOGIT_SCALE / SOFTCAP);
    }
    return r;
}

void Engine::set_next(int token) {
    p->hst.bonus = token;
    p->put_state();
    history({token}, p->hst.n);
}

void Engine::history(const std::vector<int> & tk, int at) {
    CK(cudaMemcpyAsync(p->hist + at, tk.data(), std::min<size_t>(tk.size(), p->ctx - at) * 4,
                       cudaMemcpyHostToDevice, p->s));
}

// ---- saved states
// Copies run in stream order, so a save sees the state at the call and never blocks the caller.
template <class F>
static void each_ring(Engine::Impl & e, F f) {
    size_t at = 0;
    auto one = [&](half * kv, int heads) {
        const size_t b = (size_t)heads * (RING / 16) * KVT;
        f(kv, at, b);
        at += b;
    };
    for (auto & l : e.T)
        if (l.swa) one(l.kv, KVH);
    if (e.ring)
        for (auto & l : e.dl) one(l.kv, DKVH);
}

template <class F>
static void each_global(Engine::Impl & e, int n, F f) {
    size_t at = 0;
    const size_t b = (size_t)((n + 15) / 16) * KVT;
    for (auto & l : e.T)
        if (!l.swa)
            for (int h = 0; h < KVH; ++h) {
                f((uint8_t *)l.kv + (size_t)h * (l.cap / 16) * KVT, at, b);
                at += b;
            }
}

size_t Engine::window_bytes() const {
    size_t n = 0;
    each_ring(*p, [&](half *, size_t, size_t b) { n += b; });
    return n;
}

size_t Engine::global_bytes(int n) const {
    size_t r = 0;
    each_global(*p, n, [&](uint8_t *, size_t, size_t b) { r += b; });
    return r;
}

void Engine::save_window(void * m) {
    each_ring(*p, [&](half * kv, size_t at, size_t b) {
        CK(cudaMemcpyAsync((uint8_t *)m + at, kv, b, cudaMemcpyDeviceToHost, p->s));
    });
}

void Engine::load_window(const void * m, int hw, int n) {
    each_ring(*p, [&](half * kv, size_t at, size_t b) {
        CK(cudaMemcpyAsync(kv, (const uint8_t *)m + at, b, cudaMemcpyHostToDevice, p->s));
    });
    p->hw = hw;
    p->hst.n = n;
}

void Engine::save_global(void * m, int n) {
    each_global(*p, n, [&](uint8_t * kv, size_t at, size_t b) {
        CK(cudaMemcpyAsync((uint8_t *)m + at, kv, b, cudaMemcpyDeviceToHost, p->s));
    });
}

void Engine::load_global(const void * m, int n) {
    each_global(*p, n, [&](uint8_t * kv, size_t at, size_t b) {
        CK(cudaMemcpyAsync(kv, (const uint8_t *)m + at, b, cudaMemcpyHostToDevice, p->s));
    });
}

int Engine::high_water() const {
    return p->hw;
}

int Engine::rewind_slack() const {
    return RING - SWA;
}

void Engine::sync() {
    CK(cudaStreamSynchronize(p->s));
}

void * Engine::host_alloc(size_t n) {
    void * m;
    CK(cudaHostAlloc(&m, n, cudaHostAllocDefault));
    return m;
}

void Engine::host_free(void * m) {
    cudaFreeHost(m);
}

void Engine::set_draft(const DraftParams & d) {
    p->dp = d;
}

void Engine::record(const char * path) {
    auto & e = *p;
    if (!(e.rec_f = fopen(path, "ab"))) throw std::runtime_error("cannot write the recording");
    e.rec_p = fopen((std::string(path) + ".prompts").c_str(), "a");
    CK(cudaHostAlloc((void **)&e.rec, 64 * sizeof(Impl::Rec), cudaHostAllocDefault));
}

void Engine::submit() {
    auto & e = *p;
    ++e.submitted;
    e.step(e.hst.n + (e.submitted - e.collected) * NODES);
}

int Engine::collect(std::vector<int> & out) {
    auto & e = *p;
    const int want = ++e.collected;
    StepOut & o = e.ring[want % 64];
    volatile int * f = &o.step;
    while (*f != want) {
        const cudaError_t q = cudaStreamQuery(e.s);
        if (q == cudaSuccess && *f != want) throw std::runtime_error("lost step");
        if (q != cudaSuccess && q != cudaErrorNotReady) CK(q);
        timespec ts{0, 50000};
        nanosleep(&ts, nullptr);
    }
    __sync_synchronize();
    for (int i = 0; i < o.count; ++i) out.push_back(o.tok[i]);
    if (e.rec) {
        Impl::Rec & r = e.rec[want % 64];
        r.n = o.n - o.count;
        r.req = e.req;
        r.count = o.count;
        r.seed = e.sp.seed;
        memcpy(r.tok, o.tok, sizeof r.tok);
        fwrite(&r, sizeof r, 1, e.rec_f);
        fflush(e.rec_f);
    }
    e.hst.n = o.n;
    e.hw = std::max(e.hw, o.n + NODES);
    return o.count;
}

void Engine::drain(std::vector<int> * out) {
    CK(cudaStreamSynchronize(p->s));
    std::vector<int> x;
    while (p->collected < p->submitted) collect(out ? *out : x);
}

void Engine::lattice(int anchor, std::vector<int> & ids, std::vector<float> & lat) {
    auto & e = *p;
    e.hst.bonus = anchor;
    e.put_state();
    e.draft(e.hst.n);
    CK(cudaStreamSynchronize(e.s));
    std::vector<Cand> c(BLK * TOPC);
    lat.resize(BLK * TOPC * TOPC);
    CK(cudaMemcpy(c.data(), e.dtop, c.size() * sizeof(Cand), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lat.data(), e.lat, lat.size() * 4, cudaMemcpyDeviceToHost));
    ids.clear();
    for (auto & x : c) ids.push_back(x.id);
}
