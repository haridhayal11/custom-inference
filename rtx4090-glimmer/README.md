# RTX 4090 with Muse Glimmer 1.5 30B

This engine runs Muse Glimmer 1.5 30B (UD-Q4_K_XL) with its DFlash-2 drafter on an RTX 4090. It is about 3,500 lines of C++ and CUDA. It reads the same GGUF files as llama.cpp and serves the OpenAI chat API.

On six mixed prompts it was 69% faster than llama.cpp on the same machine, with 191 tokens per second (t/s) instead of 113 t/s. The speed of this card is limited by its memory bandwidth. Therefore, the engine is designed to get more tokens out of every read of the weights.

## 1. Results

Both servers were measured with the same HTTP client, a 256K context and a temperature of 1. llama.cpp used the same drafter with a draft length of seven and a q8_0 cache. The generation results use three seeds for llama.cpp and five for this engine. With this context the engine uses 21,152 MiB of GPU memory.

| | llama.cpp | This engine |
|---|---:|---:|
| Generation, six mixed prompts | 113 t/s | 191 t/s |
| Tokens per step | 2.80 | 4.46 |
| Time per step | 24.8 ms | 23.3 ms |
| Prompt processing, 17K tokens | 3,490 t/s | 4,060 t/s |

Most of the gain comes from the tokens per step, which increased by 59%, from 2.80 to 4.46. The time per step was only reduced by 6%, from 24.8 to 23.3 ms.

Figure 1 shows the generation speed for each prompt and for all six together. JSON and maths were the fastest because their next tokens are easy to predict. When the model returned an edited file, the engine reached 520 to 550 t/s. This case was not measured on llama.cpp.

<p align="center">
  <img src="images/speed.png" width="640" alt="Bar chart of the generation speed of llama.cpp and this engine for six prompts"><br>
  <em>Figure 1. Generation speed by type of prompt</em>
</p>

Figure 2 shows the speed of prompt processing, where the gain is smaller. The engine was 26% faster at 3.7K tokens and 10% faster at 99K tokens.

<p align="center">
  <img src="images/prompt.png" width="480" alt="Line chart of the prompt processing speed of llama.cpp and this engine at three prompt lengths"><br>
  <em>Figure 2. Prompt processing speed by prompt length</em>
</p>

## 2. Finding the bottleneck

The generation speed is the number of tokens per step divided by the time per step. In each step the drafter guesses the next tokens and the main model checks them. Both models have to read all of their weights from the GPU memory to do this.

The highest read speed measured on this card was 959 GB/s. At this speed, reading the weights takes an estimated 17.9 ms. A full step took 22.6 ms without the HTTP server, so about 79% of it is set by the memory bus. Therefore, faster arithmetic would gain very little.

The reading time does not depend on how many tokens are checked. This leaves two ways to go faster. Each read can check more tokens, and the memory can be kept busy for more of the step.

## 3. Optimisations

### 3.1 More tokens per read

Figure 3 shows an example of one step in both programs. The double circle is the last known token, and every other circle is a guess by the drafter. The green circles are guesses that the main model accepted. The red cross marks a wrong guess.

<p align="center">
  <img src="images/comparison.png" width="680" alt="A chain of seven guesses in llama.cpp and a tree of 31 guesses in this engine"><br>
  <em>Figure 3. Guesses checked in one step</em>
</p>

llama.cpp drafts a single chain of seven tokens, so everything after the wrong guess is lost. This engine drafts a tree of 31 tokens. Another branch already holds the right guess, so the step continues along that branch. Both programs read the weights once.

A longer chain did not solve the problem. With 15 tokens, llama.cpp accepted slightly more per step. However, the step increased from 24.8 to 27.7 ms, so the speed was reduced from 113 to 107 t/s.

The draft shapes were also compared by replaying recorded drafts against the text that the model produced.

| Draft shape | Tokens per step in the replay |
|---|---:|
| Chain of seven | 2.98 |
| Chain of 15 | 3.30 |
| Tree of 31 | 4.50 |
| Tree of 63 | 4.78 |

The tree of 31 was chosen because a larger tree needs a wider pass, which cost as much time as it saved. When the text repeats something from earlier in the context, up to 26 of the 31 tokens are copied from what followed it. This is most useful when the model returns an edited file.

### 3.2 Using the idle memory time

Smaller kernels for attention, normalisation and sampling run between the matrix multiplications. The memory would be idle during this time. Therefore, these kernels also fetch the next weights into the L2 cache. This saved 0.4 ms per step.

Normal load instructions were tried first, but the kernels then had to wait for the data. The engine uses the prefetch instruction of the GPU, which does not wait.

### 3.3 Matching the data to the hardware

The weights are repacked into tiles that fit the integer matrix instructions of the GPU. Matrices that share the same input are read in one pass. The matrix multiplications of one layer took about 320 µs, compared with 290 µs for only reading the weights.

### 3.4 Keeping the pipeline full

Drafting, checking and sampling all run on the GPU as one stream of commands. Two steps are always queued, so the GPU does not wait for the CPU. The gaps between kernels add up to 0.4 ms per step. The search for the most likely tokens was also spread over all GPU cores. This reduced its time by 60%, from 125 to 50 µs per call.

## 4. Building and running

The engine needs Linux, an RTX 4090, CUDA 12.4, g++-13, OpenSSL and a built copy of llama.cpp that supports this model. llama.cpp is only used on the CPU, for the tokenizer, chat template, tool calls and grammars. Its folder has to stay in place after the build, because the server loads libraries from it. The engine was built with llama.cpp b13559.

Both model files are in the [Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) repository by Unsloth on Hugging Face. The main model is [Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) (15.7 GB). The drafter is [dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf) (1.9 GB).

```sh
make LLAMA=/path/to/llama.cpp
build/rtx4090-glimmer -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -c 262144 --port 8080
```

The server listens on 127.0.0.1 by default, and `--host` changes this. `--api-key-file` takes a file with one key per line. Every request except `/health` then needs one of these keys. When the server can be reached from a network, a key file should always be used.

To repeat the measurements, start the server and run the scripts in `bench`:

```sh
python3 bench/client.py http://127.0.0.1:8080 test 300 1.0 42,43,44,45,46
python3 bench/edit.py http://127.0.0.1:8080 test
python3 bench/long.py http://127.0.0.1:8080 test some-long-text.txt 60000
```

## 5. Accuracy

Drafting does not change what is sampled. Each token is still drawn from the main model, using random noise tied to the seed, the position and the token. The drafter uses the same noise, so it can predict the draw better.

The logits were compared with llama.cpp on texts of 2,600 and 20,000 tokens. The mean KL divergence was between 3e-4 and 1.7e-3. llama.cpp differs from itself by 3e-4 to 2e-3 when only its batch size is changed.

One faster version was rejected because it was less accurate. Storing the attention keys as 8-bit integers saved 0.6 ms per step at 50K tokens. However, the KL divergence increased from 6.0e-4 to 3.3e-3.

Drafted text was also replayed one token at a time. About 1% of the tokens were different, which is about the same rate as two runs without drafting. This comes from rounding, so the same seed does not always give the same text.

## 6. Limits

The engine only runs this model with this drafter, and it refuses other files. It accepts text only, so image and video input returns an error. It handles one request at a time and queues the others.

Chat and text completions are supported, including tool calls and JSON schema output. Log probabilities, penalties and logit bias are rejected, and thinking budgets are ignored. Sampling uses at most 64 candidates.

## 7. Files

| File | Content |
|---|---|
| `src/mm.cuh`, `src/q4k.cuh` | Matrix multiplication and weight formats |
| `src/model.cuh` | Main model and KV cache |
| `src/draft.cuh`, `src/sample.cuh` | Drafter, draft tree and sampling |
| `src/engine.cu`, `src/engine.h`, `src/gguf.h` | Loading and the generation loop |
| `src/server.cpp`, `src/cache.h` | HTTP server and prompt cache |
| `bench` | Scripts for the measurements above |
