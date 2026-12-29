## qwen3.c

<p align="center">
  <img src="assets/qwen3_c.jpg" width="300" height="300" alt="Cute Llama">
</p>

**Run inference for frontier models based on the Qwen3 and Qwen3.5 text architectures, including Qwen3.5-0.8B, Qwen3-4B, and DeepSeek-R1-0528-Qwen3-8B, on your local Linux/macOS/Windows machine. No complicated configuration
required, just follow the steps below and enjoy.**

**Understand the basics of transformers but want to learn in-depth how LLM inference works? qwen3.c runs LLMs using one easy-to-understand (relatively speaking!) file of C source with no dependencies. Once you've
digested it and understand the data flow, you're there.**

This project's starting point was Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c), which does single-file
inference for LLaMA 2-compatible models. The LLaMA 2 architecture is now 2 years old (a lifetime in the field of AI) and is
long superseded. This project aims to maintain the simplicity of llama2.c while supporting a frontier
model architecture, with the goal of being both an up-to-date learning resource and also a great way to run the latest models locally.

Despite being only around 1000 lines of C code with no dependencies, qwen3.c supports everything you need to
enjoy running leading Qwen3-architecture LLMs on standard hardware (no GPUs needed), including multi-CPU core operation, support for Unicode/multi-language input and output, and thinking/reasoning models.

qwen3.c includes a Python tool to process any Qwen3-architecture HuggingFace model, converting to qwen3.c's model format which uses Q8_0 quantization for a good trade-off between quality
and performance.

## Step 1: checkout and build

Clone this repository and build on the target machine with a C compiler and
GNU Make:

```aiignore
git clone https://github.com/ericyeh92094/qwen3.5c.git
cd qwen3.5c
make
```

The default build has no OpenMP or GPU dependency. The shared `runq.c` selects
AVX2 on x86 when enabled by the compiler, NEON on AArch64, and scalar kernels
otherwise. CPU features are selected at compile time, not at runtime. Use
`make CC=clang` to select another compiler; `CPPFLAGS`, `CFLAGS`, `LDFLAGS`,
and `LDLIBS` can be supplied for local builds or cross-compilation.

For multiple cores, `make openmp` uses OpenMP and `-march=native`: the resulting
binary is intended for the build machine, not necessarily other CPUs. The
compiler and OpenMP runtime must be installed. For a portable binary, use
`make` or choose explicit target flags appropriate to every destination CPU.
Run `make test` to check the CPU kernels; pass the same architecture flags in
`CFLAGS` when testing a specialized build.

### Embeddable C library

`make library` builds the CPU-only static library `librunq.a`; include `runq.h`
from a C or C++ consumer. The library build excludes the CLI `main` and Vulkan
backend. Link the math library (`-lm`) and use the same target-specific
`CFLAGS`, `LDFLAGS`, and `LDLIBS` used to build the library. The public C API
is provisional (`RQ_ABI_VERSION` 1).

`CMakeLists.txt` builds the same library on Linux, macOS and Windows (MSVC) and
installs a `runq::runq` CMake package. Pass `-DRUNQ_OPENMP=ON` for multithreaded
kernels, and target flags such as `-march=armv8.2-a+dotprod` through `CMAKE_C_FLAGS`.

The model owns the shared checkpoint weights and tokenizer. Each session owns
its inference state and sampler, so sessions can be interleaved on one owner
thread. Close a model only after destroying all its sessions; otherwise
`rq_model_close` returns `RQ_BUSY`. `rq_session_cancel` is the only operation
intended to be called from a separate cancellation thread while that session
remains alive. `rq_session_prefill` bounds each prefill call by the requested
token count, and `rq_session_next` returns one generated token at a time. The
token text is borrowed from the model and remains valid until it is closed.
`rq_model_get_info` reports the mapped checkpoint size and the memory each session
reserves, and `rq_model_count_tokens` measures a rendered prompt before it is started.

`rq_session_start_chat` renders a multi-turn conversation, including tool results, the way
the official Qwen3.5 template does. It treats message content as plain text, so control
tokens inside untrusted input have no effect. Only `<tool_call>` and `</tool_call>` in system
and assistant messages are encoded as the tokens the model was trained with.

A session keeps its evaluated tokens and reuses them when the next prompt starts the same
way, with exactly the same results as a new session. This makes follow-up turns, tool loops
and repeated system messages cheap: a new question reads only the turn before it again, not
the whole conversation. `rq_session_get_progress` reports `reused_tokens`. Call
`rq_session_reset` to erase the previous conversation from memory.

`rq_session_prefill` evaluates up to 8 tokens together. On four Cortex-A76 cores (RK3588S)
four tokens of Qwen3.5-2B take 88 ms, one takes 77 ms. Groups of 8 are no faster per token
there and take longer to cancel.

For the same reason generation predicts up to 3 tokens from repeated text and evaluates them
together with the last one. Each token is still sampled from its own logits, and predictions
that differ are undone, so the result is exactly the same as without. Quotes, lists and
function calls become up to twice as fast; other text stays about as fast as before.
`rq_session_set_draft_text` names text to expect, `rq_session_set_max_draft` turns this off,
and `rq_session_get_progress` reports `drafted_tokens`.

The checkpoint must be in this engine's exported format and have the tokenizer
and prompt-template sidecars required by the selected tokenizer mode. Build and
run the kernel and API tests with `make test`; they use generated random-weight
checkpoints. `make compare-reference` checks that the library and CLI reproduce the
logits, sampled tokens and text of the engine before the library was added, bit for
bit. To compare a real model, use `make compare-reference CHECKPOINT=/path/to/model.bin`.
Two behaviour fixes made since are applied to the old engine first; see the script.

`tests/compare_huggingface.py EXPORTED.bin HF_DIRECTORY` checks the engine against the
official implementation with the original weights and chat template. For Qwen3.5-2B, 136 of 138 greedy
choices match, with a mean KL divergence of 0.002, which is what Q8 quantization accounts for.

On x86-64 CPUs supporting both AVX2 and FMA, `make intel` enables those
instructions and OpenMP. It is not safe to run on CPUs lacking either feature.
For example:

```aiignore
make intel
OMP_NUM_THREADS=10 OMP_PROC_BIND=close ./runq Qwen3.5-0.8B.bin
```

Windows MSVC builds use AVX2 and OpenMP via `build_msvc.bat` and require a
compatible CPU. Non-ARM OpenMP builds default to 10 threads unless
`OMP_NUM_THREADS` is set; set it explicitly for your machine.

### ARM64 and Rockchip RK3588

Use a 64-bit Linux userspace and an AArch64 GCC toolchain (on Debian/Ubuntu:
`sudo apt install build-essential libgomp1`). For a portable ARM64 build:

```aiignore
make arm64
OMP_NUM_THREADS=4 ./runq Qwen3.5-0.8B.bin
```

For RK3588/RK3588S boards, enable the int8 dot-product instructions supported by
both their Cortex-A76 and Cortex-A55 cores:

```aiignore
make rk3588
./runq Qwen3.5-0.8B.bin
```

ARM64 builds use NEON for Q8 matrix multiplication, attention dot products, and
weighted value accumulation. The `rk3588` target additionally uses `SDOT`; do not
run that binary on ARM CPUs without dot-product support. The `arm64` target uses
widening NEON multiplies instead. Neither target requires SVE, a GPU, or the NPU (an optional Vulkan build is described below).
For a single-threaded build without OpenMP, `make` also enables baseline NEON
automatically on AArch64.

On Linux, the program detects cores of different speed and runs one thread on each fast
core; on RK3588 those are the four Cortex-A76 cores. Qwen3.5-2B then reads 12.7 and
generates 10.6 tokens/s, against 5.6 and 5.0 with one thread on every core, because the
fast cores no longer wait for the slow ones. With other programs keeping two cores busy it
was also about 20% faster than four unpinned threads. An affinity set with `taskset` is
respected; set `OMP_PROC_BIND`, `OMP_PLACES` or `GOMP_CPU_AFFINITY` to choose the placement
yourself. Library users call `rq_use_fast_cores` on the thread that runs inference.

Cross-compile from Linux with `make rk3588 CC=aarch64-linux-gnu-gcc` (or use
`arm64` for other ARMv8-A CPUs). Copy the executable and exported model/sidecars
to the board; the target needs a compatible libc and OpenMP runtime.

### Vulkan GPU offload (experimental)

[runq.c](runq.c) can run the whole forward pass on a Vulkan 1.0 compute device (e.g. the
RK3588 Mali-G610 with libmali). Each layer is recorded as GPU kernels (norms, Q8 matvecs,
attention, gated-delta recurrence, SwiGLU) into one command buffer per batch of up to 8
tokens, so prompt prefill is batched and decode needs a single submit per token. Only
embedding lookup and sampling stay on the CPU. The same [runq.c](runq.c) is used
for CPU-only and Vulkan builds; do not maintain a separate CPU copy.

```aiignore
sudo apt install libvulkan-dev libvulkan1 mesa-vulkan-drivers vulkan-tools glslang-tools
make rk3588-vulkan          # or: make vulkan
./runq Qwen3.5-0.8B.bin -c 256   # prints "Vulkan: using <device> ..." on stderr
./runq Qwen3.5-0.8B.bin -g 0     # CPU kernels only
```

- Falls back to the CPU automatically if no GPU is found, setup fails, or the model is
  not supported (version-2 models only, head dim <= 512). Use `-c` to limit the context:
  the GPU KV cache is allocated for the full context.
- Software devices (llvmpipe) are skipped unless `VKQ_DEVICE=<index>` is set (index from
  `vulkaninfo --summary`; on the RK3588 test board Mali = 0, llvmpipe = 1).
- Mali setup: install a libmali g24p0 Valhall userspace driver, register it with a Vulkan
  ICD json in `~/.local/share/vulkan/icd.d/`, and add your user to the `video` and
  `render` groups (re-login, or run via `sg video -c "..."`).
- `VKQ_VERIFY=1` runs the CPU forward alongside the GPU and reports top-1 agreement and
  the max logit difference.
- Measured on RK3588 (Qwen3.5-0.8B): GPU prefill ~31 tok/s vs CPU ~26, but GPU decode
  ~9 tok/s vs CPU ~21, since the CPU path is already memory-bandwidth efficient. Use the
  CPU build for decode-heavy workloads.
- After editing anything in `shaders/`, run `make shader` (needs `glslangValidator`) to
  regenerate `vulkan_shaders.h`.
- `make test-vulkan MODEL=Qwen3.5-0.8B.bin` reports GPU-vs-CPU verification
  results; inspect the reported agreement and differences.

Kernel regression tests require no model or Python dependencies:

```aiignore
make test CFLAGS="-march=armv8-a -fopenmp"
make test CFLAGS="-march=armv8.2-a+dotprod -fopenmp"
```

## Step 2: download and convert a model

Install any needed Python dependencies for the HuggingFace export utility:

```aiignore
pip install -r requirements.txt
```

Model files and their tokenizer/template sidecars are not included in the
repository. Generate them on the target machine or copy all of the generated
files together from another machine.

Then pick a dense (no Mixture-of-Experts) unquantized (not GGUF) Qwen3 or
Qwen3.5 model from HuggingFace. The recommended baseline is the 0.8B Qwen3.5
text model:

Run the Python 3 export tool (will take around 10 minutes) to download the model from HuggingFace and convert to qwen3.c's quantized checkpoint format, storing in
a file called `Qwen3.5-0.8B.bin`:

```aiignore
python export.py Qwen3.5-0.8B.bin Qwen/Qwen3.5-0.8B
```

The exporter reads the Qwen3.5 text tower lazily and does not export the vision
weights. Tensor serialization writes array bytes directly to avoid large Python
scalar allocations when converting multi-billion-parameter models. Existing
version-1 Qwen3 checkpoints remain supported.

## Step 3: run and enjoy

```aiignore
./runq Qwen3.5-0.8B.bin
```

Fun things you can try asking:

> Tell me a surprising fact about an animal of your choice.

> Write a short story for a 5 year old girl, featuring Sobieski the dog and Pepe the cat.

> Write a C program which sorts a list using the bubble sort algorithm.

> Write a poem about a little boy who builds a rocket to fly to the moon. In Japanese, please.

> Translate into English: 我希望您喜欢使用 qwen3.c 学习 LLM。

## Step 4: experiment with reasoning mode

qwen3.c also supports reasoning/thinking, if the model used supports it. Enable thinking with the `-r 1` command line parameter:

```aiignore
./runq Qwen3.5-0.8B.bin -r 1
```

Then try:

> Solve the quadratic equation x^2 - 5x + 6 = 0.

> What is 19673261 * 1842.64?

## Step 5: explore other models

Try for example `DeepSeek-R1-0528-Qwen3-8B`:

```aiignore
python export.py DeepSeek-R1-0528-Qwen3-8B.bin deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
```

Then:

```aiignore
./runq DeepSeek-R1-0528-Qwen3-8B.bin
```

## Advanced options

qwen3.c lets you configure model settings via the command line including setting a system prompt, setting temperature, sampling parameters and so forth.
To show available settings, run qwen3.c without any command-line parameters:

```aiignore
./runq
```

To summarize a Windows text file containing multiple lines, pass `-f`:

```aiignore
runq-msvc-openmp.exe Qwen3.5-0.8B.bin -m chat -f notes.txt -t 0 -c 32768
```

The file is read dynamically, so CRLF text is preserved and is not limited by
the former fixed chat input buffer. Prompts that exceed the active context
window are rejected with a clear error.

### Intel CPU performance

- Prefill skips the vocabulary projection for all prompt tokens except the last
  one, eliminating an unnecessary 248K-logit matvec per prompt token.
- Token embedding rows are decoded on demand instead of expanding the embedding
  table to FP32 (about 1 GiB for Qwen3.5-0.8B).
- Q8 matmuls use AVX2 on the `intel` and MSVC Windows builds.
- Qwen3.5 linear-attention layers use constant-size recurrent state and only full
  attention layers allocate a KV cache.
- Tokenization uses an open-addressed vocabulary index rather than linear scans.

## License

MIT
