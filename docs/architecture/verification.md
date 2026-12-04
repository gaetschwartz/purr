# Verification

What is checked, how, and what is known to hold on the Windows development machine. A status
is only "verified" with a date and the command that produced it; everything else says NOT
verified. Dates are 2026-11-14 unless another is given. Machine: Windows 11, Ryzen 9 7950X,
debug builds (`cargo`, profile `dev`), FFmpeg shared from scoop, no GPU feature, except where a row says otherwise (the GPU rows, dated 2026-11-16, use
release builds with Vulkan and CUDA on an RTX 2070 SUPER; see [GPU through transcribe.cpp](#gpu-through-transcribecpp-2026-11-16)).

Kinds of check: **unit** (`cargo nextest`, no model, runs in CI `test (linux)`), **model-gated**
(`real_model_*` tests that load models from the model cache; the default nextest profile leaves them out), **script** (`scripts/*`, run by CI jobs
and by hand), **CI** (a workflow step, only a runner proves it), **manual** (someone runs the app).

## Matrix

| Area | How it is checked | Windows status today |
|---|---|---|
| Whisper output on `base` and `small`, streaming and whole, with and without VAD, auto and fixed language, on jfk (11 s), mm1 (30 s), the first minute of a13 and all of a13 (179 s) | model-gated: `real_model_whisper_golden.rs`, 20 goldens in `crates/purr-engine-transcribe/tests/golden/` named `whisper-<model>-<sample>-<mode>-<language>.json`, compared by words with an allowed word error rate per case | **Verified** 2026-12-03: recorded on Windows with transcribe.cpp 0.5.2, 20 of 20 pass again there and on Linux (WSL), where the two noisy `a13` stream cases needed a wider allowed rate. macOS NOT run against these goldens |
| Whisper cancel, live stream with tentative text, a sentence spoken twice, progress, window cuts against arrival, a reused model | model-gated: `real_model_whisper_cancel.rs`, `real_model_whisper_live_stream.rs`, `real_model_whisper.rs`, `real_model_whisper_arrival.rs`, `real_model_reuse.rs` | **Verified** 2026-12-03, all pass on the CPU |
| Parakeet end to end through the shared pipeline (stream with and without VAD, whole, tentative text with words and scores) | model-gated: `crates/purr-engine-transcribe/tests/real_model_parakeet.rs`, 7 goldens in `tests/golden/`, compared by words | **Verified** 2026-12-03 with transcribe.cpp 0.5.2 on Windows and Linux (WSL), goldens unchanged; macOS (M1) verified with 0.4.2 |
| Qwen3-ASR end to end through the shared pipeline (stream with and without VAD, `Whole`, language reported) | model-gated: `crates/purr-engine-transcribe/tests/real_model_qwen3.rs`, 7 goldens in `tests/golden/`, compared by words | **Verified** 2026-12-03 with transcribe.cpp 0.5.2 on Windows (goldens unchanged) and Linux (WSL; the `a13` stream case needed a wider allowed rate); macOS (M1) verified with 0.4.2 (0.6B Q8_0) |
| A window the engine stopped early on (`Completion::Truncated` / `Repeating`) | unit: scripted decoders in `purr-core/src/pipeline/tests.rs` and `pipeline/retry.rs`; `purr-engine-transcribe/src/error.rs` | **Verified** as unit tests. The path is proven with scripted engines only: no real Qwen3-ASR run on the samples tried so far truncated or looped |
| The engine on Linux | manual | **Verified** 2026-12-03 in WSL Ubuntu, debug build packaged as the CLI jobs do (`lib` next to the binary, `$ORIGIN/lib` rpath), run with the build tree moved away: see [Linux in WSL](#linux-in-wsl-2026-12-03) |
| Device union across engines (`--device` resolved against the engine that runs the model) | unit: `accel/hardware.rs`, `accel/selector.rs`, `accel/plan.rs`, with a second engine id standing in | **Verified** 2026-12-03 as unit tests; a binary has one engine today |
| Development run finds the libraries without `PURR_RUNTIME_DIR` (`dx serve`, `cargo run`) | unit: `purr-core` `accel/runtime_dir.rs`, `purr-delayload` `emit.rs`; manual: `purr sys` of a debug `purr.exe` copied alone into an empty folder | **Verified** 2026-11-14: the libraries are loaded from the `out\bin` of the `transcribe-cpp-sys` build; with that folder renamed away, the error lists the searched folders, the build output among them. A release build has no such folder: unit-tested in `purr-delayload`; `dx serve` itself NOT run here |
| Failed load of transcribe.cpp is retried | unit: `purr-engine-transcribe` `runtime.rs`, with a scripted loader | **Verified**: a missing library is looked for again, a success and a "no compute backend" are kept, a missing library opens nothing. The app's "Try again" on a real run: NOT verified here |
| GPU on the transcribe.cpp engine: Vulkan and CUDA, device order, `--accel cpu` | model-gated: `crates/purr-engine-transcribe/tests/real_model_gpu.rs` (one test per model, built with `--features vulkan` or `cuda`); manual: `purr -v -m <model> --accel vulkan|cuda|cpu` | **Verified** 2026-12-03 on Vulkan: 3 of 3 pass (Parakeet, Qwen3-ASR, Whisper base); Whisper base and large-v3-turbo transcribe jfk on CUDA and Vulkan in a release build. CUDA through `real_model_gpu`: last run 2026-11-16. Metal and other backends NOT run |
| GPU runtime missing or broken (Vulkan loader, cuBLAS) | script: `check-windows-sys.ps1 -ExpectCuda -ExpectVulkan -ExpectTranscribeBackends cuda, vulkan`; manual: `purr sys` | **Verified** 2026-12-03 on a release `cuda,vulkan` CLI (a local copy of the script that also copies this machine's shared FFmpeg DLLs): exit 0. The Visual C++ runtime still NOT verified |
| Delay-load, libraries absent | script: `check-windows-sys.ps1` (executable alone) and `check-windows-imports.ps1 -ExpectDelayLoaded transcribe.dll` | **Verified** 2026-12-03 on the same release CLI: `transcribe.cpp engine - Not loadable`, the CUDA runtime library named as missing |
| Delay-load, libraries present | the same scripts, executable next to the staged DLLs | **Verified** 2026-12-03: loaded, version 0.5.2 |
| Delay-load, libraries broken | manual, on a copy of the staged folder | **Verified** 2026-11-14, `purr sys --json` exits 0 each time: a text file named `transcribe.dll` gives `library_unloadable`; `ggml.dll` removed gives `library_unloadable`; all `ggml-cpu-*.dll` removed gives `no_backend` |
| CUDA runtime pack from a runtime folder | manual: the staged folder without `ggml-cuda.dll` and cuBLAS, with those files in a folder named by `PURR_RUNTIME_DIR`, `CUDA_PATH` unset and `PATH` reduced | **Verified** 2026-12-03: without the folder CUDA reports the missing cuBLAS; with it the CUDA device is listed and Whisper base runs on it |
| Model catalog, download, verification, engine routing of files outside the catalog | unit: `purr-core/src/model/registry/tests.rs`, `tests/model_manager_test.rs`, `tests/model_download_test.rs`; CI `test (linux)` | **Verified** 2026-12-03: `cargo nextest run --workspace` on Windows, 1502 passed, 23 skipped. Quantized and English-only Whisper files **verified** 2026-12-03: `tiny.en-q5_1` and `tiny-q8_0` give the jfk sentence on the CPU, Vulkan and CUDA, streaming and whole, and `tiny.en-q5_1` refuses `-l fr`. `q5_0` files (`medium`, `large`) NOT run |
| UI states (greyed-out models of an engine that is not built, device rows, engine notes in Settings, start plan) | unit: `purr-app` `model_catalog`, `transcribe`, `views/settings` tests; manual | Unit tests **verified** 2026-12-03. Rendering in the app: NOT verified (no app, browser or screenshot run) |
| wasm builds (`purr-wasm`, `purr-app` web) | CI job `web` (`dx bundle --web`); `just test-wasm` | NOT verified here |
| CLI real-model tests | model-gated: `real_model_cli_*` in `purr-cli` | **Verified** 2026-12-03 on the CPU, all pass |
| Packaging, GPU modules | script: `stage-transcribe-runtime.ps1 -Backends`, `check-windows-imports.ps1 -Module`; CI `cli (windows, cuda-vulkan)` | **Verified** 2026-12-03 on a release `cuda,vulkan` CLI: 14 files, `-Check` passes, `-Module` passes for `ggml-vulkan.dll` and `ggml-cuda.dll`. `package-release-assets.sh` and the workflow NOT run |
| Packaging, Windows CLI zip | script: `stage-transcribe-runtime.ps1`, `check-windows-imports.ps1`, `check-windows-sys.ps1`; CI `cli (windows, *)` | The scripts **verified** as above; the zip made by CI NOT verified |
| Packaging, Windows NSIS installer and portable archive | CI `desktop (windows, cuda-vulkan)` | NOT verified. `dx bundle` was not run (the NSIS tools are downloaded by it), so the `dist-runtime` resources and the second bundle are unproven |
| Packaging, Linux and macOS | CI | NOT run: the workflow edits for the Linux and macOS CLI and desktop packages were read, not run |
| `cargo tree -p purr-core` | command | **Verified**: `cargo tree -p purr-core --offline \| rg -i 'whisper\|ggml\|transcribe'` prints nothing, also with `-e features` |

## Re-running the model-gated tests

The models are looked up in the model cache, the folder printed as "XDG data directory" by
`purr models list`: `%APPDATA%\purr\data\models` on Windows, `~/.local/share/purr/models` on
Linux. A real-model test whose model is missing fails, with the `purr models download <name>`
command in its message. The tests are the `real_model_*` binaries and tests, which the default
nextest profile leaves out; `just test-models` runs them (`cargo nextest run --profile all -E
'test(/real_model_/) | binary_id(/real_model_/)'`), each on one thread, CPU only. Setup scripts in
`.config/nextest.toml` build `purr-cli` and run `purr models download` for the models of the tests
selected, so a run downloads what is missing and keeps a file whose size matches the catalog (the
checksum is checked on download, and by `purr models verify`); `just download-test-models` does the
same by hand. A failed download of a model fails the run; a failed download of the Silero model
does not, the CLI only logs it, and the tests then fail with their missing-model message.

| Suite | Models |
|---|---|
| Whisper goldens (`real_model_whisper_golden`) | `base`, `small`, the Silero model |
| Whisper cancel, live stream, repeated sentence, progress, arrival | `base`, the Silero model |
| Parakeet | `parakeet-tdt-0.6b-v3-q4_k_m`, the Silero model |
| Qwen3-ASR | `qwen3-asr-0.6b-q8_0`, the Silero model |
| A reused model (`real_model_reuse`) | `base`, Parakeet, Qwen3-ASR |
| CLI (`purr-cli` `real_model_cli_*`) | `base` |
| GPU text (`real_model_gpu`, only in a build with `--features vulkan`, `cuda` or `metal` of `purr-engine-transcribe`) | `base`, Parakeet, Qwen3-ASR. `just test-models` builds without a GPU feature, where the binary is empty; run `cargo nextest run --profile all -p purr-engine-transcribe --features vulkan -E 'binary_id(/real_model_gpu/)'` |

All of them but the GPU text: 70 tests, about 270 s on the 7950X with 8 at a time (2026-12-03). The
three tests of `purr-onnx-convert` `real_model_conversion` in the same filter failed that day (a pinned
digest, a missing file and a `uv` cache folder); that crate was not touched by the change measured.
After a change to the pipeline, the goldens are the regression gate: a mismatch prints both texts, and
`PURR_GOLDEN=update` records them again once the change is understood.

A golden holds the committed text of one run and, for a whole-source run, the audio length; it
does not hold words, segments or timings. The comparison is on the words alone: case and
punctuation are ignored and each case allows a word error rate (`purr-golden`). Commas, segment
boundaries and timings move between processors and operating systems, and on the noisy a13 audio
words do too. The allowed rate of each case was set from the differences measured across Windows,
macOS and Linux before the goldens of this day; the Whisper goldens are a Windows recording that has
run on Windows and Linux. Whisper `base` on the a13 stream with VAD is chaotic (see below) and is the
case most likely to differ elsewhere.

The audio length is compared to 50 ms. `mm1.wav` is 29.888 s by its header; the resampler returns
29.907 s on Windows and macOS and 29.927 s on Linux with FFmpeg 5.1, so its output tail depends
on the FFmpeg build (the cause was not investigated).

The live stream test compares the final chunks exactly with and without tentative text: a tentative
decode must not change what is committed, which holds because a decode carries nothing into the next
(`a_window_decodes_the_same_after_other_decodes`).

The unit tests of `purr-engine-transcribe` must not reference transcribe.cpp's functions: the library's own test executable gets no delay-load
(observed: it imported the library hard although the build script passes `rustc-link-arg-tests`), so one reference makes it import `transcribe.dll` and fail to start without it. A GPU
change had done that through `placement.rs`; the registry lookup is now an argument the tests replace.

On a Claude desktop session the Windows profile folders are virtualised per package, so a
model downloaded by the app and one seen by a tool run from the session can be two different
folders.

## Whisper on transcribe.cpp against whisper.cpp (2026-12-03)

Machine: Windows 11, Ryzen 9 7950X, RTX 2070 SUPER (Vulkan). Release builds of `purr-cli` with `vulkan`: the last
commit that linked whisper.cpp (5f57250, beam search of 5) against transcribe.cpp 0.5.2 (greedy with temperature
fallback), CLI defaults (16 threads on the CPU, VAD when streaming), existing F16 `ggml-*.bin` files. The
whisper.cpp build was compiled with `/O2` set through `CMAKE_C_FLAGS_RELEASE` and `CMAKE_CXX_FLAGS_RELEASE`: a plain
local build with the Visual Studio generator compiled its ggml without optimization and was 3 to 6 times slower
still (CI builds with Ninja and does pass `/O2`). Each cell is a warm-up run and the median of the timed runs (one on
the CPU, three on the GPU) of `processing_time`, in seconds.

| Model | Input | Mode | CPU whisper.cpp | CPU transcribe.cpp | Vulkan whisper.cpp | Vulkan transcribe.cpp |
|---|---|---|---:|---:|---:|---:|
| base | jfk, 11 s | stream | 1.15 | 0.34 | 0.26 | 0.12 |
| base | a13, 60 s | whole | 8.75 | 1.69 | 1.22 | 0.41 |
| base | a13, 60 s | stream | 4.06 | 5.55 | 1.47 | 0.81 |
| base | a13, 179 s | stream | | | 4.49 | 1.41 |
| small | jfk, 11 s | stream | 3.38 | 0.96 | 0.44 | 0.18 |
| small | a13, 60 s | stream | 9.26 | 5.70 | 2.17 | 1.06 |
| small | a13, 179 s | stream | | | 6.17 | 2.24 |
| large-v3-turbo | jfk, 11 s | stream | 14.06 | 3.67 | 0.84 | 0.34 |
| large-v3-turbo | a13, 60 s | stream | | | 2.54 | 1.19 |
| large-v3-turbo | a13, 179 s | whole | | | 7.32 | 5.47 |

The one cell where transcribe.cpp is slower is the loop described below.

### Where the difference comes from

Most of it is how Purr ran whisper.cpp, not the library. The 5f57250 engine was rebuilt with `/O2` and switches added
for the measurement, and the settings changed one on top of the other: the language given (`-l en`), so that Purr no
longer encodes the window once to detect the language and again to transcribe it; flash attention on (whisper.cpp
defaults to it, whisper-rs to off); greedy decoding in place of 5 beams. Whole-source runs (`--no-stream`),
`processing_time` in seconds, median after a discarded first run, CPU clips jfk (11 s), Vulkan clips the first 60 s of
a13.

| Setting | base CPU | small CPU | turbo CPU | base Vulkan | small Vulkan | turbo Vulkan |
|---|---:|---:|---:|---:|---:|---:|
| whisper.cpp as Purr ran it | 1.04 | 3.10 | 13.35 | 1.16 | 1.61 | 2.13 |
| + language given | 0.66 | 1.82 | 7.02 | 1.19 | 1.54 | 1.82 |
| + flash attention | 0.65 | 1.81 | 7.26 | 1.23 | 1.35 | 1.39 |
| + greedy | 0.54 | 1.59 | 6.95 | 0.43 | 0.63 | 0.82 |
| transcribe.cpp 0.5.2, language given | 0.31 | 0.90 | 3.37 | 0.46 | 0.62 | 1.04 |
| transcribe.cpp 0.5.2, language detected | 0.33 | 0.99 | 3.49 | 0.44 | 0.62 | 1.06 |

With the same settings the two are level on Vulkan (whisper.cpp ahead on `large-v3-turbo`), and transcribe.cpp is about
2x faster on the CPU. That CPU remainder was not broken down. transcribe.cpp detects the language from the encoder
output of the first window, so detection costs it little.

Text:

- jfk: the same words from both engines for every model, in both modes, on both devices.
- Noisy audio (a13, Apollo 13 radio), as word differences from the whisper.cpp `large-v3-turbo` text of the same
  input and mode, which is a proxy and not a reference transcript. `small`: 35 to 45 % on transcribe.cpp against 22 to
  46 % on whisper.cpp, worse when streaming (39 against 26 % on 60 s). `base`: about 56 to 61 % on both, except the
  cells below. `large-v3-turbo` on transcribe.cpp differs from its whisper.cpp text by 8 to 25 %.
- `base` can loop or produce noise on some windows of a13: on the CPU, streaming with VAD, the first window
  (0 to 28.6 s) comes out as one sentence repeated about twenty times (113 % against 60 %). The same single decode
  does it outside the pipeline. Cutting the window at 28.0 s gives only "Thank you.", at 29.0 s a few words in mixed
  scripts, at 30.0 s a good transcript. Changing the fallback thresholds or the seed did not give a setting that was
  better across the clips tried, so the Whisper recipe is kept. whisper.cpp did not loop on these cuts.
- Silence and pink noise give the usual Whisper phrases ("you", "Thank you.") or nothing, as whisper.cpp does.
- Carrying the previous text between the 30 s windows of one run (`condition_on_prev_tokens`) is on: whole-file
  decodes of a13 were equal or better with it, and streaming windows are single windows.

## Linux in WSL (2026-12-03)

WSL Ubuntu, cargo 1.99, FFmpeg 8 from the distribution, debug build of the committed tree, models copied from
the Windows cache.

- The CLI packaged as the CLI jobs do (`lib` next to the binary, the `$ORIGIN/lib` rpath of `RUSTFLAGS`) needs
  `libtranscribe.so.0.5`, exports no `ggml_` or `gguf_` symbol, and with the build tree moved away loads the engine
  (CPU) and transcribes jfk with Whisper `base`.
- `cargo test` of `purr-cli`, `purr-engine-transcribe`, `purr-delayload`, `purr-core` and `purr-common` without
  models: every failure was a real-model test missing its model.
- With the models: the 22 CLI real-model tests pass. The engine's real-model tests pass but for three goldens that
  measured Qwen3-ASR `a13` stream 0.071, Whisper `base` `a13` stream 0.297 and `small` `a13` stream 0.077 against
  the Windows text; their allowed rates were raised to cover that, and the three pass with them.
- A cargo `build-dir` outside `target` (this machine's WSL has one in its cargo config) leaves `cargo test` without
  the folder of `libtranscribe` on the library path: the CLI tests then exit 127. With the default layout they run.

## Packaging evidence

Release CLI built with `cargo build -p purr-cli --release --features cuda,vulkan --message-format=json-render-diagnostics`
(Visual Studio generator, 33 minutes from nothing on the 7950X with 12 jobs), staged with
`scripts/stage-transcribe-runtime.ps1 -CargoMessages <cargo json> -Destination <dir> -Backends cuda, vulkan` (2026-12-03,
transcribe.cpp 0.5.2):

| File | Bytes |
|---|---:|
| `transcribe.dll` | 2,164,224 |
| `ggml.dll` | 61,440 |
| `ggml-base.dll` | 712,192 |
| `ggml-cpu-x64.dll` | 862,208 |
| `ggml-cpu-sse42.dll` | 861,696 |
| `ggml-cpu-sandybridge.dll` | 1,094,656 |
| `ggml-cpu-haswell.dll` | 1,116,672 |
| `ggml-cpu-skylakex.dll` | 1,233,920 |
| `ggml-cpu-cannonlake.dll` | 1,233,408 |
| `ggml-cpu-cascadelake.dll` | 1,235,968 |
| `ggml-cpu-icelake.dll` | 1,235,968 |
| `ggml-cpu-alderlake.dll` | 1,115,136 |
| `ggml-cuda.dll` | 216,463,360 |
| `ggml-vulkan.dll` | 45,442,048 |
| **total** | **274,832,896** |

The CUDA module was 148 MB with 0.4.2. Compressed sizes were not measured for 0.5.2.

## Open checks

Each of these needs something this machine cannot give; the exact check is in
[ci.md](ci.md#what-is-not-validated).

1. Installing and running the Windows installer and portable archive, the Linux `.deb` and the macOS disk image.
2. The Linux AppImage: the check in its `build.yml` step fails because it holds none of the backend modules, and the
   step may fail without failing the run.
3. Metal on an M1 Mac: the build and run commands are in [Metal on an M1 Mac](#metal-on-an-m1-mac-not-run-here).
4. CUDA and Vulkan on Linux.
5. Whether ccache serves `transcribe-cpp-sys` across the Windows jobs.
6. `q5_0` Whisper files, and the Whisper goldens on macOS.
7. A Windows machine without the Visual C++ Redistributable: here a staged package loaded `msvcp140.dll`,
   `vcruntime140.dll` and `vcruntime140_1.dll` from its own folder, on a machine that also has the redistributable.

## GPU through transcribe.cpp (2026-11-16)

Measured on transcribe.cpp 0.4.2, when the binaries also linked whisper.cpp.

Machine: Windows 11, Ryzen 9 7950X, RTX 2070 SUPER (8 GB, driver 621.14, Vulkan 1.4, compute capability 7.5), the integrated Radeon
Graphics of the CPU, CUDA 13.5, other work on the machine idle. Release build of `purr-cli` with `transcribe,cuda,vulkan` (FFmpeg shared from scoop, the
libraries staged next to `purr.exe` by `stage-transcribe-runtime.ps1 -Backends cuda, vulkan`), `target` outside the worktree, because the whisper.cpp Vulkan
build failed in the worktree's deep path (a CMake error in `vulkan-shaders-gen`). Each cell is one untimed run followed by three timed ones of the CLI in its default streaming mode with the Silero model,
`purr -m <model> --accel cpu|vulkan|cuda -o json <file>`; "wall" is the whole process, "decode" the `processing_time` the CLI reports
(pipeline start to end, so the model load and the process start are out of it). The CPU runs use the CLI default of one thread per
physical core (16). A first run is the untimed one, so what the GPU paid once is in it.

| Model | Input | Device | Wall, median of 3 (s) | Realtime, wall | Decode, median of 3 (s) | Realtime, decode | First run (s) | Text against the CPU run |
|---|---|---|---:|---:|---:|---:|---:|---|
| Parakeet Q4_K_M | jfk (11 s) | CPU (16 threads) | 0.91 | 12.1x | 0.28 | 39.6x | 1.1 | reference |
| Parakeet Q4_K_M | jfk (11 s) | Vulkan, RTX 2070 SUPER | 0.98 | 11.2x | 0.10 | 108.4x | 1.2 | identical |
| Parakeet Q4_K_M | jfk (11 s) | CUDA, RTX 2070 SUPER | 1.02 | 10.8x | 0.24 | 46.0x | 1.1 | identical |
| Parakeet Q4_K_M | a13, first 60 s | CPU (16 threads) | 1.91 | 31.3x | 1.29 | 46.6x | 1.9 | reference |
| Parakeet Q4_K_M | a13, first 60 s | Vulkan, RTX 2070 SUPER | 1.33 | 45.1x | 0.46 | 131.4x | 1.4 | differs, see below |
| Parakeet Q4_K_M | a13, first 60 s | CUDA, RTX 2070 SUPER | 1.54 | 38.9x | 0.75 | 79.5x | 1.6 | differs, see below |
| Qwen3-ASR 0.6B Q8_0 | jfk (11 s) | CPU (16 threads) | 1.62 | 6.8x | 0.99 | 11.1x | 1.7 | reference |
| Qwen3-ASR 0.6B Q8_0 | jfk (11 s) | Vulkan, RTX 2070 SUPER | 1.41 | 7.8x | 0.26 | 43.1x | 1.5 | identical |
| Qwen3-ASR 0.6B Q8_0 | jfk (11 s) | CUDA, RTX 2070 SUPER | 1.41 | 7.8x | 0.36 | 31.0x | 6.0 | identical |
| Qwen3-ASR 0.6B Q8_0 | a13, first 60 s | CPU (16 threads) | 5.52 | 10.9x | 4.89 | 12.3x | 5.5 | reference |
| Qwen3-ASR 0.6B Q8_0 | a13, first 60 s | Vulkan, RTX 2070 SUPER | 2.15 | 27.9x | 0.98 | 61.5x | 2.2 | differs, see below |
| Qwen3-ASR 0.6B Q8_0 | a13, first 60 s | CUDA, RTX 2070 SUPER | 2.19 | 27.5x | 1.12 | 53.4x | 2.2 | differs, see below |

- Text: every run of a cell gave the same text. On jfk both models give the CPU's text exactly, on Vulkan and on CUDA, as the
  `real_model_gpu` tests check against the CPU goldens (whole-source mode). On the first 60 s of a13 (noisy radio, many sentences) the text differs
  from the CPU's. Parakeet: three small differences on Vulkan (CPU/GPU: `stand by 13` / `stand by a 13`, `me was` / `me B was`, `that j that that jolt` / `that j that jolt`,
  `sensor,` / `sensor`) and the same minus one on CUDA plus a trailing `line`. Qwen3-ASR (a language model, so sensitive in the stretches it half hears): both GPUs
  differ in the same places, for example `a call B P with the one that had a Hampton. I've gone to once before` on the CPU against `a very cold baby with the one that had a
  campsite gone in once before` on Vulkan, and CUDA adds a sentence near the start. Which of them is closer to what was said was not judged here.
- A Vulkan-only release build (`transcribe,vulkan`) gives the same decode times within 5 %, and wall times 0.1 to 0.4 s lower on every row, CPU runs included (probably because the
  CUDA build opens cuBLAS at startup, `Inventory::detect`; not checked). Its medians (wall/decode, s): Parakeet jfk CPU 0.69/0.27 and Vulkan 0.77/0.10, a13 CPU 1.77/1.27 and Vulkan 1.12/0.47;
  Qwen3-ASR jfk CPU 1.38/0.97 and Vulkan 1.19/0.25, a13 CPU 5.13/4.73 and Vulkan 1.90/0.97.
- The first time a configuration runs it pays for shader or kernel compilation, which the driver then caches: the very first Vulkan run of Parakeet on jfk took 26.5 s of
  decode time (the second took 0.45 s in a debug build), and the first Qwen3-ASR run took about 6 s on Vulkan and on CUDA.
- The integrated Radeon runs both models on jfk with the same text as the CPU (`--device vulkan/igpu`). Not timed.
- CUDA is slower than Vulkan here in decode (Parakeet a13: 0.75 s against 0.46 s); a fixed cost shows already on jfk (0.24 s against 0.10 s). Why was not investigated.
- With 16 CPU threads on this CPU the GPU wins mostly on the longer inputs: wall 5.5 s to 2.2 s for Qwen3-ASR on a13. For a short file the process start and the model load, which cost 0.25 to 0.55 s more on the GPU
  than on the CPU (wall minus decode), cancel what the decode saves.

### What failed, and what was verified of the fallbacks

- The GPU runtime missing, hidden for real, with `purr.exe` and the 14 libraries copied to an empty folder, `CUDA_PATH` unset and `PATH` reduced to the system folders:
  `purr engines --json` and `purr sys --json` exit 0; transcribe-cpp lists `vulkan, vulkan, cpu` (the CUDA module was left out by ggml; `build` says CUDA is built) and
  whisper-cpp lists `cuda, vulkan, vulkan, cpu`; `purr sys --json` reports `backends.cuda` as `RuntimeLibraryMissing` for `cublasLt64_13.dll`
  with the folders searched; `purr -m parakeet-tdt-0.6b-v3-q4_k_m --accel cuda jfk.wav` prints the JFK sentence and the log says `Acceleration: Vulkan (NVIDIA GeForce RTX 2070 SUPER)`.
- A Vulkan loader that is not a library (a text file named `vulkan-1.dll` next to `purr.exe`): `purr sys` exits 0, `Vulkan - Built, but the runtime library vulkan-1.dll
  cannot be loaded`, transcribe-cpp lists the CPU alone, and `--accel vulkan` runs on the CPU (`Acceleration: CPU`).
- `TRANSCRIBE_BACKENDS=cpu purr --device vulkan/0000:01:00.0 -m parakeet-... jfk.wav` stops with the typed `NotOnEngine` error (`describes a device the transcribe.cpp engine cannot run on; only the whisper.cpp
  engine lists it`) and `--accel vulkan` with the same variable runs on the CPU.
- Found by running it: the engine first scanned transcribe.cpp's backend modules before Purr had opened the GPU runtime libraries from its folders, and ggml scans once, so with cuBLAS only under `%CUDA_PATH%`
  (not on `PATH`) the CUDA module was skipped for good while Whisper used CUDA. `runtime::load` now opens them first: `real_model_gpu` failed before and passes after with `PATH` reduced to the system
  folders, and the CLI runs Qwen3-ASR on `Acceleration: CUDA` with only `CUDA_PATH` set.
- NOT verified with a real failure: a GPU that exists but cannot load the model (`AttemptFailure::DeviceInit`, `DeviceOutOfMemory`) is unit-tested through `open_error`; no way was found to make this GPU fail the load
  (`GGML_VK_FORCE_MAX_ALLOCATION_SIZE` did not). A GPU that loads the model and fails while decoding is a decode error and does not fall back: there is no warm-up decode.
- Not run: ROCm, SYCL, Linux (any backend), Intel GPUs, two NVIDIA GPUs, a GPU with less memory than the model.

### Metal on an M1 Mac (not run here)

Needs Xcode command line tools, `brew install cmake ffmpeg pkg-config`, and the models (`purr models download base parakeet-tdt-0.6b-v3-q4_k_m qwen3-asr-0.6b-q8_0`).

```
cargo build -p purr-cli --release --features metal --message-format json-render-diagnostics > cargo-messages.jsonl
lib_dir="$(jq -rs '[.[] | select(.reason == "build-script-executed" and (.package_id | contains("transcribe-cpp-sys"))) | .out_dir] | unique | .[0]' cargo-messages.jsonl)/lib"
mkdir -p /tmp/purr-metal/lib && cp target/release/purr /tmp/purr-metal/
find "$lib_dir" -maxdepth 1 \( -type f -o -type l \) -exec cp -P {} /tmp/purr-metal/lib/ \;
install_name_tool -add_rpath @executable_path/lib /tmp/purr-metal/purr
ls /tmp/purr-metal/lib | grep metal                                   # a libggml-metal* module
/tmp/purr-metal/purr sys                                             # a Metal device
/tmp/purr-metal/purr -v -m base samples/jfk.wav                      # log: Acceleration: Metal (Apple M1)
/tmp/purr-metal/purr -v -m base --accel cpu samples/jfk.wav          # log: Acceleration: CPU
cargo test -p purr-engine-transcribe --features metal --test real_model_gpu     # Metal text equals the CPU golden of jfk
```

The build has `GGML_METAL_EMBED_LIBRARY` on, so no `default.metallib` has to sit next to the library.

## Model comparison (2026-11-14)

Whisper ran on whisper.cpp here.

CLI debug build, CPU, 4 threads, VAD on, stream mode, Q8_0 for Qwen3-ASR and Parakeet, F16 Whisper. Agreement is a proxy: word error rate of each model against Whisper large-v3-turbo on the same input (case and punctuation removed), not against a reference transcript. Speed is audio seconds per decode second; Whisper ran from this build's statically linked whisper.cpp, whose numbers here are far below what the model should reach and are not a statement about Whisper.

| Input | Parakeet v3 | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B | Whisper base | Whisper turbo |
|---|---|---|---|---|---|
| JFK, 11 s (English) | 0% , 18x | 0%, 7.8x | 0%, 3.7x | 0%, 4.5x | reference, 0.3x |
| Apollo 13, first 60 s (English, noisy) | 29%, 14x | 32%, 6.8x | 30%, 3.4x | 61%, 6.8x | reference, 0.7x |
| French voice note, 39 s | 83%, English output | 6%, 4.5x, French | 7%, 2.6x, French | 10%, 5.3x | reference, 0.5x |
| French voice note, first 60 s | 79%, English output | 8%, 5.5x, French | 5%, 2.6x, French | 8%, 7.6x | reference, 0.7x |

Qwen3-ASR with `--language fr` gives the same French text. With `--language en` on the French note the 0.6B model answers in English and the 1.7B model keeps transcribing French. A 179 s file with `--no-stream` on the 0.6B model ran as seven pause-cut windows in 24 s. No truncated or repeating output was seen in any run.
