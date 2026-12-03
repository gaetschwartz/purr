# Whisper UI

A high-performance audio transcription tool built with Rust, running OpenAI's Whisper and other speech recognition models with transcribe.cpp, and FFmpeg for audio processing.

## Features

- 🚀 **High Performance**: Built with Rust for maximum performance
- 🎯 **GPU Acceleration**: CUDA, Vulkan and Metal for faster transcription
- 🎵 **Multiple Audio Formats**: Supports MP3, WAV, FLAC, M4A, and more via FFmpeg
- 🌍 **Multi-language**: Support for 99+ languages with auto-detection
- 📝 **Multiple Output Formats**: Text, JSON, and SRT subtitle formats
- ⚡ **Async Processing**: Non-blocking audio processing and transcription
- 🔧 **Configurable**: Extensive configuration options for fine-tuning

## Architecture

The project consists of these crates:

- **`purr-core`**: Core library with transcription functionality
- **`purr-cli`**: Command-line interface using the core library
- **`purr-app`**: The Dioxus interface shared by the desktop app and the browser build (see `crates/purr-app/README.md`)
- **`purr-onnx-convert`**: Streaming ONNX rewrite run at browser install time (see `docs/architecture/web-models.md`)
- **`purr-wasm`**: The browser platform: transcription with transformers.js in a worker, on WebGPU or on the CPU through WebAssembly, and IndexedDB storage
- **`purr-common`**: Types shared by the desktop and the browser, the `Platform` trait and the settings

## Prerequisites

### System Dependencies

#### Windows
```powershell
# Install FFmpeg (using Chocolatey)
choco install ffmpeg

# Or download from: https://ffmpeg.org/download.html
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install ffmpeg libavformat-dev libavcodec-dev libavutil-dev libswresample-dev pkg-config
```

#### macOS
```bash
brew install ffmpeg pkg-config
```

### Whisper Model

You'll need a Whisper model file. Download from the official repository:

```bash
# Create models directory
mkdir models

# Download base English model (39 MB)
curl -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin" -o models/ggml-base.en.bin

# Or download base multilingual model (142 MB)
curl -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin" -o models/ggml-base.bin
```

Available models:
- `tiny.en` / `tiny` - 39 MB / 39 MB
- `base.en` / `base` - 142 MB / 142 MB  
- `small.en` / `small` - 466 MB / 466 MB
- `medium.en` / `medium` - 1.5 GB / 1.5 GB
- `large-v1` / `large-v2` / `large-v3` - 2.9 GB

Whisper models give times for each segment, not for each word, and no word scores.

### Parakeet models

Purr also runs NVIDIA Parakeet TDT v3 through
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), on the CPU or, in a build with the `vulkan`, `cuda` or `metal` feature, on the GPU. It transcribes 25
European languages (Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French,
German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian,
Russian, Slovak, Slovenian, Spanish, Swedish, Ukrainian), finds the language itself and does not
report it, so `--language` is checked against that list (an unlisted language is an error) and
then warned about and not passed on, and transcripts and History show no language. It times every word and
scores it, and does not translate. `purr models download <id>` fetches one of:

- `parakeet-tdt-0.6b-v3` - F16, 1.26 GB
- `parakeet-tdt-0.6b-v3-q8_0` - Q8_0, 740 MB
- `parakeet-tdt-0.6b-v3-q4_k_m` - Q4_K_M, 485 MB

## Model licenses

| Models | License | Credit |
| --- | --- | --- |
| Whisper (`tiny` to `large-v3-turbo`) | MIT | [OpenAI](https://github.com/openai/whisper) |
| Parakeet TDT v3 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [NVIDIA parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), converted to GGUF by [handy-computer](https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf) for transcribe.cpp; the quantized files store the weights at reduced numeric precision, and nothing was retrained |

`purr models info <id>` prints the license and credit for a model. The app lists the credit under
the Models section of its Licenses page.

## Installation

### Building from Source

```bash
# Clone the repository
git clone <repository-url>
cd purr

# Build the project
cargo build --release

# The binary will be at target/release/purr. On Linux and macOS it needs the
# transcribe.cpp libraries of the build, see docs/architecture/runtime-libraries.md
```

### Running Tests

```bash
# Run all tests
cargo test

# Run tests with verbose output
cargo test -- --nocapture

# Run only core library tests
cargo test -p purr-core

# Run only CLI tests
cargo test -p purr-cli
```

## Usage

### Basic Usage

```bash
# Transcribe an audio file
./target/release/purr audio.wav

# Specify a model
./target/release/purr audio.mp3 --model models/ggml-base.en.bin

# Specify language
./target/release/purr audio.wav --language en
```

### Advanced Usage

```bash
# JSON output with timestamps
./target/release/purr audio.wav --output json --timestamps

# SRT subtitle format
./target/release/purr audio.wav --output srt

# JSON with every word: its text, start and end in seconds, and score (the probability of
# its least certain token, 0 to 1)
./target/release/purr audio.wav --output json --word-timestamps

# On a terminal, progress bars follow the audio; turn them off with
./target/release/purr audio.wav --no-progress

# Disable GPU acceleration (same as --accel cpu)
./target/release/purr audio.wav --no-gpu

# Try a backend's devices first; the other devices and the CPU stay as fallbacks
./target/release/purr audio.wav --accel vulkan

# Change which backends are tried first
./target/release/purr audio.wav --accel-priority vulkan,cuda

# Start on one device: the index `purr sys` prints, or backend, type and device id tokens
./target/release/purr audio.wav --device 2
./target/release/purr audio.wav --device vulkan/igpu
./target/release/purr audio.wav --device cuda/0000:01:00.0

# Set number of threads
./target/release/purr audio.wav --threads 4

# Verbose output
./target/release/purr audio.wav --verbose

# All options combined
./target/release/purr audio.wav \\
  --model models/ggml-base.en.bin \\
  --language en \\
  --output json \\
  --timestamps \\
  --threads 8 \\
  --verbose
```

The CLI prints only final text: it never asks the core for tentative text (the uncommitted end of
the transcript that the desktop app can show early), and would skip any it received.

### CLI Options

```
Usage: purr-cli [OPTIONS] <AUDIO_FILE>

Arguments:
  <AUDIO_FILE>  Path to the audio file to transcribe

Options:
  -m, --model <MODEL>              Path to a model file, or the id of a model from `models list --available`
  -l, --language <LANGUAGE>        Spoken language: a name (french), code (fr) or tag (pt-BR);
                                   detected when omitted
      --accel <BACKEND>            Backend to try first; the others stay as fallbacks
                                   (`cpu`: the CPU alone, `auto`: the usual order)
      --accel-priority <BACKENDS>  Backends to try first, best first, comma separated (e.g. vulkan,cuda)
      --device <DEVICE>            Device to try first: an index from `purr sys` (2) or
                                   BACKEND/TYPE/ID tokens (vulkan/igpu, cuda/0000:01:00.0)
      --no-gpu                     Disable GPU acceleration (same as --accel cpu)
  -t, --threads <THREADS>          Number of threads to use (default: one per physical core)
  -o, --output <OUTPUT>            Output format [default: text] [possible values: text, json, srt]
      --timestamps                 Include timestamps in output (text format only)
      --word-timestamps            Add each word's start, end and score to --output json
      --no-progress                Do not draw progress bars (they only appear on a terminal)
  -v, --verbose                    Verbose output
  -h, --help                       Print help
  -V, --version                    Print version
```

## Library Usage

You can also use the core library in your own Rust projects:

```toml
[dependencies]
purr-core = { path = "path/to/purr-core" }
purr-engine-transcribe = { path = "path/to/purr-engine-transcribe" }
tokio = { version = "1.0", features = ["full"] }
```

```rust
use std::{path::PathBuf, sync::Arc};

use purr_core::{
    config::{ModelRef, RunConfig, Windowing},
    engine::Engine,
    pipeline::{result::collect, run::{Input, transcribe}},
};
use purr_engine_transcribe::engine::TranscribeEngine;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engines: Vec<Arc<dyn Engine>> = vec![Arc::new(TranscribeEngine)];
    let model = purr_core::ModelManager::new()?.reference(PathBuf::from("ggml-base.bin")).await?;
    let config = RunConfig::new()
        .with_language("en".parse()?)
        .with_threads(4)
        .with_windowing(Windowing::Whole);

    let transcription = transcribe(Input::File("audio.wav".into()), config, &model, &engines).await?;
    let result = collect(transcription).await?;

    println!("Transcription: {}", result.text);
    println!("Duration: {:.2}s", result.audio_duration);
    println!("Processing time: {:.2}s", result.processing_time);

    Ok(())
}
```

## Performance Tips

1. **GPU Acceleration**: Enable GPU acceleration for significantly faster processing
2. **Model Selection**: Use smaller models (tiny, base) for faster processing, larger models (large) for better accuracy
3. **Threading**: Set `--threads` to match your CPU cores for optimal performance
4. **Audio Format**: WAV files typically process faster than compressed formats

## Troubleshooting

### Common Issues

1. **FFmpeg not found**: Ensure FFmpeg is installed and in your PATH
2. **Model not found**: Download a Whisper model or specify the correct path
3. **GPU errors**: Try using `--no-gpu` flag to disable GPU acceleration
4. **Out of memory**: Use a smaller model or disable GPU acceleration

### Performance Monitoring

Use the `--verbose` flag to see detailed performance information:

```bash
./target/release/purr audio.wav --verbose
```

This shows:
- Audio duration
- Processing time  
- Real-time factor (processing_time / audio_duration)
- Number of segments
- GPU acceleration status

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run `cargo test`
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) - The original Whisper model
- [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) - the inference engine
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) - the format of the Whisper model files
- [NVIDIA Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (CC BY 4.0)
- [FFmpeg](https://ffmpeg.org/) - Audio processing
