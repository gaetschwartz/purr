//! transcribe.cpp, through its Rust bindings, as a Purr speech recognition engine.
//!
//! [`engine::TranscribeEngine`] is the whole surface the pipeline needs. It runs the models
//! transcribe.cpp supports, such as Whisper, NVIDIA Parakeet and Qwen3-ASR, on the processor or
//! on a GPU.

mod build_info;
mod decoder;
mod devices;
pub mod engine;
mod error;
mod family;
mod languages;
mod logging;
mod placement;
pub mod runtime;
mod transcript;
mod vad;

pub const PKG_NAME: &str = env!("CARGO_PKG_NAME");
