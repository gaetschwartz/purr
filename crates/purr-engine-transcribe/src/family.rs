//! The run options a model family needs beyond the ones every model takes.

use transcribe_cpp::{ExtSlot, Model, RunExtension, WhisperRunOptions, sys};

/// Seeds the sampler of Whisper's temperature fallback; zero would draw a new seed for every run.
const SAMPLER_SEED: u32 = 1;

/// What every run of `model` is given, for a family that has options of its own.
pub fn run_extension(model: &Model) -> Option<RunExtension> {
    model
        .accepts_ext(ExtSlot::Run, sys::TRANSCRIBE_EXT_KIND_WHISPER_RUN)
        .then(|| RunExtension::Whisper(whisper_options()))
}

/// Whisper's own decoding recipe, repeatable, with audio longer than one window carrying the text
/// before into the next window of the same run.
fn whisper_options() -> WhisperRunOptions {
    WhisperRunOptions {
        seed: Some(SAMPLER_SEED),
        condition_on_prev_tokens: Some(true),
        ..WhisperRunOptions::default()
    }
}
