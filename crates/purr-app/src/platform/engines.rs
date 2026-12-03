//! The engines this binary is built with.

use std::sync::Arc;

use purr_common::model::engine::EngineId;
use purr_core::engine::Engine;
use purr_engine_transcribe::engine::TranscribeEngine;

/// Every engine, for transcriptions to pick the one their model names.
pub fn all() -> Vec<Arc<dyn Engine>> {
    vec![Arc::new(TranscribeEngine)]
}

/// The ids of the engines this binary is built with.
pub fn built() -> Vec<EngineId> {
    all().iter().map(|engine| engine.id()).collect()
}
