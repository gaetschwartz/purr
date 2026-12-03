//! What the shared pipeline produces with Whisper `base` and `small` on samples of different
//! lengths, compared with recorded goldens by their words.
//!
//! `PURR_GOLDEN=update` records the goldens again.

mod common;

use common::{Mode, Sample, TestResult, TranscribeModel};
use purr_common::language::tag::LanguageTag;
use rstest::rstest;

#[rstest]
#[case::base_jfk_stream_auto(TranscribeModel::WhisperBase, Sample::Jfk, Mode::Stream, None, 0.0)]
#[case::base_jfk_stream_en(
    TranscribeModel::WhisperBase,
    Sample::Jfk,
    Mode::Stream,
    Some("en"),
    0.0
)]
#[case::base_jfk_whole_auto(TranscribeModel::WhisperBase, Sample::Jfk, Mode::Whole, None, 0.0)]
#[case::base_jfk_whole_en(
    TranscribeModel::WhisperBase,
    Sample::Jfk,
    Mode::Whole,
    Some("en"),
    0.0
)]
#[case::base_mm1_stream_auto(TranscribeModel::WhisperBase, Sample::Mm1, Mode::Stream, None, 0.14)]
#[case::base_mm1_whole_auto(TranscribeModel::WhisperBase, Sample::Mm1, Mode::Whole, None, 0.14)]
#[case::base_a13_stream_auto(
    TranscribeModel::WhisperBase,
    Sample::A13Excerpt,
    Mode::Stream,
    None,
    0.11
)]
#[case::base_a13_stream_novad_auto(
    TranscribeModel::WhisperBase,
    Sample::A13Excerpt,
    Mode::StreamWithoutVad,
    None,
    0.05
)]
#[case::base_a13_whole_auto(
    TranscribeModel::WhisperBase,
    Sample::A13Excerpt,
    Mode::Whole,
    None,
    0.05
)]
#[case::base_a13_full_stream_auto(
    TranscribeModel::WhisperBase,
    Sample::A13,
    Mode::Stream,
    None,
    0.08
)]
#[case::small_jfk_stream_auto(TranscribeModel::WhisperSmall, Sample::Jfk, Mode::Stream, None, 0.0)]
#[case::small_jfk_stream_en(
    TranscribeModel::WhisperSmall,
    Sample::Jfk,
    Mode::Stream,
    Some("en"),
    0.0
)]
#[case::small_jfk_whole_auto(TranscribeModel::WhisperSmall, Sample::Jfk, Mode::Whole, None, 0.0)]
#[case::small_jfk_whole_en(
    TranscribeModel::WhisperSmall,
    Sample::Jfk,
    Mode::Whole,
    Some("en"),
    0.0
)]
#[case::small_mm1_stream_auto(TranscribeModel::WhisperSmall, Sample::Mm1, Mode::Stream, None, 0.07)]
#[case::small_mm1_whole_auto(TranscribeModel::WhisperSmall, Sample::Mm1, Mode::Whole, None, 0.07)]
#[case::small_a13_stream_auto(
    TranscribeModel::WhisperSmall,
    Sample::A13Excerpt,
    Mode::Stream,
    None,
    0.0
)]
#[case::small_a13_stream_novad_auto(
    TranscribeModel::WhisperSmall,
    Sample::A13Excerpt,
    Mode::StreamWithoutVad,
    None,
    0.0
)]
#[case::small_a13_whole_auto(
    TranscribeModel::WhisperSmall,
    Sample::A13Excerpt,
    Mode::Whole,
    None,
    0.0
)]
#[case::small_a13_full_stream_auto(
    TranscribeModel::WhisperSmall,
    Sample::A13,
    Mode::Stream,
    None,
    0.11
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn whisper_output_matches_the_golden(
    #[case] model: TranscribeModel,
    #[case] sample: Sample,
    #[case] mode: Mode,
    #[case] language: Option<&str>,
    #[case] max_word_error_rate: f64,
) -> TestResult {
    let language = language.map(str::parse::<LanguageTag>).transpose()?;
    common::assert_golden_in(model, sample, mode, language.as_ref(), max_word_error_rate).await
}
