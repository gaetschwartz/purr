use crate::color::ColorChoice;
use crate::duration_arg::parse_duration_arg;
use crate::inputs::BatchFile;
use crate::language_arg::parse_language;
use crate::logging::level::LogLevel;
use crate::theme::CLAP_STYLES;
use crate::verbosity::Verbosity;
use clap::{
    CommandFactory as _, FromArgMatches as _, Parser, Subcommand,
    builder::{PossibleValue, TypedValueParser},
    error::ErrorKind,
};
use purr_common::devices::{DeviceDefaults, DeviceOrder};
use purr_common::language::choice::LanguageChoice;
use purr_core::{
    accel::{
        backend::AccelBackend,
        selector::{DeviceSelector, EngineDevices, SelectorError},
    },
    config::{InputConfig, RunConfig},
};
use std::{ffi::OsStr, path::PathBuf, str::FromStr as _, time::Duration};

const ABOUT: &str = "😸 Transcribe media files (audio or video) and URLs on this computer";
#[derive(Parser, Debug)]
#[command(name = env!("CARGO_BIN_NAME"), bin_name = env!("CARGO_BIN_NAME"), author = env!("CARGO_PKG_AUTHORS"))]
#[command(about = ABOUT)]
#[command(version = crate::build_info::version())]
#[command(styles = CLAP_STYLES)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Media files (audio or video), wildcards or URLs to transcribe (when no subcommand)
    #[arg(value_name = "MEDIA_FILE_OR_URL")]
    pub inputs: Vec<String>,

    /// Read inputs from FILE, one per line (`-` reads standard input)
    #[arg(short = 'a', long, value_name = "FILE")]
    pub batch_file: Option<BatchFile>,

    /// Path to a model file, or the id of a model from `models list --available`
    #[arg(short, long)]
    pub model: Option<String>,

    /// Spoken language: a name (french), code (fr) or tag (pt-BR); detected when omitted
    #[arg(short, long, value_name = "LANGUAGE", value_parser = parse_language)]
    pub language: Option<LanguageChoice>,

    /// Backend to try first; the others stay as fallbacks (`cpu`: the CPU alone, `auto`: the
    /// usual order)
    #[arg(
        long,
        value_name = "BACKEND",
        value_parser = AccelChoiceParser,
        conflicts_with = "no_gpu"
    )]
    pub accel: Option<AccelChoice>,

    /// Backends to try first, best first, comma separated (e.g. vulkan,cuda)
    #[arg(
        long,
        value_name = "BACKENDS",
        value_delimiter = ',',
        value_parser = AccelBackendParser,
        conflicts_with = "no_gpu"
    )]
    pub accel_priority: Vec<AccelBackend>,

    /// Device to try first: an index from `purr sys` (2) or BACKEND/TYPE/ID tokens (vulkan/igpu,
    /// cuda/0000:01:00.0)
    #[arg(long, value_name = "DEVICE", conflicts_with = "no_gpu")]
    pub device: Option<DeviceSelector>,

    /// Disable GPU acceleration (same as --accel cpu)
    #[arg(long)]
    pub no_gpu: bool,

    /// Number of threads to use (default: one per physical core)
    #[arg(short, long)]
    pub threads: Option<usize>,

    /// Output format: text, json, srt, txt
    #[arg(short, long, default_value = "text")]
    pub output: OutputFormat,

    /// Output file (writes to file instead of stdout); {stem}, {name}, {dir}, {ext} and {index}
    /// stand for the input's parts
    #[arg(short = 'f', long = "output-file")]
    pub output_file: Option<String>,

    /// Write every input to the one output file
    #[arg(long)]
    pub merge: bool,

    /// Leave an input alone when its output file already exists
    #[arg(long)]
    pub skip_existing: bool,

    /// Stop at the first input that fails
    #[arg(long)]
    pub fail_fast: bool,

    /// End a stream of unknown length after this much audio: seconds, or a duration like 30m or
    /// 1h30m; files and sources that state their length are always transcribed whole
    #[arg(long, value_name = "TIME", value_parser = parse_duration_arg)]
    pub duration: Option<Duration>,

    #[arg(long, hide = true, value_name = "MS")]
    pub interrupt_after: Option<u64>,

    /// Include timestamps in output (text format only)
    #[arg(long)]
    pub timestamps: bool,

    /// Add each word's start, end and score to --output json
    #[arg(long)]
    pub word_timestamps: bool,

    /// Do not draw progress bars (they only appear on a terminal)
    #[arg(long)]
    pub no_progress: bool,

    /// Print the transcript at the end instead of streaming it
    #[arg(short = 'S', long)]
    pub no_stream: bool,

    #[clap(flatten)]
    pub verbosity: Verbosity,

    /// When to colour the output; `auto` follows NO_COLOR, CLICOLOR_FORCE, CLICOLOR and the
    /// terminal
    #[arg(long, global = true, value_enum, default_value_t, value_name = "WHEN")]
    pub color: ColorChoice,

    /// Print only the result on stdout, as when stdout is not a terminal
    #[arg(long, global = true)]
    pub plain: bool,

    /// Append the diagnostic log to PATH as plain text
    #[arg(long, global = true, value_name = "PATH")]
    pub log_file: Option<PathBuf>,

    /// Level --log-file records, independent of -v [default: info]
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "LEVEL",
        requires = "log_file"
    )]
    pub log_level: Option<LogLevel>,

    #[arg(long, global = true, hide = true, value_enum, value_name = "KIND")]
    pub throw_error: Option<crate::fatal::ThrowKind>,

    /// Seconds of audio a live source gathers before decoding up to a pause (with a voice activity model)
    #[arg(long, default_value = "4.0")]
    pub chunk_size: f32,

    /// Silero voice activity model (ggml-silero-*.bin); defaults to the downloaded one
    #[arg(long, value_name = "PATH")]
    pub vad_model: Option<PathBuf>,

    /// Seconds a URL may go without sending data before the transfer fails
    #[arg(long, default_value = "30")]
    pub http_timeout: u64,

    /// HTTP connection timeout for URL requests (in seconds)
    #[arg(long, default_value = "10")]
    pub http_connect_timeout: u64,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Model management commands
    Models {
        #[command(subcommand)]
        command: ModelCommands,
    },
    /// System commands
    #[clap(alias = "s")]
    Sys {
        /// Print one JSON document instead of text
        #[arg(long)]
        json: bool,
    },
    /// Engines: availability, build and devices
    Engines {
        /// Print one JSON document instead of text
        #[arg(long)]
        json: bool,
    },
    /// GPU runtime libraries: where they are looked for and where to put them
    Runtime {
        #[command(subcommand)]
        command: RuntimeCommands,
    },
}

#[derive(Subcommand, Debug)]
pub enum RuntimeCommands {
    /// Show where GPU runtime libraries are searched and what each place holds
    Status,
    /// Print the directory a runtime pack should be unpacked into
    Path,
}

#[derive(Subcommand, Debug)]
pub enum ModelCommands {
    /// Download a model
    Download {
        /// Model to download (e.g., base, small, large-v3)
        #[arg(value_name = "MODEL")]
        model: String,

        /// Force download even if the model is already downloaded
        #[arg(short, long)]
        force: bool,
    },
    /// List downloaded models
    List {
        /// List every available model
        #[arg(short, long)]
        available: bool,
    },
    /// Delete a downloaded model
    Delete {
        /// Model to delete (e.g., base, small, large-v3)
        #[arg(value_name = "MODEL")]
        model: String,
    },
    /// Show model information
    Info {
        /// Model to show info for (e.g., base, small, large-v3)
        #[arg(value_name = "MODEL")]
        model: String,
    },
    /// Verify the SHA-256 of downloaded models (all downloaded models by default)
    Verify {
        /// Model to verify (e.g., base, small, large-v3)
        #[arg(value_name = "MODEL")]
        model: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
pub enum SysCommands {
    /// List GPU devices available for acceleration
    Info,
}

/// Output format options
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    /// Plain text output with optional timestamps
    Text,
    /// JSON output with metadata
    Json,
    /// SRT subtitle format
    Srt,
    /// Plain text output (clean, no timestamps)
    Txt,
}

/// Value of `--accel`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelChoice {
    Auto,
    Backend(AccelBackend),
}

fn backend_names() -> impl Iterator<Item = &'static str> {
    AccelBackend::ALL
        .iter()
        .map(|backend| <&'static str>::from(*backend))
}

fn parse_backend(
    cmd: &clap::Command,
    arg: Option<&clap::Arg>,
    value: &OsStr,
    extra: &[&'static str],
) -> Result<AccelBackend, clap::Error> {
    let text = value
        .to_str()
        .ok_or_else(|| clap::Error::new(ErrorKind::InvalidUtf8).with_cmd(cmd))?;
    AccelBackend::from_str(text).map_err(|_unknown| {
        let expected = extra
            .iter()
            .copied()
            .chain(backend_names())
            .collect::<Vec<_>>()
            .join(", ");
        let name = arg.map_or_else(|| "backend".to_owned(), ToString::to_string);
        cmd.clone().error(
            ErrorKind::InvalidValue,
            format!("invalid value '{text}' for '{name}'\n  [possible values: {expected}]"),
        )
    })
}

fn possible_backends(extra: &'static [&'static str]) -> Box<dyn Iterator<Item = PossibleValue>> {
    Box::new(
        extra
            .iter()
            .copied()
            .chain(backend_names())
            .map(PossibleValue::new),
    )
}

#[derive(Clone)]
struct AccelBackendParser;

impl TypedValueParser for AccelBackendParser {
    type Value = AccelBackend;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        arg: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        parse_backend(cmd, arg, value, &[])
    }

    fn possible_values(&self) -> Option<Box<dyn Iterator<Item = PossibleValue> + '_>> {
        Some(possible_backends(&[]))
    }
}

#[derive(Clone)]
struct AccelChoiceParser;

impl TypedValueParser for AccelChoiceParser {
    type Value = AccelChoice;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        arg: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        if value == "auto" {
            return Ok(AccelChoice::Auto);
        }
        parse_backend(cmd, arg, value, &["auto"]).map(AccelChoice::Backend)
    }

    fn possible_values(&self) -> Option<Box<dyn Iterator<Item = PossibleValue> + '_>> {
        Some(possible_backends(&["auto"]))
    }
}

impl Cli {
    /// Parses the process arguments; `--help` and usage errors honour `--color` too.
    pub fn from_env() -> Self {
        let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
        let color = Self::color_choice_in(&args);
        Self::command()
            .color(color.into())
            .try_get_matches_from(&args)
            .and_then(|matches| Self::from_arg_matches(&matches))
            .unwrap_or_else(|error| error.exit())
    }

    /// `--color` read ahead of the full parse, so that the help text it triggers is already
    /// coloured accordingly. Whatever is wrong with the rest of the command line is ignored.
    fn color_choice_in<S: AsRef<OsStr>>(args: &[S]) -> ColorChoice {
        Self::command()
            .disable_help_flag(true)
            .disable_version_flag(true)
            .ignore_errors(true)
            .try_get_matches_from(args.iter().map(AsRef::as_ref))
            .ok()
            .and_then(|matches| matches.get_one::<ColorChoice>("color").copied())
            .unwrap_or_default()
    }

    /// The devices `--accel`, `--accel-priority` and `--no-gpu` ask for, before `--device`.
    pub fn device_order(&self) -> DeviceOrder {
        if self.no_gpu || self.accel == Some(AccelChoice::Backend(AccelBackend::Cpu)) {
            return DeviceOrder::cpu_only();
        }
        let mut backends_first: Vec<AccelBackend> = Vec::new();
        if let Some(AccelChoice::Backend(backend)) = self.accel {
            backends_first.push(backend);
        }
        for backend in &self.accel_priority {
            if !backends_first.contains(backend) {
                backends_first.push(*backend);
            }
        }
        DeviceOrder::automatic().with_defaults(DeviceDefaults {
            gpus_enabled: true,
            backends_first: backends_first.into_iter().map(Into::into).collect(),
        })
    }

    /// [`Self::device_order`] with the `--device` device in front, found among the devices of the
    /// engine that runs the model.
    pub fn device_order_among(
        &self,
        own: EngineDevices<'_>,
        others: &[EngineDevices<'_>],
    ) -> Result<DeviceOrder, SelectorError> {
        let order = self.device_order();
        match &self.device {
            None => Ok(order),
            Some(selector) => {
                let device = selector.resolve(own, others)?;
                Ok(order.with_first(Some(device.key.clone())))
            }
        }
    }
}

impl Cli {
    /// How the command line asks the transcription to run.
    pub fn run_config(&self) -> RunConfig {
        RunConfig::new()
            .with_opt_language(self.language.as_ref().and_then(LanguageChoice::request_tag))
            .with_threads(self.threads.unwrap_or_else(purr_core::config::auto_threads))
            .with_chunk_size(self.chunk_size)
            .with_vad_model(self.vad_model.clone())
            .with_devices(self.device_order())
            .with_word_timestamps(self.word_timestamps)
            .with_listen_for(self.duration)
    }

    /// How the command line asks a URL to be fetched.
    pub fn input_config(&self) -> InputConfig {
        InputConfig::default()
            .with_http_timeout(self.http_timeout)
            .with_http_connect_timeout(self.http_connect_timeout)
    }
}

pub const ASCII_ART: &str = r"
             *     ,MMM8&&&.            *
                  MMMM88&&&&&    .
                 MMMM88&&&&&&&
     *           MMM88&&&&&&&&
                 MMM88&&&&&&&&
                 'MMM88&&&&&&'
                   'MMM8&&&'      *
          |\___/|
          )     (             .              '
         =\     /=
           )===(       *
          /     \
          |     |
         /       \
         \       /
  _/\_/\_/\__  _/_/\_/\_/\_/\_/\_/\_/\_/\_/\_
  |  |  |  |( (  |  |  |  |  |  |  |  |  |  |
  |  |  |  | ) ) |  |  |  |  |  |  |  |  |  |
  |  |  |  |(_(  |  |  |  |  |  |  |  |  |  |
  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |";

#[cfg(test)]
mod tests {
    use super::*;
    use purr_common::model::engine::EngineId;
    use purr_core::accel::devices::DetectedDevice;

    fn cli_of(args: &[&str]) -> Cli {
        let args = ["purr", "audio.wav"]
            .into_iter()
            .chain(args.iter().copied());
        Cli::try_parse_from(args).unwrap()
    }

    fn order_of(args: &[&str]) -> DeviceOrder {
        cli_of(args).device_order()
    }

    fn first_backends(order: &DeviceOrder) -> Vec<purr_common::accel::AccelBackend> {
        order.defaults().backends_first.clone()
    }

    fn parse_error(args: &[&str]) -> ErrorKind {
        let args = ["purr", "audio.wav"]
            .into_iter()
            .chain(args.iter().copied());
        Cli::try_parse_from(args).unwrap_err().kind()
    }

    fn other_engine(devices: &[DetectedDevice]) -> EngineDevices<'_> {
        EngineDevices {
            engine: EngineId::Browser,
            devices,
        }
    }

    fn detected_workstation() -> Vec<DetectedDevice> {
        use purr_common::platform::DeviceType;
        use purr_core::{
            accel::{backend::BuildStatus, build_info::BuildInfo},
            dev::Device,
        };
        let device = |id, name: &str, backend, tpe| Device {
            id,
            name: format!("dev{id}"),
            description: name.to_owned(),
            device_id: None,
            vram_free: 0,
            vram_total: 0,
            tpe,
            backend: Some(backend),
            caps: None,
            vulkan_driver: None,
        };
        let inventory = purr_core::accel::inventory::Inventory {
            devices: vec![
                device(0, "RTX", AccelBackend::Cuda, DeviceType::Gpu),
                device(1, "RTX", AccelBackend::Vulkan, DeviceType::Gpu),
                device(2, "Radeon", AccelBackend::Vulkan, DeviceType::Igpu),
                device(3, "Ryzen", AccelBackend::Cpu, DeviceType::Cpu),
            ],
            build: BuildInfo {
                backends: AccelBackend::ALL
                    .iter()
                    .map(|backend| (*backend, BuildStatus::Built))
                    .collect(),
                cpu: Vec::new(),
            },
            ..Default::default()
        };
        purr_core::accel::devices::detect(&inventory)
    }

    #[test]
    fn accel_defaults_to_the_usual_order() {
        assert_eq!(order_of(&[]), DeviceOrder::automatic());
        assert_eq!(order_of(&["--accel", "auto"]), DeviceOrder::automatic());
    }

    #[test]
    fn a_named_accel_puts_its_devices_first_and_keeps_the_rest_as_fallbacks() {
        assert_eq!(
            first_backends(&order_of(&["--accel", "vulkan"])),
            [purr_common::accel::AccelBackend::Vulkan]
        );
        assert!(order_of(&["--accel", "vulkan"]).defaults().gpus_enabled);
        assert!(!order_of(&["--accel", "vulkan"]).is_cpu_only());
    }

    #[test]
    fn accel_cpu_and_no_gpu_run_on_the_cpu_alone() {
        assert_eq!(order_of(&["--accel", "cpu"]), DeviceOrder::cpu_only());
        assert_eq!(order_of(&["--no-gpu"]), DeviceOrder::cpu_only());
    }

    #[test]
    fn accel_priority_lists_the_backends_to_try_first() {
        use purr_common::accel::AccelBackend::{Cuda, Vulkan};
        assert_eq!(
            first_backends(&order_of(&["--accel-priority", "vulkan,cuda"])),
            [Vulkan, Cuda]
        );
        assert_eq!(
            first_backends(&order_of(&[
                "--accel",
                "cuda",
                "--accel-priority",
                "vulkan,cuda"
            ])),
            [Cuda, Vulkan]
        );
    }

    #[test]
    fn device_takes_an_index_or_a_selector() {
        assert_eq!(
            cli_of(&["--device", "2"]).device,
            Some(DeviceSelector {
                index: Some(2),
                ..DeviceSelector::default()
            })
        );
        assert_eq!(
            cli_of(&["--device", "vulkan/igpu"]).device,
            Some(DeviceSelector {
                backend: Some(AccelBackend::Vulkan),
                kind: Some(purr_common::platform::DeviceType::Igpu),
                ..DeviceSelector::default()
            })
        );
    }

    #[test]
    fn a_malformed_device_selector_is_rejected() {
        assert_eq!(
            parse_error(&["--device", "colour=red"]),
            ErrorKind::ValueValidation
        );
    }

    #[test]
    fn the_selected_device_goes_first_among_the_detected_ones() {
        let detected = detected_workstation();
        let order = cli_of(&["--device", "type=igpu"])
            .device_order_among(other_engine(&detected), &[])
            .unwrap();
        let igpu = detected
            .iter()
            .find(|d| d.kind == Some(purr_common::platform::DeviceType::Igpu))
            .unwrap();
        assert_eq!(order.first(), Some(&igpu.key));
    }

    #[test]
    fn an_ambiguous_device_is_an_error_not_a_guess() {
        let detected = detected_workstation();
        assert!(matches!(
            cli_of(&["--device", "backend=vulkan"])
                .device_order_among(other_engine(&detected), &[]),
            Err(SelectorError::Ambiguous { .. })
        ));
    }

    #[test]
    fn a_device_the_models_engine_lacks_is_an_error_not_a_silent_fallback() {
        let detected = detected_workstation();
        let processor_only: Vec<_> = detected
            .iter()
            .filter(|device| device.backend == AccelBackend::Cpu)
            .cloned()
            .collect();
        let transcribe = EngineDevices {
            engine: EngineId::TranscribeCpp,
            devices: &processor_only,
        };
        assert!(matches!(
            cli_of(&["--device", "type=igpu"])
                .device_order_among(transcribe, &[other_engine(&detected)]),
            Err(SelectorError::NotOnEngine { .. })
        ));
    }

    #[test]
    fn the_accel_fallback_option_is_gone() {
        assert_eq!(
            parse_error(&["--accel", "cuda", "--accel-fallback"]),
            ErrorKind::UnknownArgument
        );
    }

    #[test]
    fn no_gpu_conflicts_with_the_device_flags() {
        assert_eq!(
            parse_error(&["--no-gpu", "--device", "1"]),
            ErrorKind::ArgumentConflict
        );
    }

    #[test]
    fn color_is_a_global_flag_in_either_position() {
        for args in [
            ["purr", "--color", "never", "sys"],
            ["purr", "sys", "--color", "never"],
        ] {
            assert_eq!(Cli::try_parse_from(args).unwrap().color, ColorChoice::Never);
        }
        assert_eq!(
            Cli::try_parse_from(["purr", "sys"]).unwrap().color,
            ColorChoice::Auto
        );
        assert_eq!(
            Cli::try_parse_from(["purr", "--color", "sometimes", "sys"])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidValue
        );
    }

    #[test]
    fn the_flag_is_found_wherever_it_stands() {
        let table: [(&[&str], ColorChoice); 7] = [
            (&["purr"], ColorChoice::Auto),
            (&["purr", "--color", "never", "sys"], ColorChoice::Never),
            (&["purr", "sys", "--color", "never"], ColorChoice::Never),
            (&["purr", "sys", "--color=always"], ColorChoice::Always),
            (
                &["purr", "a.wav", "-m", "base", "--color", "always", "-vv"],
                ColorChoice::Always,
            ),
            (&["purr", "--color", "sometimes", "sys"], ColorChoice::Auto),
            (&["purr", "--help"], ColorChoice::Auto),
        ];
        for (args, expected) in table {
            assert_eq!(Cli::color_choice_in(args), expected, "{args:?}");
        }
    }

    #[test]
    fn no_gpu_conflicts_with_the_accel_flags() {
        assert_eq!(
            parse_error(&["--no-gpu", "--accel", "cuda"]),
            ErrorKind::ArgumentConflict
        );
        assert_eq!(
            parse_error(&["--no-gpu", "--accel-priority", "cuda"]),
            ErrorKind::ArgumentConflict
        );
    }

    #[test]
    fn unknown_accel_backend_is_rejected() {
        assert_eq!(parse_error(&["--accel", "tpu"]), ErrorKind::InvalidValue);
        assert_eq!(
            parse_error(&["--accel-priority", "cuda,tpu"]),
            ErrorKind::InvalidValue
        );
    }

    #[test]
    fn the_language_flag_takes_names_and_tags() {
        assert_eq!(
            cli_of(&["--language", "hebrew"]).language,
            Some(LanguageChoice::Spoken("he".parse().unwrap()))
        );
        assert_eq!(
            cli_of(&["-l", "pt-BR"]).language,
            Some(LanguageChoice::Spoken("pt-BR".parse().unwrap()))
        );
        assert_eq!(
            cli_of(&["-l", "auto"]).language,
            Some(LanguageChoice::Automatic)
        );
        assert_eq!(cli_of(&[]).language, None);
        assert_eq!(
            parse_error(&["--language", "klingon"]),
            ErrorKind::ValueValidation
        );
    }

    #[test]
    fn several_inputs_and_a_batch_file_are_taken() {
        let cli = Cli::try_parse_from(["purr", "a.wav", "b.mp4", "-a", "list.txt"]).unwrap();
        assert_eq!(cli.inputs, ["a.wav", "b.mp4"]);
        assert_eq!(
            cli.batch_file,
            Some(BatchFile::Path(PathBuf::from("list.txt")))
        );
    }

    #[test]
    fn a_batch_file_named_dash_is_standard_input() {
        let cli = Cli::try_parse_from(["purr", "--batch-file", "-"]).unwrap();
        assert_eq!(cli.batch_file, Some(BatchFile::Stdin));
        assert_eq!(cli.inputs, Vec::<String>::new());
    }

    #[test]
    fn a_subcommand_is_not_taken_for_an_input() {
        let cli = Cli::try_parse_from(["purr", "models", "list"]).unwrap();
        assert_eq!(cli.inputs, Vec::<String>::new());
        assert!(matches!(cli.command, Some(Commands::Models { .. })));
    }

    #[test]
    fn the_batch_flags_default_to_off() {
        let cli = cli_of(&[]);
        assert_eq!(
            (cli.merge, cli.skip_existing, cli.fail_fast),
            (false, false, false)
        );
        let cli = cli_of(&["--merge", "--skip-existing", "--fail-fast", "-f", "all.txt"]);
        assert_eq!(
            (cli.merge, cli.skip_existing, cli.fail_fast),
            (true, true, true)
        );
        assert_eq!(cli.output_file.as_deref(), Some("all.txt"));
    }
}
