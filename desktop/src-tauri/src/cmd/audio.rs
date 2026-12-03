use crate::ffmpeg::get_vibe_temp_folder;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SizedSample, Stream, SupportedStreamConfig};
use eyre::{bail, eyre, Context, ContextCompat, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::{AppHandle, Emitter, Listener};

use crate::error::LogError;
use crate::ffmpeg::{get_local_time, random_string};
use crate::voice_activity::{self, Loudness};

type WavWriterHandle = Arc<Mutex<Option<hound::WavWriter<BufWriter<File>>>>>;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDevice {
    pub is_default: bool,
    pub is_input: bool,
    pub id: String,
    pub name: String,
}

#[tauri::command]
pub fn get_audio_devices() -> Result<Vec<AudioDevice>> {
    let host = cpal::default_host();
    let mut audio_devices = Vec::new();

    let default_in = host
        .default_input_device()
        .map(|e| e.description().map(|d| d.to_string()))
        .context("name")?;
    let default_out = host
        .default_output_device()
        .map(|e| e.description().map(|d| d.to_string()))
        .context("name")?;
    tracing::debug!("Default Input Device:\n{:?}", default_in);
    tracing::debug!("Default Output Device:\n{:?}", default_out);

    let devices = host.devices()?;
    tracing::debug!("Devices: ");
    for (device_index, device) in devices.enumerate() {
        let name = device.description()?.to_string();
        let is_default_in = default_in.as_ref().is_ok_and(|d| d == &name);
        let is_default_out = default_out.as_ref().is_ok_and(|d| d == &name);

        let audio_device = AudioDevice {
            is_default: is_default_in || is_default_out,
            is_input: device.supports_input(),
            id: device_index.to_string(),
            name,
        };
        audio_devices.push(audio_device);
    }

    Ok(audio_devices)
}

enum Capture {
    Device(Stream),
    #[cfg(windows)]
    App(crate::call_capture::Worker),
}

struct StreamHandle(Capture);

impl StreamHandle {
    fn stop(self) {
        match self.0 {
            Capture::Device(stream) => {
                stream.pause().map_err(|e| eyre!("{:?}", e)).log_error();
            }
            #[cfg(windows)]
            Capture::App(worker) => {
                worker.stop();
            }
        }
    }
}

/// Your name as Windows shows it ("Mike Antoniv"), else the login name: who the mic-only speech is.
fn your_name() -> String {
    #[cfg(windows)]
    {
        use windows::Win32::Security::Authentication::Identity::{GetUserNameExW, NameDisplay};
        let mut buffer = [0u16; 256];
        let mut len = buffer.len() as u32;
        if unsafe { GetUserNameExW(NameDisplay, Some(windows::core::PWSTR(buffer.as_mut_ptr())), &mut len) } && len > 0 {
            return String::from_utf16_lossy(&buffer[..len as usize]);
        }
    }
    std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_else(|_| "Me".into())
}

/// True while the call app (Teams/Slack) reports you as muted: the mic track gets silence.
fn mic_muted() -> bool {
    #[cfg(windows)]
    return crate::call_capture::MIC_MUTED.load(Ordering::Relaxed);
    #[cfg(not(windows))]
    false
}
unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}

/// At most ~10 `record_level` events per second reach the webview.
const LEVEL_EMIT_INTERVAL_MS: u64 = 100;
/// Peak is taken from every Nth sample — plenty for a meter, and keeps the callback cheap.
const LEVEL_SAMPLE_STRIDE: usize = 4;

/// Shared by every capture stream of a recording session, so the emitted value is the max
/// level across input + output (loopback) devices.
///
/// Everything here is atomic and allocation-free: the audio callback only does a few relaxed
/// loads/stores, and once per 100ms one callback also performs the (non-blocking) `emit_to`.
struct LevelMeter {
    app_handle: AppHandle,
    started_at: Instant,
    /// Max level seen since the last emit, stored as `f32::to_bits` (monotonic for +0.0..=1.0).
    peak_bits: AtomicU32,
    last_emit_ms: AtomicU64,
}

impl LevelMeter {
    fn new(app_handle: AppHandle) -> Self {
        Self {
            app_handle,
            started_at: Instant::now(),
            peak_bits: AtomicU32::new(0),
            last_emit_ms: AtomicU64::new(0),
        }
    }

    /// Accumulate one buffer's peak and emit if the throttle window elapsed.
    fn push(&self, peak: f32) {
        self.peak_bits.fetch_max(peak.to_bits(), Ordering::Relaxed);

        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let last_ms = self.last_emit_ms.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last_ms) < LEVEL_EMIT_INTERVAL_MS {
            return;
        }
        // Only the stream that wins the swap emits, so two devices can't double-emit a window.
        if self
            .last_emit_ms
            .compare_exchange(last_ms, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let level = f32::from_bits(self.peak_bits.swap(0, Ordering::Relaxed)).clamp(0.0, 1.0);
        self.app_handle.emit_to("main", "record_level", level).ok();
    }
}

/// Peak magnitude of a buffer, normalized to 0..1.
fn buffer_peak<T>(input: &[T]) -> f32
where
    T: Sample,
    f32: FromSample<T>,
{
    let mut peak = 0.0f32;
    for &sample in input.iter().step_by(LEVEL_SAMPLE_STRIDE) {
        let value = f32::from_sample(sample).abs();
        if value > peak {
            peak = value;
        }
    }
    peak.min(1.0)
}

fn best_raw_capture(wav_paths: &[(PathBuf, u32)]) -> Option<PathBuf> {
    wav_paths
        .iter()
        .max_by_key(|(_, samples)| *samples)
        .map(|(path, _)| path.clone())
}

/// Keep each non-empty raw track as FLAC. A failed encode only drops that track.
fn keep_tracks(
    wav_paths: &[(PathBuf, u32)],
    stream_is_mic: &[bool],
    dir: &std::path::Path,
    stem: &str,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let (mut mic, mut call) = (None, None);
    for ((wav, frames), is_mic) in wav_paths.iter().zip(stream_is_mic) {
        if *frames == 0 {
            continue;
        }
        let label = if *is_mic { "mic" } else { "call" };
        let flac = crate::cmd::files::available_path(dir, &format!("{stem}.{label}"), "flac");
        match crate::ffmpeg::to_flac(wav.clone(), flac.clone()) {
            Ok(()) => *(if *is_mic { &mut mic } else { &mut call }) = Some(flac),
            Err(error) => {
                std::fs::remove_file(&flac).ok();
                tracing::warn!("Could not keep {label} track as FLAC: {error:#}");
            }
        }
    }
    (mic, call)
}

fn remove_recording_intermediates(paths: impl IntoIterator<Item = PathBuf>, keep: &PathBuf) {
    for path in paths {
        if path != *keep && path.exists() {
            std::fs::remove_file(path).map_err(|e| eyre!("{e:?}")).log_error();
        }
    }
}

#[tauri::command]
/// Loudest sample in each of `bins` equal slices of a WAV, 0..1, to draw its waveform.
pub async fn wav_peaks(path: PathBuf, bins: usize) -> Result<Vec<f32>> {
    tauri::async_runtime::spawn_blocking(move || -> Result<Vec<f32>> {
        let mut reader = hound::WavReader::open(&path)?;
        let spec = reader.spec();
        let bins = bins.max(1);
        let per_bin = (reader.len() as usize).div_ceil(bins).max(1);
        let mut peaks = vec![0f32; bins];
        match spec.sample_format {
            hound::SampleFormat::Float => {
                for (i, sample) in reader.samples::<f32>().enumerate() {
                    peaks[i / per_bin] = peaks[i / per_bin].max(sample?.abs());
                }
            }
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
                for (i, sample) in reader.samples::<i32>().enumerate() {
                    peaks[i / per_bin] = peaks[i / per_bin].max((sample? as f32 * scale).abs());
                }
            }
        }
        Ok(peaks.into_iter().map(|peak| peak.min(1.0)).collect())
    })
    .await?
}

#[tauri::command]
/// Cut a finished recording and its tracks down to `start..end` seconds, before it becomes a project.
/// Put the mix last: if a track fails, the mix and its speaker timings are still untouched.
pub async fn trim_recording(paths: Vec<PathBuf>, start: f64, end: f64) -> Result<()> {
    if !(start >= 0.0 && end > start) {
        bail!("invalid trim range {start}..{end}");
    }
    tauri::async_runtime::spawn_blocking(move || paths.iter().try_for_each(|path| crate::ffmpeg::trim(path, start, end))).await?
}

#[tauri::command]
/// Record audio from the given devices, store to wav, merge with ffmpeg, and return path
pub async fn start_record(app_handle: AppHandle, devices: Vec<AudioDevice>, recording_name: Option<String>) -> Result<()> {
    if devices.is_empty() {
        bail!("At least one audio device is required");
    }
    let host = cpal::default_host();

    let mut wav_paths: Vec<(PathBuf, u32)> = Vec::new();
    let mut stream_handles = Vec::new();
    let mut stream_writers = Vec::new();
    // Each track's loudness, and whether it is the mic: speech on the mic alone is you.
    let mut stream_loudness: Vec<Arc<Mutex<Loudness>>> = Vec::new();
    let mut stream_is_mic = Vec::new();
    // One meter for the whole session: input and output streams both feed it, so the UI sees
    // the max of the two under a single throttled `record_level` event.
    let meter = Arc::new(LevelMeter::new(app_handle.clone()));
    // On Windows, "system audio" means only the call app's sound, and the mic follows its mute.
    #[cfg(windows)]
    let call_app = crate::call_capture::find_call_app();
    #[cfg(windows)]
    let mut mute_watch = None;
    // Who the call app shows talking, to name who said each sentence once transcribed.
    #[cfg(windows)]
    let mut speaker_watch = None;
    #[cfg(windows)]
    let recording_started = Instant::now();
    // Wall-clock start and the call app's name, so the frontend can find the Slack huddle thread.
    let started_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or_default();
    #[cfg(windows)]
    let call_app_name = call_app.and_then(|(app, _, _)| app).map(|app| format!("{app:?}").to_lowercase());
    #[cfg(not(windows))]
    let call_app_name: Option<String> = None;

    for device in devices {
        tracing::debug!("Recording from device: {}", device.name);
        tracing::debug!("Device ID: {}", device.id);

        let is_input = device.is_input;

        #[cfg(windows)]
        if let (false, Some((app, pid, _))) = (is_input, call_app) {
            use tauri::Manager;
            let token_file = app_handle.path().app_local_data_dir()?.join("teams_api_token.txt");
            // Only Teams and Slack expose a mute state; for anything else the mic just records.
            mute_watch = app.map(|app| crate::call_capture::start_mute_watch(app, pid, token_file));
            speaker_watch = app.and_then(|app| crate::call_capture::start_speaker_watch(app, pid, recording_started));
        }
        // New Teams plays calls from its SlimCore module, which process loopback hears as silence:
        // the whole call came out mic-only. Record the output device for it instead.
        #[cfg(windows)]
        let only_app = call_app.filter(|(app, _, alone)| *alone && *app != Some(crate::call_capture::CallApp::Teams));
        #[cfg(windows)]
        if let (false, Some((app, pid, _))) = (is_input, only_app) {
            tracing::info!("Recording only pid {pid} ({app:?}) instead of {}", device.name);
            let path = get_vibe_temp_folder().join(format!("{}.wav", random_string(10)));
            wav_paths.push((path.clone(), 0));
            let writer: WavWriterHandle = Arc::new(Mutex::new(Some(hound::WavWriter::create(
                &path,
                crate::call_capture::wav_spec(),
            )?)));
            stream_writers.push(writer.clone());
            let spec = crate::call_capture::wav_spec();
            let loudness = Arc::new(Mutex::new(Loudness::new(spec.sample_rate, spec.channels)));
            stream_loudness.push(loudness.clone());
            stream_is_mic.push(false);
            let meter = meter.clone();
            let worker = crate::call_capture::start_app_loopback(pid, move |samples| {
                meter.push(buffer_peak(samples));
                write_input_data::<f32, f32>(samples, &writer, &loudness);
            });
            stream_handles.push(Arc::new(Mutex::new(Some(StreamHandle(Capture::App(worker))))));
            continue;
        }
        let (device, config) = if is_input {
            let device_id: usize = device.id.parse().context("Failed to parse device ID")?;
            let dev = host.devices()?.nth(device_id).context("Failed to get device by ID")?;
            let config = dev.default_input_config().context("Failed to get default input config")?;
            (dev, config)
        } else {
            get_output_device_and_config(&host, &device)?
        };
        let spec = wav_spec_from_config(&config);

        let path = get_vibe_temp_folder().join(format!("{}.wav", random_string(10)));
        tracing::debug!("WAV file path: {:?}", path);
        wav_paths.push((path.clone(), 0));

        let writer = hound::WavWriter::create(path.clone(), spec)?;
        let writer = Arc::new(Mutex::new(Some(writer)));
        stream_writers.push(writer.clone());
        let writer_2 = writer.clone();
        let loudness = Arc::new(Mutex::new(Loudness::new(spec.sample_rate, spec.channels)));
        stream_loudness.push(loudness.clone());
        stream_is_mic.push(is_input);

        let stream = build_input_stream(&device, config, writer_2, loudness, meter.clone(), is_input)?;
        stream.play()?;
        tracing::debug!("Stream started playing");

        let stream_handle = Arc::new(Mutex::new(Some(StreamHandle(Capture::Device(stream)))));
        stream_handles.push(stream_handle.clone());
        tracing::debug!("Stream handle created");
    }

    let app_handle_clone = app_handle.clone();
    let finish = move || {
        for (i, stream_handle) in stream_handles.iter().enumerate() {
            let stream_handle = stream_handle.lock().map_err(|e| eyre!("{:?}", e)).log_error();
            if let Some(mut stream_handle) = stream_handle {
                let stream = stream_handle.take();
                let writer = stream_writers[i].clone();
                if let Some(stream) = stream {
                    tracing::debug!("Pausing stream");
                    stream.stop();
                    tracing::debug!("Finalizing writer");
                    let writer = writer.lock().expect("lock").take().expect("writer");
                    let written = writer.len();
                    wav_paths[i] = (wav_paths[i].0.clone(), written);
                    writer.finalize().map_err(|e| eyre!("{:?}", e)).log_error();
                }
            }
        }

        #[cfg(windows)]
        if let Some(watch) = mute_watch {
            watch.cancel();
        }
        #[cfg(windows)]
        let turns = speaker_watch.and_then(|watch| watch.stop()).unwrap_or_default();
        #[cfg(not(windows))]
        let turns = Vec::new();
        #[cfg(windows)]
        let call_channel = crate::call_capture::HUDDLE_CHANNEL.lock().ok().and_then(|mut channel| channel.take());
        #[cfg(not(windows))]
        let call_channel: Option<String> = None;
        let frames = |mic: bool| {
            let index = stream_is_mic.iter().position(|is_mic| *is_mic == mic)?;
            stream_loudness[index].lock().ok().map(|loudness| loudness.frames().to_vec())
        };
        let speakers = json!(match (frames(true), frames(false)) {
            (Some(mic), Some(call)) => voice_activity::refine_turns(turns, &mic, &call, &your_name()),
            _ => turns,
        });

        let Some(best_raw) = best_raw_capture(&wav_paths) else {
            tracing::error!("Recording stopped without any capture files");
            app_handle_clone
                .emit(
                    "record_error",
                    json!({"message": "Recording stopped without any captured audio"}),
                )
                .map_err(|e| eyre!("{e:?}"))
                .log_error();
            crate::meeting_prompt::recording_stopped(&app_handle_clone);
            return;
        };

        let (dst, mut warning) = if wav_paths.len() > 1 && wav_paths[0].1 > 0 && wav_paths[1].1 > 0 {
            let dst = get_vibe_temp_folder().join(format!("{}.wav", random_string(10)));
            tracing::debug!("Merging WAV files");
            match crate::ffmpeg::merge_wav_files(wav_paths[0].0.clone(), wav_paths[1].0.clone(), dst.clone()) {
                Ok(()) if dst.is_file() => (dst, None),
                Ok(()) => {
                    std::fs::remove_file(&dst).ok();
                    let message = "Audio merge produced no output; preserving the best raw capture".to_string();
                    tracing::error!("{message}");
                    (best_raw, Some(message))
                }
                Err(error) => {
                    std::fs::remove_file(&dst).ok();
                    let message = format!("Audio merge failed; preserving the best raw capture: {error:#}");
                    tracing::error!("{message}");
                    (best_raw, Some(message))
                }
            }
        } else {
            (best_raw, None)
        };

        tracing::debug!("Emitting record_finish event");
        let recording_stem = recording_name
            .as_deref()
            .map(crate::cmd::files::sanitize_filename_stem)
            .filter(|name| !name.is_empty())
            .unwrap_or_else(get_local_time);
        let temp_dir = get_vibe_temp_folder();
        let normalized = crate::cmd::files::available_path(&temp_dir, &recording_stem, "wav");
        let output = match crate::ffmpeg::normalize(dst.clone(), normalized.clone(), None) {
            Ok(()) if normalized.is_file() => normalized,
            result => {
                std::fs::remove_file(&normalized).ok();
                let detail = match result {
                    Ok(()) => "normalization produced no output".to_string(),
                    Err(error) => format!("{error:#}"),
                };
                let message = format!("Audio normalization failed; preserving the unnormalized capture: {detail}");
                tracing::error!("{message}");
                warning = Some(match warning {
                    Some(previous) => format!("{previous}; {message}"),
                    None => message,
                });

                let recovery = crate::cmd::files::available_path(&temp_dir, &recording_stem, "wav");
                if dst != recovery && std::fs::rename(&dst, &recovery).is_ok() {
                    recovery
                } else {
                    dst.clone()
                }
            }
        };

        let (mic_track, call_track) = keep_tracks(&wav_paths, &stream_is_mic, &temp_dir, &recording_stem);
        let intermediates = wav_paths.into_iter().map(|(path, _)| path).chain(std::iter::once(dst));
        remove_recording_intermediates(intermediates, &output);
        app_handle_clone
            .emit(
                "record_finish",
                json!({
                    "path": output.to_string_lossy(),
                    "name": output.file_name().map(|n| n.to_str().unwrap_or_default()).unwrap_or_default(),
                    "warning": warning,
                    "speakers": speakers,
                    "callApp": call_app_name,
                    "callChannel": call_channel,
                    "startedAt": started_at,
                    "tracks": {"mic": mic_track, "call": call_track},
                }),
            )
            .map_err(|e| eyre!("{e:?}"))
            .log_error();
        crate::meeting_prompt::recording_stopped(&app_handle_clone);
    };

    // Stop arrives once per click, shortcut or meeting prompt; only the first finishes the
    // recording. Tauri holds its event lock while a listener runs and replays stops queued
    // meanwhile, so finishing inline froze the stop for seconds and made a `once` listener run
    // twice, which panics. Finish on a thread instead.
    let finish = Mutex::new(Some(finish));
    let listener = app_handle.clone();
    app_handle.listen("stop_record", move |event| {
        let Some(finish) = finish.lock().ok().and_then(|mut finish| finish.take()) else {
            return;
        };
        listener.unlisten(event.id());
        std::thread::spawn(finish);
    });

    crate::meeting_prompt::recording_started(&app_handle);
    Ok(())
}

#[allow(unused_variables)]
fn get_output_device_and_config(host: &cpal::Host, audio_device: &AudioDevice) -> Result<(Device, SupportedStreamConfig)> {
    // On macOS, use the default output device directly — cpal's loopback support
    // requires this path to build an input stream from an output device.
    #[cfg(target_os = "macos")]
    {
        let device = host.default_output_device().context("Failed to get default output device")?;
        let config = device
            .default_output_config()
            .context("Failed to get default output config")?;
        Ok((device, config))
    }

    #[cfg(not(target_os = "macos"))]
    {
        let device_id: usize = audio_device.id.parse().context("Failed to parse device ID")?;
        let device = host.devices()?.nth(device_id).context("Failed to get device by ID")?;
        let config = device
            .default_output_config()
            .context("Failed to get default output config")?;
        Ok((device, config))
    }
}

fn build_input_stream_typed<T>(
    device: &Device,
    config: SupportedStreamConfig,
    writer: WavWriterHandle,
    loudness: Arc<Mutex<Loudness>>,
    meter: Arc<LevelMeter>,
    is_mic: bool,
) -> Result<Stream>
where
    T: SizedSample + hound::Sample + FromSample<T> + Mul<Output = T> + Copy,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config.into(),
        move |data: &[T], _: &_| {
            if is_mic && mic_muted() {
                // Keep the timeline: same number of samples, all silent.
                meter.push(0.0);
                let silence = vec![T::EQUILIBRIUM; data.len()];
                write_input_data::<T, T>(&silence, &writer, &loudness);
                return;
            }
            meter.push(buffer_peak(data));
            write_input_data::<T, T>(data, &writer, &loudness)
        },
        |err| tracing::error!("An error occurred on stream: {}", err),
        None,
    )?;
    Ok(stream)
}

fn build_input_stream(
    device: &Device,
    config: SupportedStreamConfig,
    writer: WavWriterHandle,
    loudness: Arc<Mutex<Loudness>>,
    meter: Arc<LevelMeter>,
    is_mic: bool,
) -> Result<Stream> {
    match config.sample_format() {
        cpal::SampleFormat::I8 => build_input_stream_typed::<i8>(device, config, writer, loudness, meter, is_mic),
        cpal::SampleFormat::I16 => build_input_stream_typed::<i16>(device, config, writer, loudness, meter, is_mic),
        cpal::SampleFormat::I32 => build_input_stream_typed::<i32>(device, config, writer, loudness, meter, is_mic),
        cpal::SampleFormat::F32 => build_input_stream_typed::<f32>(device, config, writer, loudness, meter, is_mic),
        sample_format => bail!("Unsupported sample format '{}'", sample_format),
    }
}

fn sample_format(format: cpal::SampleFormat) -> hound::SampleFormat {
    if format.is_float() {
        hound::SampleFormat::Float
    } else {
        hound::SampleFormat::Int
    }
}

fn wav_spec_from_config(config: &cpal::SupportedStreamConfig) -> hound::WavSpec {
    hound::WavSpec {
        channels: config.channels() as _,
        sample_rate: config.sample_rate(),
        bits_per_sample: (config.sample_format().sample_size() * 8) as _,
        sample_format: sample_format(config.sample_format()),
    }
}

use std::ops::Mul;

fn write_input_data<T, U>(input: &[T], writer: &WavWriterHandle, loudness: &Mutex<Loudness>)
where
    T: Sample,
    U: Sample + hound::Sample + FromSample<T> + Mul<Output = U> + Copy,
    f32: FromSample<T>,
{
    if let Ok(mut loudness) = loudness.try_lock() {
        loudness.push(input.iter().map(|&sample| f32::from_sample(sample)));
    }
    if let Ok(mut guard) = writer.try_lock() {
        if let Some(writer) = guard.as_mut() {
            for &sample in input.iter() {
                let sample: U = U::from_sample(sample);
                writer.write_sample(sample).ok();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::best_raw_capture;
    use std::path::PathBuf;

    #[test]
    fn recovery_prefers_the_capture_with_the_most_samples() {
        let captures = vec![(PathBuf::from("short.wav"), 12), (PathBuf::from("long.wav"), 42)];
        assert_eq!(best_raw_capture(&captures), Some(PathBuf::from("long.wav")));
        assert_eq!(best_raw_capture(&[]), None);
    }
}
