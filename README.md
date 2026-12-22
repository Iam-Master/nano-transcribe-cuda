# Nano Transcribe CUDA

A Windows command-line engine for transcribing English audio locally with [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). It runs the same pretrained Nano model with a native C++ runner and custom CUDA kernels. This is an unofficial project. It is not affiliated with or endorsed by Cohere, NVIDIA, Handy or Silero.

**Two hours of audio in 6.437 seconds** on an RTX 3050 Laptop GPU in the original benchmark. The current release build took 6.247 seconds and produced the same transcript. [See results and limits](#benchmark).

[Download the Windows x64 release](https://github.com/Iam-Master/nano-transcribe-cuda/releases/latest) · [Build from source](#build-from-source) · [License](LICENSE)

## Quick start

Tested on Windows 11 x64 with Python 3.12, an NVIDIA RTX 3050 Laptop GPU (4 GB) and a CUDA 12.4-compatible driver (551.61 or newer). The two-hour test used about 2 GB of GPU memory. It needs an NVIDIA RTX 30 series or newer GPU (compute capability 8.6 or higher). Only the RTX 3050 has been tested. Older NVIDIA cards, AMD and Intel GPUs are not supported, and there is no CPU fallback.

1. Download `nano-transcribe-cuda-windows-x64.zip` from Releases and extract it to a writable folder. The included executable is unsigned. Compare the ZIP's SHA-256 with the published checksum.
2. Install 64-bit Python 3.12 if needed. Check that `python --version` shows 3.12.
3. Open PowerShell in the extracted folder and run setup once. Allow several GB of free disk space for PyTorch, the models and generated engine files.

```powershell
.\setup.cmd
```

Setup creates a local Python environment, installs NumPy and PyTorch with CUDA 12.4, checks the GPU, verifies both model downloads by SHA-256 and prepares the engine. The first setup requires internet access. If a download is interrupted, run `setup.cmd` again. Keep the generated folders in place.

Copy an English **16 kHz, mono, signed 16-bit PCM WAV** into the folder, then run

```powershell
.\run.cmd ".\episode.wav" ".\episode.txt"
```

The runner writes `episode.txt` and `episode.txt.timings.json`. The wrapper refuses to overwrite either file. Choose a new output name for each run. For MP3, video or other sample rates, convert first with [FFmpeg](https://ffmpeg.org/).

```powershell
ffmpeg -i episode.mp3 -ac 1 -ar 16000 -c:a pcm_s16le episode.wav
```

After setup, transcription runs locally. No API key, cloud transcription service or audio upload is required. The engine produces plain text without speaker labels or word timestamps. Only use trusted local model files and recordings.

## How the engine works

- GPU voice activity detection finds pauses and divides speech into chunks of up to 28 seconds.
- Custom CUDA kernels compute spectral features and run a packed INT8 encoder that skips padding. Setup converts the Q8_0 weights to the engine's own INT8 layout.
- The decoder batches up to 384 chunks and replays CUDA graphs. The two-hour test fit in one batch of 339 chunks.
- The Windows runner overlaps file reads and GPU work. Python prepares the weights and kernels, then the native executable reuses them. Keep the Python environment because it supplies CUDA runtime libraries.

## Benchmark

The original comparison used one two-hour English podcast, the same Nano Q8_0 weights, and a 4 GB RTX 3050 Laptop GPU. Each median covers three fresh processes after one warm-up. Setup, compilation and audio conversion are excluded.

| Engine | Median wall time | Word error rate |
| --- | ---: | ---: |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) 0.6.0, Vulkan, CPU speech detection, sequential chunks | 146.860 s | 3.347% |
| Optimized C++ and CUDA engine | 6.437 s | 3.342% |

**22.8× faster on this recording.** The v0.1.1 release build took 6.220, 6.247 and 7.281 seconds (median 6.247). An earlier check of v0.1.0 took 7.244, 7.499 and 8.223 seconds (median 7.499), so expect timing to vary between sessions. Every run produced byte-identical text to the original optimized output.

On a second, shorter recording, transcribe.cpp took 26.771 s and this engine 1.566 s (17.1× faster), both with a 2.408% word error rate.

Word error rate was computed with [jiwer](https://github.com/jitsi/jiwer) after OpenAI Whisper's English text normalizer, against a 21,006-word reference for the two-hour recording. Performance varies with hardware, workload and recording length. The small error-rate difference on one recording does not establish a general accuracy improvement.

The recording, reference and transcripts are excluded. To time your own WAV after setup, run the following from PowerShell. The first run warms up the engine.

```powershell
$times = foreach ($i in 0..3) {
    $output = "bench-$i.txt"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    .\run.cmd ".\episode.wav" $output
    if ($LASTEXITCODE -ne 0) { throw "Run $i failed" }
    $timer.Stop()
    if ($i -gt 0) { $timer.Elapsed.TotalSeconds }
}
($times | Sort-Object)[1]
```

## Build from source

Use [Zig 0.13.0](https://ziglang.org/download/) for Windows x64. With `zig` and Python 3.12 available in the terminal, run

```powershell
.\build.cmd
.\setup.cmd
```

`asr_runner.cpp` contains the native runner. `prepare_engines.py` contains the CUDA source, kernel compilation and weight packing. `fetch_models.py` pins the upstream revisions and checksums. If you change the kernels or weights, rerun setup before transcribing. For a stage breakdown set `$env:ASR_PROFILE = "1"` before running the command.

## Models and licensing

The engine code is available under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for Silero VAD. Product names are trademarks of their owners.

Model files are downloaded separately and retain their own terms.

- [Cohere Transcribe 2.0 Nano Q8_0 GGUF](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf) from Handy, based on [Cohere's model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache 2.0).
- [Silero VAD v6.2 F32 GGUF](https://huggingface.co/handy-computer/silero-vad-v6.2-gguf) from Handy, based on [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).

The Windows release includes runtime license notices. No model weights, NVIDIA libraries or Python packages are bundled.
