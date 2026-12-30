# Agents: transcribe local audio on this machine

This repo is a local Whisper dictation tool. Live dictation stays in `ditado.py`.
To turn a file already on disk into text, call `transcrever.py`. Do not send the
audio to a remote transcription API, and do not start `ditado.cmd` for this.

The CLI is non-interactive. Progress goes to **stderr**. The transcript goes to
**stdout**. Exit codes are stable.

It does not open the microphone, does not write `historico/`, and does not stop
a running dictation service. It loads its own copy of the model and exits.

## Preconditions

- Repo cloned, `.venv` created, `pip install -r requirements.txt`.
- Model already in the Hugging Face cache (`local_files_only=True`). Default
  model is `large-v3-turbo` from `config.py`. One-time download:

  ```
  .venv\Scripts\python -c "from faster_whisper import download_model; download_model('large-v3-turbo')"
  ```

- `vocabulario.json` is optional. If it exists, its `prioritarios` become
  `hotwords` and `initial_prompt`, and `correcoes` run after transcription.
- `wav` PCM works without ffmpeg. `mp3`, `m4a`, `ogg`/`opus` (WhatsApp),
  `mp4`, `webm` need ffmpeg on PATH (or the WinGet install `gravar.ps1` already
  looks for). PyAV often opens these without a separate ffmpeg, but ffmpeg is
  the fallback.

CPU is a first-class path. `--device auto` (the default) uses CUDA when
`ctranslate2` sees a GPU, otherwise CPU with `int8`. Force CPU with
`--device cpu`. On a CPU-only PC you do **not** need to edit `config.py`.

## Windows PowerShell

From the repo folder:

```
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\audio.ogg"
```

JSON with segments and timestamps:

```
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\audio.ogg" --json
```

Several files, or a folder:

```
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\a.wav" "C:\path\to\b.mp3" --json
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\pasta" --json
```

Subtitles, or write a file and still print stdout:

```
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\audio.m4a" --srt
.\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\audio.m4a" --vtt --saida "C:\path\to\audio.vtt"
```

Same thing through the wrapper:

```
.\transcrever.cmd "C:\path\to\audio.ogg" --json
```

Capture stdout only (progress stays on the console / stderr):

```
$texto = .\.venv\Scripts\python.exe -u .\transcrever.py "C:\path\to\audio.ogg" --quiet
```

## Windows cmd

```
.venv\Scripts\python.exe -u transcrever.py "C:\path\to\audio.ogg"
.venv\Scripts\python.exe -u transcrever.py "C:\path\to\audio.ogg" --json
transcrever.cmd "C:\path\to\audio.ogg" --json
transcrever.cmd "C:\path\to\pasta" --srt --saida "C:\path\to\legendas"
```

## Useful flags

| Flag | Meaning |
| --- | --- |
| `--json` | stdout JSON: `texto`, `segmentos[{inicio,fim,texto}]`, duration, device |
| `--srt` / `--vtt` | subtitles on stdout |
| `--saida PATH` / `-o` | also write the result; several inputs need a folder |
| `--idioma pt` | language code; default is `config.PARAMETROS["language"]` |
| `--modelo small` | other cached model; `small` is faster on CPU if you pre-fetched it |
| `--device cpu` | force CPU even if a GPU exists |
| `--device cuda` | force GPU; exit 5 if CUDA is missing |
| `--sem-vocabulario` | ignore `vocabulario.json` |
| `--recursivo` | when the input is a folder, walk subfolders |
| `--quiet` | less stderr |

`--json`, `--srt` and `--vtt` are mutually exclusive.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | every input transcribed |
| 1 | bad flags / usage |
| 2 | path missing, or folder with no audio files |
| 3 | model not in the local cache |
| 4 | decode or transcription failed (partial JSON may still be on stdout) |
| 5 | `--device cuda` but CUDA/cuBLAS is not usable |

## What not to do

- Do not run `ditado.py` or `ditado.cmd` to transcribe a file.
- Do not pass `--device cuda` on a PC with no NVIDIA GPU.
- Do not expect the first call to download a model: this CLI is offline.
- Do not parse stderr as the transcript.
