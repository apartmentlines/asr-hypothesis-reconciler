# Rebuilding the corpus

Run from the repository root in the selected Python 3.12 pyenv environment. The
runtime wheel excludes this directory, the audio, and all model dependencies.
Use a local filesystem with SQLite WAL locking. The database contains caller
identifiers in relative paths, private transcripts and raw protocol data.
Keep the directory private even when exporting text without paths.

```bash
umask 077
python -m pip install -r pipeline/requirements-py312-linux.txt
root=/media/hunmonk/storage/model-fine-tunes/assembler-training-data
work=/media/hunmonk/storage/model-fine-tunes/assembler-metadata
mkdir -p "$work/whisper-tiny"
db="$work/voicemail.sqlite"
model=parakeet-tdt-0.6b-v2.nemo
revision=c00e38779b028d48624b08ab3d9909952db43901
curl -fLsS "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/$revision/$model" -o "$work/$model"
revision=169d4a4341b33bc18d8881c4b69c2e104e1cc0af
for file in config.json generation_config.json preprocessor_config.json model.safetensors
do
  curl -fLsS "https://huggingface.co/openai/whisper-tiny/resolve/$revision/$file" -o "$work/whisper-tiny/$file"
done
python -m pipeline.collect index "$root" "$db"
python -m pipeline.collect tdt "$root" "$db" --model "$work/$model"
python -m pipeline.collect ctc "$root" "$db" --workers 10
python -m pipeline.language "$root" "$db" "$work/whisper-tiny"
python -m pipeline.windows "$root" "$db"
python -m pipeline.prepare "$db" "$work/text"
python -m pipeline.verify "$work/text" "$work/export-audit.json"
python -m pipeline.audit "$db"
```

Check the active NIM image and the bridge before capture. The recorded configuration
is `nvcr.io/nim/nvidia/parakeet-0-6b-ctc-en-us:3.1.0` at
`ws://127.0.0.1:8080/ws`, locale en-US, bridge v1, interim results, automatic
punctuation and word time offsets. Each stream receives 80 ms frames of PCM16
mono at 16 kHz as fast as the bridge accepts them, then one EOS. Input at 8 kHz
is resampled with soxr for both models. These are accelerated offline replays,
so arrival offsets measure host processing time and cannot estimate live speech
latency. No audio or transcripts are sent to a remote inference service.

Index once per corpus. Re-running the index checks source hashes and split
membership. Use a fresh database if changing models, preprocessing or bridge
configuration. Separate stages can run concurrently. Run only one writer per
stage. An interrupted stage resumes from its last durable recording or batch.
The TDT collector loads NVIDIA's original [Parakeet TDT v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
checkpoint with SHA-256 verification. It uses full files sorted by duration,
greedy decoding with word timestamps and no feature dither. Local
[Whisper tiny](https://huggingface.co/openai/whisper-tiny) estimates language
on the first 30 seconds only. It does not provide labels for assembly.

## Reading the data

* `audio` stores one record per relative path. The stable ID is the path SHA-256.
  The PCM hash covers exactly the data sent to both models. The connected
  components of caller numbers and nonempty duplicate PCM determine split
  membership before windowing. Caller number is an imperfect speaker proxy.
* `tdt` contains the pseudo-label and word evidence in seconds. `ctc` stores
  complete event arrays with separate monotonic arrival offsets, sequence numbers,
  segment identities, timing in milliseconds and a checked terminal byte count.
  Use `pipeline.corpus.unpack` for zlib-compressed JSON columns. The `ready` view
  joins both sources. Optional human references have their own table.
* `language` and `selection` record acoustic and text screening. Quarantine likely
  Spanish if the strongest acoustic language is Spanish or Lingua's English vs
  Spanish text comparison gives Spanish at least 0.90 on four or more words.
  Also quarantine other languages, English probability below 0.5, missing lexical
  labels, exact duplicates, empty audio and TDT words ending more than 240 ms
  beyond the recording. Short utterances and code switching
  remain difficult. Do not filter held-out items by model agreement.
* `text/{train,dev,test,excluded}.jsonl.gz` each contain one object per file
  with ID, split, group, language evidence, exclusion reason, TDT pseudo-label
  and ordered text events. For standalone replay supply the record ID as both
  stream and capture ID on each projected event. This view deliberately omits
  acoustic evidence. Raw events are always recoverable from SQLite.
* `windows` contains two independent WS decodes per selected recording of
  10–26 seconds, cut at the midpoint with 0–3.2 seconds of overlap. Offsets are
  half-open sample indices at 16 kHz. The subset is fixed before screening and
  includes disjoint controls. Segment finals are authoritative within their own
  clip. Only the overlap between the two clip transcripts needs stitching.

## External reference set

Use [LibriSpeech test-clean](https://www.openslr.org/12/) by V. Panayotov,
G. Chen, D. Povey and S. Khudanpur (CC BY 4.0) separately. It provides published
read-speech references, with different acoustics and vocabulary from voicemail.
The importer verifies the published archive checksum before reading it.

```bash
curl -fLsS https://www.openslr.org/resources/12/test-clean.tar.gz -o "$work/test-clean.tar.gz"
python -m pipeline.librispeech "$work"
python -m pipeline.collect ctc "$work/test-clean" "$work/external.sqlite" --workers 3
python -m pipeline.windows "$work/test-clean" "$work/external.sqlite"
```

## Training and evaluation

After completing the window runs and voicemail export, train both numeric
rankers from scratch. The original pilot and the first 1,411 TDT outputs used
NeMo's default greedy CUDA graphs and batches of up to 360 audio seconds.
Following a decoder failure the remaining batches used the same checkpoint,
with CUDA graph decoding disabled and a 300-second ceiling. The collector
uses that second configuration for new runs. Per-recording batch sizes and
all source outputs are preserved. GPU re-inference can vary. Replaying a
stored trace is deterministic.

```bash
python -m pip install --no-deps -e .
mkdir -p reports
python -m pipeline.pairs "$db" train
python -m pipeline.train "$db" "$work/models"
python -m pipeline.evaluate "$db" dev "$work/models" reports/dev.json
python -m pipeline.evaluate "$db" test "$work/models" reports/test.json
python -m pipeline.evaluate "$work/external.sqlite" external "$work/models" reports/external.json
```

The optional host comparison requires the bot's package and dependencies on
the import path. For example, from the assembler repository

```bash
bot="$PWD/../prisma-voice-bot/orchestrator"
export PYTHONPATH="$PWD:$PWD/src:$bot:$HOME/.pyenv/versions/pvb-orchestrator/lib/python3.12/site-packages"
python -m pipeline.compare_bot "$db" reports/bot-test.json
python -m pipeline.compare_bot "$work/external.sqlite" reports/bot-external.json --external
python -m pytest -q -p pipeline.bot_test "$bot/tests/test_recognition_assembly.py" \
  "$bot/tests/test_transcript_assembler.py" "$bot/tests/test_asr_continuation.py" \
  "$bot/tests/test_asr_evidence.py" "$bot/tests/test_asr_eos_signal.py"
```

Do not use `pipeline.bot_test` during the comparison itself. It redirects the
host import for the behavioral test suite only.
