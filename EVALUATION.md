# Version 0.1.0 evaluation

## Release decision

Use the deterministic assembler for the deployed Parakeet CTC route. All
258,900 voicemail hypotheses were **segment snapshots**. Stitching these as
independent clips would violate their scope. The assembler preserves the
upstream transcript policy and returns explicit uncertainty and incomplete
coverage. There is no demonstrated recognition improvement on this route.

The bundled rankers are opt-in for independent overlapping windows. Both
improved word error in that experiment. The text-only model increased the
overall deletion rate slightly on voicemail. The timed model kept that rate
flat. A production improvement claim for voicemail still needs independently
reviewed domain transcripts. No neural model was trained. The deployed format
has no ambiguous window seams, and these experiments did not establish a
remaining context-dependent failure that warrants a neural decoder.

## Corpus and checks

The inventory covered 8,138 WAV files, including 12 with no samples.
All 8,126 nonempty inputs (71.38 hours) were processed by NVIDIA Parakeet
TDT 0.6B v2 and the local English NIM CTC 0.6B v3.1.0 via WS bridge v1.
There were 222,772 partials, 36,128 finals, 81 boundary events and 8,126
successful terminal events. All but two hypotheses had some word timing.
The separate text-only export audit replayed all 8,126 traces twice, with
identical previews and results, no sequence gaps and no lexical final
authority violations. The audit included the excluded recordings.
Raw observations and model hashes remain private. See the
[collection procedure](pipeline/README.md).

TDT returned 288 blank transcripts. CTC emitted no hypotheses for 334 inputs.
They disagreed on the presence of text for 136 inputs, available through
the SQLite view `review_queue`. Silence, background sound, non-English speech
and recognizer errors are possible. A nonblank pseudo-label is not proof of
speech. No missing words were filled in by generation.

| Partition or primary exclusion | Files |
|---|---:|
| Train | 5,734 |
| Development | 886 |
| Test | 877 |
| Likely Spanish | 265 |
| Other or uncertain language | 231 |
| Empty audio | 12 |
| Missing lexical pseudo-label after language screening | 115 |
| Invalid TDT timing after language screening | 18 |

The last exclusion was applied following a full-corpus timing audit. Of 32
recordings with word ends more than 240 ms beyond the audio, 14 were already
excluded. The other 18 included 15 train, one development and two test clips.
The snapshot evaluation was rerun after that audit. No overlap pair changed.
The filters are independent of the assembler's output. Caller/duplicate groups
do not cross partitions. Actual speaker identities and language labels are
unverified. A caller can use several numbers. Language screening can miss
code switching or classify short speech incorrectly.

## Original streams

Evaluation normalizes each whitespace token by case folding and discarding
non-alphanumeric characters. It does not expand numbers. WER is the sum of
substitutions, deletions and insertions divided by total reference words.
The voicemail metric measures **disagreement with TDT**. LibriSpeech uses
published read-speech text, a separate domain and an independent reference.

| Set | Files | Finals checked | Final only | Text | Timed | Missing from all hypotheses |
|---|---:|---:|---:|---:|---:|---:|
| Voicemail test | 877 | 4,149 | 16.507% | 16.508% | 16.508% | 4.73% |
| LibriSpeech test-clean | 2,620 | 2,920 | 3.020% | 3.020% | 3.020% | 1.31% |

Missing-word rates count reference tokens whose normalized type appears
nowhere in any observed hypothesis. This lower bound ignores order and
multiplicity. Four voicemail captures retained provisional speech. Final-only
scoring drops such evidence. There were **zero authority violations and zero
replay differences** on these sets. The text and verification evidence matched
the installed voice bot at revision `26ac9fb` for all 3,497 test captures.
The compatibility harness ran 102 bot tests in a separate process.

The voicemail raw preview withdrew 1.343 words per update on average.
Two-observation agreement reduced this to 0.679. Median and p95 stabilization
delays were one and three events. Accelerated replays cannot establish
microphone-to-preview latency.

## Independent window experiment

Two independent CTC decodes cover each 10–26 second utterance. The two
windows have a midpoint cut and an overlap of 0 to 3.2 seconds. Each clip
uses its last lexical snapshot per segment. Only the join is uncertain.
Reference timing never enters inference. This is a stress test of a different
capture contract from the original single-stream route.

Each semi-global DP path proposes an observed-token copy boundary. The two
45-tree LightGBM models learn which boundaries minimize normalized word edits
to the training pseudo-label. All-tied examples contribute no labels. Within
a recording, preferred and competing paths each share one unit of weight.
Of 1,121 training pairs, 789 provided 4,175 informative text paths and 638
provided 3,447 timed paths. The models use 17 numeric features including
path cost, anchor counts, lexical diversity, timing availability and distance,
gaps, substitutions, window positions, and confidence. Exported predictions
were checked against LightGBM to absolute tolerance 1e-9.

Development calibration on 336 pairs selected a zero margin in both modes.
The top probability must still be at least 0.5 and strictly above the runner-up.
Ties, weak scores and proposals losing a unique local word from the baseline
fall back to deterministic alignment. Models are trained and selected without
using the test recordings.

| Window policy | Voicemail, 342 pairs | LibriSpeech, 350 pairs |
|---|---:|---:|
| Concatenate clips | 28.40% | 14.77% |
| Text alignment | 22.82% | 3.60% |
| Text alignment + ranker | 22.55% | 3.11% |
| Timed alignment | 22.63% | 3.44% |
| Timed alignment + ranker | 22.42% | 3.09% |

On voicemail the text model changed the repeated-insertion rate from 0.518%
to 0.410% and deletions from 11.068% to 11.102%. Timed scoring changed
repeated insertions from 0.666% to 0.552%, with deletions at 10.833% in both
cases. A repeated insertion is an edit-aligned inserted word seen among the
preceding eight output words. The count of lost adjacent repeated pairs was
unchanged at 88 of 100 on voicemail and one of four externally. That high
voicemail loss also occurred with naive append. It cannot be attributed to
the stitcher alone. These measures are proxies for assembly errors.

Paired 95% bootstrap intervals for model minus corresponding baseline WER,
in percentage points, used 2,000 group resamples. Voicemail (95 groups) was
−0.480 to −0.093 for text and −0.433 to −0.062 for timed. LibriSpeech (23
speakers) was −0.807 to −0.238 and −0.481 to −0.242 respectively. These
intervals measure sampling variability, not pseudo-label correctness.

## Performance

AMD Ryzen 9 3950X, Python 3.12.16. Times below are milliseconds for in-memory
replay. Session-first measurements include construction. They exclude Python
startup and loading the reusable model. Window finals include tokenization,
bounded alignment, any scoring and output construction. Scoped event times
include bridge normalization. File I/O, network and ASR inference are outside
the assembly budget.

| Voicemail test operation | p50 | p95 | p99 |
|---|---:|---:|---:|
| First event and session construction | 0.099 | 0.140 | 0.177 |
| Subsequent events | 0.267 | 1.159 | 1.954 |
| Scoped final | 0.238 | 0.961 | 1.446 |
| End-of-stream render | 0.008 | 0.013 | 0.019 |
| Text window final | 0.958 | 1.399 | 1.470 |
| Text window final + ranker | 1.045 | 1.471 | 1.683 |
| Timed window final | 1.403 | 2.247 | 2.367 |
| Timed window final + ranker | 1.445 | 2.326 | 2.593 |

The measured final p95 values met the 5 ms engineering target. This is a
local benchmark, not a hard real-time guarantee. The active window is capped
at 24 tokens per side. The output, incoming snapshot size and requested
full-text renders can grow. Regression tests check long streams, provisional
flush, repeated speech, invalid timing, revisions, deltas and stale events.

Machine-readable reports are in [reports](reports/). The distributed JSON
rankers contain numeric decisions only. The raw voicemail database, audio
and example utterances are excluded from the package.
