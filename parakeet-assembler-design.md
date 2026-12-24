# Parakeet Streaming Transcript Assembler

## 1. Objective

Build a low-latency, local transcript assembler that converts successive Parakeet partial and final recognition events into one coherent transcript. Preserve spoken words, resolve overlapping windows and revisions, and avoid introducing unsupported text.

**Recommended approach:** deterministic temporal and lexical alignment, augmented by a small learned scorer for ambiguous decisions. Do not use a generative LLM as the primary assembler.

## 2. Establish the event contract first

Capture real events from the deployed runtime before selecting an algorithm. Determine whether partials are cumulative, incremental, rolling-window, or segment revisions; whether finals cover an utterance or only a segment; and whether timestamps are available on partials. These properties are runtime-dependent, not guaranteed by the Parakeet model alone.

- Cumulative partial: replace the provisional segment.
- Incremental delta: append according to the documented contract.
- Rolling window: align and reconcile overlapping audio.
- Complete authoritative final: replace the corresponding utterance; no stitching necessary.
- Segment final: replace and commit only its covered interval.

Never infer final coverage from the word `final` alone.

## 3. Architecture

```mermaid
flowchart TD
 A[Parakeet events] --> B[Runtime adapter and normalization]
 B --> C[Segment and coverage tracking]
 C --> D{Unambiguous event?}
 D -->|Yes| E[Deterministic replace or append]
 D -->|No| F[Temporal and lexical candidate alignment]
 F --> G{Ambiguous alignment?}
 G -->|No| H[Constrained path selection]
 G -->|Yes| I[Lightweight learned scorer]
 I --> H
 E --> J[Transcript state]
 H --> J
 J --> K[Live preview and finalized transcript]
```

Maintain a bounded mutable tail and a committed prefix. Keep raw events for replay and debugging, but do not repeatedly process the entire session. The learned scorer must never override an authoritative final within its known coverage.

## 4. Normalized event schema

```typescript
interface Word {
  text: string;
  startMs?: number;
  endMs?: number;
  confidence?: number;
}
interface RecognitionEvent {
  sessionId: string;
  eventId: string;
  sequence: number;
  segmentId?: string;
  kind: 'partial' | 'final';
  semantics: 'snapshot' | 'delta' | 'window' | 'unknown';
  audioStartMs?: number;
  audioEndMs?: number;
  text: string;
  words?: Word[];
}
```

Normalize chunk-relative timestamps to a common audio timeline. Keep event arrival time separate from audio time. Do not fabricate missing word boundaries; token emission times may be used as approximate anchors. Preserve original casing and punctuation alongside normalized matching tokens.

## 5. Deterministic baseline

1. Deduplicate event IDs; handle stale and out-of-order events according to the runtime contract.
2. Identify the segment or audio interval affected by the event.
3. Apply direct replacement for known snapshots and authoritative finals.
4. For overlapping windows, generate candidate alignments using monotonic dynamic programming with match, substitution, insertion and deletion operations.
5. Score candidates using lexical similarity, temporal proximity, neighboring matches, confidence and window-edge distance. Use a soft timestamp penalty rather than exact equality; initially test tolerances of 80–240 ms where appropriate.
6. Select a coherent path through the candidate graph. Preserve intentional repetitions at distinct audio positions.
7. Apply changes only to the affected region. Treat absent words near a window edge as uncertain rather than automatically deleted.
8. Use LocalAgreement (initially two successive aligned hypotheses) to stabilize preview text, not as a substitute for authoritative finalization.
9. On end of stream, flush pending text and explicitly mark any region lacking final coverage as provisional or incomplete.

For text-only events, use semi-global overlap alignment and event ordering. Require stronger lexical anchors before destructive edits. If competing alignments are indistinguishable, retain the best supported hypothesis and expose uncertainty rather than silently deleting text.

## 6. Learned reconciliation: recommended first model

Start with a small gradient-boosted tree model (LightGBM or XGBoost) that scores candidate alignment operations. This is cheaper to train and easier to inspect than a Transformer. Integrate its scores into the same constrained dynamic-programming decoder used by the baseline.

### Features

| Feature group | Examples |
|---|---|
| Lexical | Exact match, normalized edit distance, phonetic similarity |
| Temporal | Start-time difference, interval overlap, timestamp availability |
| Context | Neighboring token agreement, local sequence similarity |
| Evidence | Number of distinct windows supporting a word, decoder confidence |
| Position | Distance from window edges, relative token position |
| Event | Final status, segment identity, revision order |

Avoid treating repeated cumulative partials as independent votes. Missing metadata must be explicitly represented.

### Outputs and constraints

Predict scores for same spoken position, distinct spoken position, substitution, insertion and deletion candidates. Decode the highest-scoring valid monotonic path; emit original observed tokens only. Preserve known finalized regions and chronological order. Calibrate the score margin on held-out data and fall back to deterministic behavior when uncertain.

## 7. Neural upgrade if justified by evaluation

If the tree scorer fails on context-dependent ambiguities, train a compact encoder-only Transformer over a bounded set of aligned hypotheses. Prefer scoring competing graph edges or word alternatives over independent KEEP/DROP tags, which cannot guarantee ordering or consistency.

Suggested starting configuration (not benchmarked):

```yaml
layers: 4
hidden_size: 128
attention_heads: 4
feedforward_size: 256
vocabulary_size: 8192
max_sequence_length: 512
output: candidate_edge_scores
runtime: ONNX Runtime
quantization: INT8
```

Approximate size: 1–2 million parameters, depending on embeddings and heads. Encode hypothesis boundaries, relative audio position, event type and missing-metadata indicators. Use constrained decoding to select observed words; never allow free-form generation. Process only ambiguous local regions. A copy constraint prevents novel token generation, but does not guarantee semantic correctness or prevent erroneous omissions.

## 8. Training pipeline

- Replay licensed, reference-transcribed audio through the exact deployed Parakeet streaming configuration. Capture every event, window boundary and available token timestamp.
- Include spontaneous speech, disfluencies, repeated phrases, names, long dictation, silence and realistic chunk boundaries.
- Align hypotheses to human references using temporal information where available. Generate candidate-operation labels; exclude or downweight ambiguous alignments.
- Train the scorer on candidate pairs/edges, including hard negatives such as legitimate repeated phrases and near-identical overlaps.
- Split by speaker and recording before generating windows to prevent leakage. Keep a separate domain-specific test set.
- Start with roughly 10,000 utterances and scale based on learning curves. Offline ASR pseudo-labels may supplement training but must not replace human references for evaluation.
- Train with and without timestamp features to support text-only deployments.

If a reference word appears in no hypothesis, a copy-constrained assembler cannot recover it. Measure this oracle limitation separately from assembly errors.

## 9. Evaluation and performance gates

Compare four variants on identical recorded event streams: authoritative-final-only (where meaningful), deterministic text alignment, timestamp-aware alignment, and alignment plus learned scoring. Add the neural scorer only if warranted.

| Metric | Proposed acceptance criterion |
|---|---|
| Word error rate | Improve over the strongest applicable baseline on held-out rolling-window streams |
| Duplicate and omission rates | Reduce assembly-induced errors without increasing legitimate repetition loss |
| Final authority | Zero violations on known authoritative coverage |
| Event replay | Identical output for identical normalized input and configuration |
| Latency | Target p95 <= 5 ms for bounded final assembly on target hardware; measure p50/p95/p99 |
| Memory | Bounded active state independent of session duration, excluding output and optional logs |

Latency is an engineering target, not an observed result. Benchmark tokenization, feature extraction, alignment, model inference and reconstruction together, with warm and cold sessions reported separately. Measure preview churn and stabilization delay independently of final accuracy.

### Required regression cases

| Input pattern | Expected behavior |
|---|---|
| `I need to` → `I need to go` (snapshot) | I need to go |
| `I need to check the apartment` → `to inspect the apartment tomorrow` (overlap) | I need to inspect the apartment tomorrow, if overlap and correction are supported |
| `very very good` | Preserve both occurrences of very |
| Partial `a blue car`; complete final `a black car` | a black car |
| Duplicate final event | No duplicate output |
| Late partial after segment final | Do not overwrite committed segment |
| Missing timestamps or ambiguous repeated anchor | Conservative fallback; uncertainty recorded |
| Stream closes without final | Flush best supported provisional tail with incomplete status |

## 10. Implementation roadmap

1. **Instrument:** capture real Parakeet payloads and establish coverage semantics. Create replay fixtures.
2. **Baseline:** implement the runtime adapter, deterministic aligner, final authority and state machine. Benchmark existing libraries against the same fixtures.
3. **Timestamp support:** expose token/word timing if the runtime supports it, and compare accuracy against text-only alignment.
4. **Learned scorer:** train and integrate the tree model only if the baseline leaves material errors.
5. **Neural experiment:** compare the tiny encoder against the tree scorer using identical candidate graphs and test data.
6. **Production:** quantize where useful, bound the mutable window, add diagnostics and regression tests, and retain a deterministic fallback.

## 11. Existing implementations and research to inspect

- [WhisperStreaming HypothesisBuffer](https://github.com/ufal/whisper_streaming/blob/main/whisper_online.py): timestamp-aware hypothesis buffering and LocalAgreement.
- [MLX Audio NeMo alignment](https://github.com/Blaizzy/mlx-audio/blob/main/mlx_audio/stt/models/nemo/alignment.py): overlapping token sequence alignment.
- [asr-dedup](https://docs.rs/asr-dedup/latest/asr_dedup/): Rust sliding-window deduplication baseline.
- [Microsoft Hypothesis Stitcher](https://www.microsoft.com/en-us/research/publication/hypothesis-stitcher-for-end-to-end-speaker-attributed-asr-on-long-form-multi-talker-recordings/): learned fusion of overlapping hypotheses.
- [Microsoft NeuralSpeech / FastCorrect 2](https://github.com/microsoft/NeuralSpeech): non-autoregressive multi-hypothesis correction research.
- [sherpa-onnx online recognizer](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/python/sherpa_onnx/online_recognizer.py): richer streaming result interfaces to investigate if using that runtime.

These are leads from the preceding research, not newly verified dependencies or tested integrations. Check current APIs, licenses and compatibility before reuse.

## 12. Open decisions and limitations

The exact Parakeet runtime, event semantics, timestamp availability, target CPU/GPU, language mix and representative failure traces are unknown. The architecture therefore assumes a runtime adapter and supports both timestamped and text-only input. The tree-first approach, model dimensions, dataset size and latency targets are proposed design choices rather than measured findings. No model has been trained or benchmarked for this specification.

**Decision:** implement and measure the deterministic baseline first. Add learned scoring only where actual replay data demonstrates that it improves ambiguous overlap resolution. If complete authoritative finals already contain the entire utterance, bypass stitching for final output entirely.
