# Terminal-Bench 2.1 benchmarks

`itsy` is benchmarked against Harbor's [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2) datasets (`NovitaAI/tb21-code-debug`, `NovitaAI/tb21-file-recovery`, `NovitaAI/tb21-systems-security`, and `NovitaAI/tb21-data-science`) using a local 9B model on Ollama with a 32k context window and sequential execution (`--n-concurrent 1`) so results reflect a single consumer GPU setup.

No task-specific prompts, command workarounds, or per-task tuning are used.

## Test environment

- Agent binary: static `itsy` (`x86_64-unknown-linux-musl`), compared across `v0.2.0`, `v0.2.7`, `v0.2.9`, `v0.2.12` (`1cba1e6`/`9da8cd2`), `v0.2.13` (`83f7446`), `v0.2.14` (`ef52036`, superseded), `v0.2.15` (`48f9fca`, superseded), and `v0.2.16` (exact restoration of `v0.2.13`)
- Model: `mimo-v2.6:latest` (9.0B Q4_K_M GGUF, 5.8 GiB VRAM)
- Server: local Ollama (`OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `LLAMA_ARG_CACHE_RAM=0`)
- Hardware: AMD Radeon RX 9070 / 9070 XT (16 GB VRAM, ROCm)
- Container runtime: rootless Podman via Harbor (`--n-concurrent 1`)

## Fast regression suite (3m 24s)

Runs 3 tasks x 1 attempt (120s per-trial cap) to catch runtime, tool, or protocol regressions in under 5 minutes. Snapshot: [`.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.9/`](../.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.9/).

| Task | Difficulty | `v0.2.7` agent time | `v0.2.9` result | `v0.2.9` agent time |
| --- | --- | --- | --- | --- |
| `fix-git` | Easy | 30.2s | Pass (`1.0`) | 18.0s |
| `git-leak-recovery` | Easy-Medium | 100.2s | Pass (`1.0`) | 66.9s |
| `pypi-server` | Medium | 90.6s | Pass (`1.0`) | 68.1s |
| **Total** | | **3/3 (4m 57s wall clock)** | **3/3 (100%)** | **3m 24s wall clock** |

## Release suite (5 difficulty tiers x 2 attempts)

Runs 5 tasks spanning Easy to Hard x 2 attempts = 10 sequential trials (210s per-trial cap, 0 exceptions). Snapshots: [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.13/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.13/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.15/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.15/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.14/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.14/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-post-v0.2.11/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-post-v0.2.11/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/), and [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/).

For context, the table includes published scores from [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (5 attempts per task on Terminal-Bench 2.0 using a 4x larger 35B MoE model, `Qwen3.6-35B-A3B` IQ2_XXS). Because the models, dataset revisions, and attempt counts differ, treat the reference column as directional context rather than an apples-to-apples comparison.

| Task | Difficulty | `v0.2.9` (9B, 2x) | `v0.2.12` (9B, 2x) | `v0.2.14` (superseded) | `v0.2.15` (superseded) | `v0.2.13` / `v0.2.16` (9B, 2x) | `v0.2.13` trial times | `smallcode` ref (35B, 5x) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fix-git` | Easy | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | 1/2 (50%) | **2/2 (100%)** | 68.8s pass, 21.8s pass | 4/5 (80%) |
| `git-leak-recovery` | Easy-Medium | **2/2 (100%)** | **2/2 (100%)** | 1/2 (50%) | **2/2 (100%)** | **2/2 (100%)** | 18.6s pass, 32.4s pass | 5/5 (100%) |
| `pypi-server` | Medium | 1/2 (50%) | **2/2 (100%)** | 0/2 (0%) | 1/2 (50%) | **2/2 (100%)** | 38.3s pass, 99.8s pass | 5/5 (100%) |
| `cobol-modernization` | Medium-Hard | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 210.1s timeout, 210.1s timeout | 4/5 (80%) |
| `kv-store-grpc` | Hard | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | 60.7s pass, 31.6s pass | 2/5 (40%) |
| **Overall** | | **7/10, Pass@2 80%** (15m 44s) | **8/10, Pass@2 80%** (17m 04s) | **5/10, Pass@2 60%** (28m 51s) | **6/10, Pass@2 80%** (18m 35s) | **8/10, Pass@2 80%** (16m 00s) | **0 exceptions, 0 non-COBOL warnings** | **20/25 (80.0%)** |

An apples-to-apples audit of 210s Release Suite runs showed every release branch after `v0.2.13` regressed relative to `v0.2.13`. Four pre-`v0.2.14` runs (`v0.2.9` through `v0.2.13`) solved 31/32 (96.9%) non-COBOL trials with zero non-COBOL timeouts, and a follow-up 8-trial probe on `v0.2.13` (`83f7446`) added 7/8 (`15/16` = 93.8% combined, 4/4 on `pypi-server`, 0 non-COBOL timeouts). By contrast, `v0.2.14` dropped to 5/10 (28m 51s, 34/48 = 70.8% across six branch runs, Fisher exact `p = 0.0031`), `v0.2.15` scored 6/10 (18m 35s), and a `v0.2.16-rc` branch combining solo-tested candidates scored 4/10 (23m 45s, 0/2 on `kv-store-grpc`, 27 non-COBOL warnings). `v0.2.16` restores the exact `v0.2.13` (`83f7446`) source tree, prompts, and tool schemas, superseding both `v0.2.14` and `v0.2.15`.

## Tier-2C Multi-Dataset Capability Eval Suite (`v0.2.16` / `v0.2.17` baseline)

Because Tier-1 (`10/10`) and the 4-task Tier-2R guardrail (`4/4` on solvable tasks) are saturated at 100%, `v0.2.17` adds an unsaturated **20-task Capability Eval Suite** ([`capability-20.json`](../.agents/skills/terminal-bench-2-1/suites/capability-20.json)) spanning all four Harbor Terminal-Bench 2.1 datasets (`temp=0`, seeds `42` and `101`, `240s` cap, strictly sequential `--n-concurrent 1`) plus a stratified 12-task `--fast` subset and paired statistical evaluation (`pass@k`, `pass^k`, exact two-sided McNemar test, task-clustered bootstrap 95% CIs, KV-cache hit rate, and prefill/decode timings via opt-in anonymised local telemetry).

Snapshots: [`.agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42/`](../.agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42/) and [`.agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.17-t0s101/`](../.agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.17-t0s101/).

| Dataset | Tasks | `s42` (`t=0`) | `s101` (`t=0`) | Combined (`k=2`, 40 trials) | Notes |
| --- | --- | --- | --- | --- | --- |
| `NovitaAI/tb21-code-debug` | 6 | 1/6 (16.7%) | 0/6 (0.0%) | 1/12 (8.3%) | `pypi-server` pass (s42); `cancel-async-tasks` 5/6 (both), `build-pmars` 3/4 & 2/4, `prove-plus-comm` 2/4 (both), `torch-pipeline-parallelism` 2/4 (both) |
| `NovitaAI/tb21-systems-security` | 6 | 4/6 (66.7%) | 2/6 (33.3%) | 6/12 (50.0%) | `fix-code-vulnerability` & `sqlite-with-gcov` 2/2; `openssl-selfsigned-cert` & `constraints-scheduling` 1/2; `largest-eigenval` 23/27 (s42) |
| `NovitaAI/tb21-file-recovery` | 4 | 1/4 (25.0%) | 0/4 (0.0%) | 1/8 (12.5%) | `log-summary-date-ranges` 1/2; `financial-document-processor` 6/7 (s42) |
| `NovitaAI/tb21-data-science` | 4 | 2/4 (50.0%) | 1/4 (25.0%) | 3/8 (37.5%) | `modernize-scientific-stack` 2/2; `portfolio-optimization` 1/2; `mteb-retrieve` 0/2 (1/2 tests s42) |
| **Total** | **20** | **8/20 (40.0%)** | **3/20 (15.0%)** | **11/40 (27.5%)** | **`pass@2 = 40.0%`**, **`pass^2 = 15.0%`**, **54.2% mean partial**, 0 exceptions, 95.2% KV hit (94.6% steady, 12 drops), 760k uncached prompt / 369k completion tokens |

## Tier-1 host micro-bench (`v0.2.12` to `v0.2.17`)

To track edit accuracy, KV-cache efficiency, and per-call latency without container overhead, `itsy` runs a 10-task containerless host micro-benchmark ([`micro_bench.py`](../.agents/skills/fast-eval-loop/scripts/micro_bench.py), 6 core + 4 stress tasks, 40 assertions; earlier versions ran the 6-task core subset, 23 assertions):

| Version | Tasks | Assertions | Wall clock | Tool calls | Wasted / Warnings |
| --- | --- | --- | --- | --- | --- |
| `v0.2.12` (6-task core) | 6/6 | 23/23 | 104.2s | 48 | 0 |
| `v0.2.13` / `v0.2.16` (6-task core, warm) | **6/6** | **23/23** | **78.1s** | **50** | **2** |
| `v0.2.15` (superseded, 6-task core) | 6/6 | 23/23 | 84.3s | 40 | 0 |
| `v0.2.16` / `v0.2.17` (10-task full, `t=0, s=42`) | **10/10** | **40/40** | **160.9s** | **86** | **0 warns, 0 errs, 90.8% steady KV, 0 drops** |

KV-cache stabilization in `v0.2.13` cut Tier-1 wall clock by 25% (`104.2s` to `78.1s`). Although `v0.2.15` reduced tool calls on the host micro-bench, it degraded Release Suite accuracy to 6/10, so `v0.2.16` and `v0.2.17` keep the proven `v0.2.13` agent runtime intact while adding opt-in local-only anonymised telemetry and unsaturated capability evals.

## Full 89-task Terminal-Bench 2.1 sweep and timeout escalations

All 89 unique tasks across all four Harbor Terminal-Bench 2.1 datasets have been exercised sequentially on local 9B `mimo-v2.6:latest` at 300s to 360s, with selected timeouts escalated to 450s, 600s, and 720s to separate `itsy` harness defects from 9B capability limits:

| Dataset | Tasks | Unique passed on 9B | Passed tasks |
| --- | --- | --- | --- |
| `NovitaAI/tb21-code-debug` | 32 | 8/32 | `fix-git`, `git-leak-recovery`, `pypi-server`, `kv-store-grpc`, `headless-terminal`, `build-pmars`, `prove-plus-comm`, `cancel-async-tasks` |
| `NovitaAI/tb21-file-recovery` | 9 | 2/9 | `log-summary-date-ranges`, `multi-source-data-merger` |
| `NovitaAI/tb21-systems-security` | 22 | 5/22 | `nginx-request-logging`, `openssl-selfsigned-cert`, `constraints-scheduling`, `largest-eigenval`, `fix-code-vulnerability` |
| `NovitaAI/tb21-data-science` | 26 | 3/26 | `modernize-scientific-stack`, `mteb-retrieve`, `portfolio-optimization` |
| **Total** | **89** | **18/89** | |

- Tasks unblocked after general-purpose fixes and timeout escalations: `prove-plus-comm` (218.7s at 450s), `multi-source-data-merger` (142.2s at 450s after shell stdin isolation cut 60s shell hangs from 8 to 0), and `constraints-scheduling` (77.6s at 450s).
- Confirmed 9B capability limits after escalating timeouts to 600s to 720s with zero `itsy` crashes: `cobol-modernization` (600s), `build-cython-ext` (479.1s at 720s), `overfull-hbox` (514.9s at 720s), `custom-memory-heap-crash` (669.8s at 720s), `polyglot-rust-c` (720s), `extract-elf` (600s), `financial-document-processor` (93.2s at 600s), `filter-js-from-html` (298.3s at 600s), `adaptive-rejection-sampler` (6/9 tests at 600s), `sparql-university` (2/3 tests at 600s), `query-optimize` (3/6 tests at 600s), `train-fasttext` (183.6s at 600s), and `video-processing` (329.3s at 600s).

## Failure notes and variance

Across all 10 trials in `tb21-release-post-v0.2.11` and `tb21-release-v0.2.9`, there were zero crashes, zero Harbor exceptions, and zero harness-induced failures. Across 122 post-`v0.2.11` sequential trials covering 62 unique tasks, only one Harbor exception occurred (`NonZeroAgentExitCodeError`, exit 137 on `hf-model-inference` at 600s, where the agent's own `/proc` killer script matched `"sentiment"` in `itsy`'s `-p` prompt string and sent `SIGKILL` to `itsy`).

- `cobol-modernization` (0/2): `mimo-v2.6` compiles and runs GnuCOBOL and inspects the binary `.DAT` layout, but does not finish a byte-identical Python port even when given a 600s timeout.
- Run-to-run variance: a 9B model has substantial sampling variance on small suites and single-attempt slices. On the `1cba1e6` binary that scored 8/10 (2/2 on `fix-git`, `git-leak-recovery`, `pypi-server`, and `kv-store-grpc`) on the release suite, two 3-task fast runs at 120s landed at 2/3 (5m 26s, `pypi-server` timeout) and 1/3 (4m 12s, `fix-git` picked the wrong dangling commit and `pypi-server` timed out), while `d36ba6c` scored 3/3 in 3m 06s and the final review commit (`9da8cd2`) scored 3/3 in 2m 45s (0 exceptions). A 13-task final re-check across the three non-`code-debug` suites on `1cba1e6` at 300s passed 4/13 (`log-summary-date-ranges`, `nginx-request-logging`, `modernize-scientific-stack`, `portfolio-optimization`) with 0 exceptions.

## Changes in `v0.2.13` to `v0.2.17`

- **`v0.2.17` (evaluation & opt-in local telemetry infrastructure):** Added strictly opt-in, local-only, completely anonymised harness telemetry (`[telemetry].enabled = false` by default; zero network calls, zero prompts/paths/PII/args; records only numeric token/KV-cache/timing counts and closed enums), preserved Ollama SSE `timings` (`prompt_ms`/`predicted_ms`) in `model_client`, added the unsaturated 20-task multi-dataset Terminal-Bench 2.1 Capability Suite (`run_capability_bench.sh` + `--fast` 12-task subset), paired statistical comparison (`eval_compare.py`: `pass@k`, `pass^k`, exact two-sided McNemar, task-clustered paired bootstrap 95% CIs, KV-cache & token economics), and slim baseline archiving (`archive_baseline.py`). Zero changes to agent prompts, tool schemas, or loop behaviour relative to `v0.2.13`/`v0.2.16`.

- **`v0.2.13` (KV-cache stabilization):** Started Direct mode (`>16k`) directly on the compact 14-tool `plan` schema from Call #1, cached static `messages[0]` per session with workspace bootstrap and capped `AGENTS.md`/`CLAUDE.md` instructions, pinned per-turn `<itsy:context>` by user-message index, disabled the default LLM clarifier, skipped background LLM auto-titling on local endpoints, and consolidated workspace-aware post-edit verification (`itsy.rs`, `prompts.rs`, `governor.rs`, `verification.rs`).
- **`v0.2.14` and `v0.2.15` (superseded):** Experimental agent harness changes (`v0.2.14` at 5/10, `v0.2.15` partial revert at 6/10, and a follow-up `v0.2.16-rc` branch at 4/10) regressed against `v0.2.13` on the 210s Release Suite.
- **`v0.2.16` (restoration of `v0.2.13`):** Restored the exact `v0.2.13` (`83f7446`) runtime, tools, prompts, configuration docs, and Harbor benchmark adapter while preserving the archived Release Suite baselines in git history.

## Changes in `v0.2.12` (`1fbc32e`..`9da8cd2`)

General-purpose fixes uncovered during the 89-task Terminal-Bench 2.1 sweep:

- Isolated Unix persistent-shell commands from `bash`'s command pipe via absolutized private `0600` temp scripts sourced with `</dev/null` and immediate RAII cleanup, guarded fallback wrapping for empty commands and trailing backslashes, and withheld trailing partial sentinel prefixes on `stdout` so concurrent `stderr` reads cannot split the sentinel (`shell_session.rs`).
- Linearized `ShellSession::drain()` from `O(N^2)` to incremental scanning with 8 KiB chunked reads and UTF-8 multi-byte carryover, and capped oversized output before regex sanitization (`shell_session.rs`).
- Rejected identical no-op replacements (`old_str == new_str`) in `read_and_patch`, gave `exec_bash` a 5s grace margin when a command's explicit `timeout N` is near `bash_timeout`, clarified killed-command and `timeout 180` guidance on bash timeouts, and aligned `exec_run`'s interactive-stdin check with `exec_bash` (`executor.rs`).
- Disclosed live secret redaction with an explicit footer (and line numbers for `read_file`) only when real secrets are redacted (skipping `[REDACTED:...]` tokens and `<placeholder>` templates), added line-preserving multi-line PEM redaction across slices, and redacted `diagnose_patch_mismatch` snippets (`security.rs`, `executor.rs`).
- Normalized common built-in tool argument aliases (`file_path`/`file`/`filename` -> `path`, `cmd` -> `command`, `old_string`/`new_string` -> `old_str`/`new_str`, including empty deletions and `null` fallbacks) consistently across execution and cycle/loop hashing without touching MCP/plugin tools, and reported received keys when `path` is missing (`executor.rs`, `agent_loop.rs`, `itsy.rs`).
- Fixed agent-loop control flow: excluded empty responses from cycle detection and safely deduplicated empty-response retries, hardened the mid-task unfinished-intent guard with word boundaries and polite-closing exclusions, banned all distinct digit-normalized patterns in a 4-command stagnant bash sweep (cleared on workspace edits), and stopped `check_no_progress` / `check_workspace_progress` from suggesting wrap-up when the latest batch errored (`agent_loop.rs`, `itsy.rs`).

## Changes between `v0.2.7` and `v0.2.9`

The main runtime, context, and tool fixes between `v0.2.7` and `v0.2.9`:

- Hardened SSE streaming and loop guards in `model_client` and `agent_loop`: cut prefix-by-prefix `reasoning_is_looping` false positives across 467 real traces from 4.07% to 0.21%, tightened `output_is_degenerating` against arrays, hex buffers, and Markdown tables, tracked output-loop retries separately so attempt 2 cannot drop the turn, and retained elevated `recovery_temp` across single probes.
- Wired server-reported `prompt_tokens` into `mid_turn_evict_with_tokens` to evict dense disassembly or code tool outputs before mid-turn compaction thrashes Ollama's KV cache, and fixed `compact_mid_turn` to preserve the active turn's user goal, keep large parallel `tool_calls` batches intact, summarize tool-only turns, and carry forward prior compressed summaries.
- Fixed tool execution, persistent shell, and dedup edge cases: preserved CRLF endings and box-drawing `│ ` lines in `read_and_patch`, masked heredocs and quotes in foreground-server and GNU `timeout` scans, handled multiline loops, `find -delete`, and `/tmp` heredocs in `dedup`, waited for draining stderr/stdout readers in `ShellSession`, and added per-call `run_with_timeout`.
- Anchored dynamic context retrieval to the latest real user message across `[SYSTEM]`, `[AUTO-]`, `[DECOMPOSE]`, and `[SEMANTIC-REVIEW]` steers for KV-cache stability, and fixed stale `patch` prompt references to `read_and_patch`.
- Hardened CLI, session, path, and MCP safety in `v0.2.8` (plus non-blocking fullscreen launch and bounded `code_graph` auto-indexing in `v0.2.10`).

## Reproducing locally

Build the static Linux binary and run either tier sequentially:

```bash
# 1. Build static musl binary (portable across benchmark containers)
podman run --rm \
  -v "$PWD:/src:Z" -w /src \
  -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
  docker.io/library/rust:alpine \
  sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'

# 2. Tier-2R 4-task regression guardrail (~4.5 min)
./.agents/skills/terminal-bench-2-1/run_canary_bench.sh

# 3. Tier-2C 20-task multi-dataset capability suite (--fast for 12-task subset)
./.agents/skills/terminal-bench-2-1/run_capability_bench.sh

# 4. Tier-3 release suite (5 tiers x 2 attempts)
./.agents/skills/terminal-bench-2-1/run_release_bench.sh
```

Note for Ollama users on 16 GB RAM hosts: set `LLAMA_ARG_CACHE_RAM=0` in `/etc/systemd/system/ollama.service.d/override.conf` so `llama-server` does not cache gigabytes of old prompt KV snapshots in host RAM between benchmark tasks.
