# Terminal-Bench 2.1 benchmarks

`itsy` is benchmarked against Harbor's [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2) datasets (`NovitaAI/tb21-code-debug`, `NovitaAI/tb21-file-recovery`, `NovitaAI/tb21-systems-security`, and `NovitaAI/tb21-data-science`) using a local 9B model on Ollama with a 32k context window and sequential execution (`--n-concurrent 1`) so results reflect a single consumer GPU setup.

No task-specific prompts, command workarounds, or per-task tuning are used.

## Test environment

- Agent binary: static `itsy` (`x86_64-unknown-linux-musl`), compared across `v0.2.0`, `v0.2.7`, `v0.2.9`, `v0.2.12` (`1cba1e6`/`9da8cd2`), `v0.2.13` (`83f7446`), and `v0.2.14` (`ef52036`)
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

Runs 5 tasks spanning Easy to Hard x 2 attempts = 10 sequential trials (210s per-trial cap, 0 exceptions). Snapshots: [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.14/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.14/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-post-v0.2.11/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-post-v0.2.11/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/), and [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/).

For context, the table includes published scores from [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (5 attempts per task on Terminal-Bench 2.0 using a 4x larger 35B MoE model, `Qwen3.6-35B-A3B` IQ2_XXS). Because the models, dataset revisions, and attempt counts differ, treat the reference column as directional context rather than an apples-to-apples comparison.

| Task | Difficulty | `v0.2.0` (9B, 2x) | `v0.2.9` (9B, 2x) | `v0.2.12` (`1cba1e6`, 2x) | `v0.2.14` (`ef52036`, 2x) | `v0.2.14` trial times | `smallcode` ref (35B, 5x) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fix-git` | Easy | 1/2 (50%) | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | 36.3s pass, 72.7s pass | 4/5 (80%) |
| `git-leak-recovery` | Easy-Medium | 2/2 (100%) | **2/2 (100%)** | **2/2 (100%)** | 1/2 (50%) | 17.0s fail (4/5), 103.8s pass | 5/5 (100%) |
| `pypi-server` | Medium | 1/2 (50%) | 1/2 (50%) | **2/2 (100%)** | 0/2 (0%) | 210.2s timeout, 210.2s timeout | 5/5 (100%) |
| `cobol-modernization` | Medium-Hard | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 210.2s timeout, 210.1s timeout | 4/5 (80%) |
| `kv-store-grpc` | Hard | 2/2 (100%) | **2/2 (100%)** | **2/2 (100%)** | **2/2 (100%)** | 36.9s pass, 27.2s pass | 2/5 (40%) |
| **Overall** | | **6/10 (60.0%), Pass@2 80.0%** (24m 51s) | **7/10 (70.0%), Pass@2 80.0%** (15m 44s) | **8/10 (80.0%), Pass@2 80.0%** (17m 04s) | **5/10 (50.0%), Pass@2 60.0%** (28m 51s) | **0 exceptions** | **20/25 (80.0%)** |

Single 2-attempt runs on a 9B model have wide variance (two `v0.2.14` development runs at `0dca381` and `8452a3f` scored 6/10, and `v0.2.13` scored 8/10 while a byte-identical Call #1 ablation scored 5/10). Across 126 sequential Harbor trials on the four non-COBOL release tasks, pass rates held steady at 37/49 (75.5%) on `v0.2.11..v0.2.13` versus 58/77 (75.3%) on `v0.2.14` iterations, with `kv-store-grpc` remaining 100% and dropping to 27.2s–36.9s per passing trial.

## Tier-1 host micro-bench and Tier-2 canaries (`v0.2.12` to `v0.2.14`)

To measure harness speed and edit quality without container noise, `itsy` now tracks a 6-task containerless host micro-benchmark ([`micro_bench.py`](../.agents/skills/fast-eval-loop/scripts/micro_bench.py), 23 assertions) and targeted borderline Harbor canaries (`fix-code-vulnerability`, `openssl-selfsigned-cert`, `cancel-async-tasks`):

| Suite | `v0.2.12` | `v0.2.13` (`83f7446`) | `v0.2.14` (`ef52036`) |
| --- | --- | --- | --- |
| **Tier-1 host micro-bench (6 tasks, 23 assertions)** | 6/6, 104.2s, 48 calls, 0 waste | 6/6, 78.1–90.7s, 44–50 calls, 0–2 waste | **6/6, 75.4s, 37 calls, 0 waste** |
| **Tier-2 `canary-ss` (`fix-code-vulnerability` + `openssl-selfsigned-cert`)** | — | 0/2 | **2/2 (100%)** |
| **Tier-2 `cancel-async-tasks`** | — | 0/1 | **1/1** on `8452a3f` (3/4 across late runs) |

KV-cache stabilization in `v0.2.13` cut average tool-call latency by 24% on the host micro-bench (`104.2s` to `80.5s`), and `v0.2.14`'s tool pruning, edit feedback, and static workspace onboarding cut total tool calls from 48 to 37 while unblocking both `fix-code-vulnerability` and `cancel-async-tasks` on 9B.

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

## Changes in `v0.2.13` and `v0.2.14` (`7b38ae3`..`ef52036`)

General-purpose harness improvements validated through the 4-tier eval loop (unit/replay checks, 6-task host micro-bench, borderline Harbor canaries, and the release suite):

- Preserved local single-slot KV prefix caches across turns in `v0.2.13`: started Direct mode (`>16k`) directly on the compact `plan` tool schema from Call #1, cached static `messages[0]` per session with workspace bootstrap and capped `AGENTS.md`/`CLAUDE.md` instructions, pinned per-turn `<itsy:context>` by user-message index, disabled the default LLM clarifier, skipped background LLM auto-titling on local endpoints, and consolidated workspace-aware post-edit verification (`itsy.rs`, `prompts.rs`, `governor.rs`, `verification.rs`).
- Upgraded edit and read ergonomics in `v0.2.14`: added post-edit context snippets, mismatch diagnostic windows, multi-match previews, and exact byte-span indentation-resilient matching in `read_and_patch`, plus large-file symbol outlines in `read_file`, structural diagnostic signposts in truncated outputs, and a native `ignore` + `regex` fallback for `search` and `find_files` (`executor.rs`, `file_state.rs`).
- Reduced prompt bloat and wasted turns: pruned overlapping zero-use tools from the `plan` toolset (14 to 10 tools), injected a static workspace layout and `PATH` runtime inventory in session bootstrap, added deterministic lossless local JSON tool-arg repair without extra LLM calls, and preserved failure tails and CWD drift notices across compaction and persistent shell calls (`tools.rs`, `bootstrap.rs`, `repair.rs`, `compaction.rs`, `shell_session.rs`).
- Hardened reasoning, loop, and completion guards: added word-trigram collapse and backtrack-cue detection (Pass D) plus 45s mid-stream and empty-delta SSE stall guards, added masked pipe-failure and filter-pipe loop detection, exempted intentional signal-test exits from doom-loop escalation, added TOML and shell syntax checks to auto-validate, and added a subdirectory-aware pre-completion workspace hygiene gate (`model_client.rs`, `agent_loop.rs`, `early_stop.rs`, `governor.rs`, `verification.rs`).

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

# 2. Fast regression suite (<= 5 min)
./.agents/skills/terminal-bench-2-1/run_fast_bench.sh

# 3. Release suite (5 tiers x 2 attempts)
./.agents/skills/terminal-bench-2-1/run_release_bench.sh
```

Note for Ollama users on 16 GB RAM hosts: set `LLAMA_ARG_CACHE_RAM=0` in `/etc/systemd/system/ollama.service.d/override.conf` so `llama-server` does not cache gigabytes of old prompt KV snapshots in host RAM between benchmark tasks.
