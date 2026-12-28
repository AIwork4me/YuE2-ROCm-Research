# Evidence index — windows-native-r3

| file | sha256 | description |
|---|---|---|
| BLOG_CLAIMS.md | b81ffb39907ec4b82bf1e5efbcd0f87bbcb990b470b0af105d19ca0d86eda34d | blog-ready claims |
| BRIDGE_LISTENING.json | 68d84032b7f6002c3f13c81f26e151632af09d25a0c55694dd979f35236c6411 |  |
| BRIDGE_READY.json | 272a9a515cdf19a63ee252175212aec0f14af0074cfea325046678c810e849a5 |  |
| engine_identity.json | bca77cf42e7aebe2d734ce30dfeb47605d764a2b2ee4439c1f54f92b87ff5db7 |  |
| EVIDENCE_ASSEMBLY.json | 23ab6a9216f42d46e02cbf8ec017cf0718fbb005f4811756d7fcb38f3b076f41 |  |
| EXECUTION_LEDGER.jsonl | 1e252451eba3894426f4e4cd9bb2edc2dacab725e673e6469625e56f1adac7b6 | supervisor ledger |
| FINAL_ACCEPTANCE.json | e8cd7694d21d46a1622a93315cf7007aee522d848b8cfbf479d74afa8c350abf | gate table |
| FINAL_REPORT_ZH.md | 4d180bebe57503e710ffb18586086daedccc5ee61d2ab0936105cf44a93d4478 | final report (Chinese) |
| fused_sdpa_probe.json | 287bac190234c66ceab4720b31f077804827f323002edd34fa1f37c29afe9973 | SDPA backend probe (MATH / default / flash / efficient, each in its own process) |
| PROGRESS.json | a7cfcdb84bb6283e2ac967cb30860b8b81323e403e26bca916e2231a19c974b7 | last progress snapshot |
| protocol.json | 4feb1e7c8409153f06773c4197666b250f09f5d865339643e3a01fd9f1935428 | frozen evaluator protocol written by wsb_eval.py (code_files, asset hashes, config) |
| q3o.environment.json | dcbb99897348e4bda9ddc33e167cd50d135dfec92021cac3d0825145fdf82470 | frozen verify_environment receipt of the control-plane worker |
| Q3O_ANOMALIES.csv | 235ec6655111bcdce3ff077a80de7f4274214de8e4b80e7d65982d4e6484ae23 | per-song differences vs the historical reference |
| Q3O_AUDIO_ENCODER_VALIDATION.json | da79c7346b3da336b145e9f415363ddead8fd38ecdfc6a9deef0085057712e5d | real songs through the GPU audio tower vs CPU bf16 |
| Q3O_CALIBRATION.csv | fb51f3d878538f48ce153b63bbba43a2fabf8edfde5b8b1b1d9125988a650f09 | 8 slots x 3 repeats: scores, dims, tokens, hashes, canary |
| Q3O_COMPONENT_LOADING.json | 16782bf872dc3f0adacdc0a5e35f08e99009ed1c1703f8210673be86b25e7f14 | what is loaded where (talker/code2wav absent, visual on CPU, 48 MoE blocks) |
| q3o_control_journal.jsonl | ce1af81a30ab8a0c4d829957544601ef3a98d7496eac4d1a58a4d505348362c1 | control-plane journal (headless shims, bridge events, exits) |
| Q3O_COVERAGE.json | dc738474a8ccd186f60ae3bb46969376b7615c3b7d729c60fe054b300a648155 | collection-level validation (384/384, single engine, single fingerprint) |
| Q3O_CROSS_DEVICE_COMPARISON.csv | f8c9ba1afef1c7915524ee90d54e3c0a8d15850307873e979b7eae41ab156966 | same-audio comparison with the W7900D v1.3 reference |
| Q3O_CROSS_DEVICE_COMPARISON.json | 92b1ecbb7a6ca19a412280e99b674a7e6fdd62c01fa44b47ee666cc6c325fb44 |  |
| Q3O_CROSS_DEVICE_REPORT.md | 381e234e3002b7eae94640c87220909bf7411fd859ad5af97a2d13a3f4ec78ab |  |
| Q3O_DISTRIBUTION.json | 8f55f90d714fb803facbe8dcda74507c7e6636e7b5c42dcf4af7031cae945234 | Q3O distribution, dimensions, language, cross-device summary |
| Q3O_EXPECTED_AUDIO_LENGTHS.json | 6cba35ff61e67f6003cb4c49026a12d987cb8b967ebc07abbf6240855e2afd00 | independent full-audio decode: samples, PCM sha256 per slot |
| Q3O_FAILURES_AND_RETRIES.jsonl | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | invalid receipts and reasons (expected empty) |
| q3o_frozen_worker.log | 12055db4eebe83fc87fa37ea8b790dac29e4404cefbd94e644106f5b9a7cda8e | frozen worker log |
| Q3O_MEMORY_PLACEMENT.json | 75c90516a7147ab83584116a8afc300824346c14a45a09a8a2bd63f68c5fa366 | placement receipt + committed memory after load |
| Q3O_MEMORY_TIMELINE.csv | 986048dbdbcc6c36325daba8e832acfe430997962cd24e660d61fd7a1a7fb784 | 2-s sampler: torch allocated/reserved, WDDM committed, process private, system available |
| Q3O_MISSING_VALUE_CHECK.json | a6d99ee5d8abc7b6e8c10de5b98da96aba22dcc1899383423ddc321539a2d347 | missing-value audit |
| Q3O_REPEATABILITY.json | 7cce5a7addd274184aca19bbba8b5ba28865fcc64d40e6cb2ee90642ea318c83 | bit-level repeatability across attempts |
| Q3O_RESULTS_B.jsonl | 9334a2ec9f46182a854d8dbeb61be5454024c303ad7fe23b905dae7ed54b3a9a | 384 valid Q3O rows (projected receipts) |
| Q3O_RUNTIME_384.csv | 58f085a5fe9797fb13f8a93e9adb4045158886692dc46dcdcceea77329c949f4 | per-song runtime: tokens, frames, seconds, memory, fingerprint, canary |
| Q3O_THINKER_GPU_VS_CPU.json | 35f229cab7b63c8b1c43ff36648911102ba92071ee2d9907baea4be1865f665f | full 30B thinker GPU bf16 vs CPU bf16, 7 teacher-forced steps on B_p020_c1 |
| q3o_win_worker_journal.jsonl | 021b835f026d7ac93273cad9a4435e272b1d3db92843d104a04fddb1c6422ca7 | worker journal (canaries, guards, decode progress) |
| Q3O_WINDOWS_ENGINE.md | 276767e49da09774f0670b6c20e44bd269c3f067f08ccec7d2b478b94ebeeb1c | engine architecture, inherited numbers, platform decisions, equivalence evidence |
| Q3O_WINDOWS_MEMORY_BUDGET.csv | aa7a57a21482d80844955e9197bc35bded39d7729b7c1951df51d4c7d215590f |  |
| Q3O_WINDOWS_MEMORY_BUDGET.json | a6c1dda70d392d9a8dbd00ad090c75242b9b615c42f65f6d4818afdf767b4bdd |  |
| REMOTE_VERIFICATION.json | 7faa405983dbc4b8c4bc99094027db92fe45b4fe09184c7a8f8834393c8d5b8f | clean-clone recompute result |
| RUN_IDENTITY.json | 9f62aab971169be5cd30f94b0000a30d7b31224c8b7ffb3ceb98c2eeb3c20a13 | run identity (code hashes, protocol sha) |
| SLOT_REGISTRY.json | 379cd566388e4c23d0ceb1a942c8545a609c290bfb2e43dd784c183158f303d9 | preregistered slots with expected full-audio lengths |
| WATCHDOG_TIMELINE.csv | 628d2b404198b4e650ec5d5e5b2e8c9f15d7d04485f2f94a23a4fd2ede33890d | Windows memory watchdog timeline |
| WATCHDOG_TRIP.json | d7114ad174cf7ac38352cdabf9c955320d0dbe700a1950e025d37b95928bbcec | watchdog end state |
| WINDOWS_BRIDGE_HELLO.json | 507ff893c9c4a83dfeeb4432c96f02a1e0ed73f6196df1397f49265ab61deb3b |  |
| WINDOWS_ENVIRONMENT.json | d92cf3bebf0afb764818f2d1d5ffb8fb64758e08739bdb5ae0d879fc13e9f02f | measured Windows / driver / CPU / GPU / memory / disk / env identity |
| WINDOWS_MODEL_IDENTITY.json | c55caff853eb794c3bbec8ea348e45e76927bdc331c6a30ace92c95f6e36244f | 23/23 asset sha256 verification |
| WINDOWS_NUMERICAL_VALIDATION.md | a1f21f4671a4838ff3651810d35282e32e9b683408648d59114cf04418099173 | human-readable numerical validation report |
| WINDOWS_PLATFORM_BASELINE.json | d816787a1ae715a5c81ee73f2e0eebbc89438b451904d6b0e7247ffde44fdf7a | aggregated verdicts + per-test statistics + SDPA backend probe |
| WINDOWS_PLATFORM_MATRIX.csv | 0500c27db63743c77f83475965b072617e74a93625afbb93d0d518c0476e3ae0 | per-test pass/fail of the 8x30 numerical audit |
| WINDOWS_PLATFORM_PROCESSES.csv | 6457ac6cde3cb912d659d9f9624c8c224aa26abd575285ba079fa9ae8a778311 | one row per fresh process of the audit |
| WINDOWS_REQUIREMENTS.lock | be21b92adfd1cb4111990349907a7ec5ca761bf83915ae127ed00e1d51610c63 | pip freeze of the q3o_win_r3 interpreter |
| WINDOWS_RUNTIME_FINGERPRINT.json | f9f33b91046ccb965eaf12e6034df90383a31da8a4e0a1ee608ba97a2f7aaad9 | torch / HIP / GPU / arch / driver / SDPA flags fingerprint and its sha256 |
| WSB_BOOTSTRAP_CI.csv | 59b426ea49659ddf95db6338854c98a7a23196f399420696c85afa074ce24d55 | 20,000-resample prompt-cluster CIs |
| WSB_FIVE_METRICS_SUMMARY.csv | 3848935603c3319b013b7765a426dcf8a00a9478f36ebb21cc3fd8ef79eca8e7 | five-metric tables (all/selected/language/candidate) with bootstrap CIs |
| WSB_FIVE_METRICS_SUMMARY.json | f3d842c3b7fefdaa2cf3c21fc52831f5bff7e670761f39f30177602209668583 |  |
| WSB_LANGUAGE_BREAKDOWN.csv | bc7114fb4b3e1178d0c621774fa82fc3a9eeeec0a4a9e26b0a5baa27d6b8d085 | zh / en strata |
| WSB_SELECTION_AUDIT.json | 029a3f5d589dc07870c8a8d85ccc0e2b913e3cf09a4ebb51b374d07205acc0da |  |

The manifest covers all other files, including this index. The checked-in remote receipt identifies its original input commit. See PR #59 for the latest verification.

