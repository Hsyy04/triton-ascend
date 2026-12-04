# 分析 KDA shape4/5 性能劣化

> 在a5-ta上的\~/test/Q3TritonKernel下， 有下面的测试case：\
> tests/fla_perf/kda_kernels/chunk_kda_bwd_kernel_intra/test_chunk_kda_bwd_kernel_intra_perf.py::test_chunk_kda_bwd_kernel_intra_perf, 我希望分析这个例子的shape4/shape5劣化原因
> 你让ta-coder对\~/code/triton-ascend-syy的test和mainhub/main-dev出包, 然后让ta-tester先浮现出test较main-dev的劣化现象.

<details><summary>88 previous messages</summary>

> 我会让 TA-coder 用 `ta-build-wheel` 给两个版本出包，让 TA-tester 用 `q4-operator-performance` 先在同一张卡上复现性能差异。先跑 shape4 的两个版本，再跑 shape5，保留日志和可用的 IR。
>
> <details><summary>Ran 8 commands</summary>
>
> - Ran `Get-Content C:/Users/WINDOWS/.codex/skills/ascend-precision-debugging/SKILL.md -TotalCount 100; Get-Content C:/Users/WINDOWS/.codex/skills/q4-operator-performance/SKILL.md -TotalCount 130`
> - Ran `Get-ChildItem -Name; rg --files -g '*kda*' -g '*AGENTS.md'`
> - Ran `rg --files analysis | rg '(report|README|summary|comparison|findings|shape4.*(csv|md)|shape5.*(csv|md))$'`
> - Ran `Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/test-source/test_chunk_kda_bwd_kernel_intra_perf.py | Select-String 'shape4|shape5|parametrize' -Context 2,3; Get-Content C:/Users/WINDOWS/.codex/skills/q4-operator-performance/references/a5-ta.md -TotalCount 120`
> - Ran `Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/same-input-replay/per-shape/shape4.md; Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/same-input-replay/per-shape/shape5.md`
> - Ran `rg --files analysis | rg 'kda.*\.(md|csv|tsv)$' | Select-Object -First 90; Get-Content C:/Users/WINDOWS/.codex/skills/npu-kernel-analysis/SKILL.md -TotalCount 115`
> - Ran `Get-Content analysis/kda-shape6-current-20261124/build/README.md -TotalCount 80; Get-Content analysis/kda-shape10-shape2-cv-20261126/build/README.md -TotalCount 75`
> - Ran `rg --files analysis | rg 'kda.*(scripts|origin|provenance)' | Select-Object -First 65; rg -n 'mainhub/main-dev|triton-ascend-syy' analysis -g '*.md' | Select-Object -First 20`
>
> </details>
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `Get-Content C:/Users/WINDOWS/.codex/skills/ta-build-wheel/SKILL.md -TotalCount 100`
> - Ran `Get-ChildItem analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis -File | Select-Object Name; Get-ChildItem analysis/kda-shape6-current-20261124/ir-analysis -File | Select-Object Name; Get-Content analysis/kda-shape6-current-20261124/ir-analysis/actual-comparison/report.md -TotalCount 80`
> - Ran `Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/baseline-card6.csv | Select-String '(^|,)shape[45](,|$)'; Get-Content analysis/kda-shape10-shape2-cv-20261126/test/cv-summary.csv -TotalCount 8; Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/test-source/test_chunk_kda_bwd_kernel_intra_perf.py -TotalCount 135`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> 已确认 `test` 基于 `mainhub/main-dev`，两个提交记录的 AscendNPU-IR 版本相同。我会用 `wsl-interop` 核对这两个提交之间的源码差异，等实测后再与执行 IR 对照。
>
> <details><summary>Ran 14 commands</summary>
>
> - Ran `Get-Content C:/Users/WINDOWS/.codex/skills/wsl-interop/SKILL.md -TotalCount 110`
> - Ran `Get-Content C:/dev/node-packing/.agents/skills/wsl-collab-development/SKILL.md -TotalCount 110`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git log --oneline b4e4486da254041f5f555bc9e04a4b85891a1482..ca604fae827457ab1e376982b51150b66bf6f9fd`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git log --stat -2 ca604fae8`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git diff --stat b4e4486da..ca604fae8`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git show ca604fae8`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git diff b4e4486da..ca604fae8 -- third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOptPass.cpp third_party/ascend/lib/DynamicCVPipeline/StandardizeOp.cpp third_party/ascend/lib/DynamicCVPipeline/PlanComputeBlock/ReorderOpsByBlockId.cpp`
> - Ran `rg -n 'func.func.*(@triton|@chunk_kda_bwd_kernel_intra)' kdabwd analysis/kda-shape10-shape2-cv-20261126/test -g '*.ttadapter' | Select-Object -First 24; Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/baseline-card6.csv -TotalCount 12`
> - Ran `Get-ChildItem analysis -Directory | Where-Object Name -Match 'kda|ssbuffer' | Select-Object Name; Get-Content AGENTS.md`
> - Ran `Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/offline_from_baseline.py -TotalCount 140; Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/run_replays.py -TotalCount 105`
> - Ran `Get-ChildItem analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape4 -Recurse -File | Select-Object Name,Length; Get-ChildItem analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape5 -Recurse -File | Select-Object Name,Length`
> - Ran `$old = 'analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base'; rg --no-ignore -o "func\.func (private )?@triton[^ (]*" "$old/shape4" "$old/shape5" -g 'native.mlir' -g 'actual.ttadapter.mlir'; rg --no-ignore -n -o 'scope\.scope : \(\) -> \(\)|parallel_mode = "[^"]*"' "$old/shape4" "$old/shape5" -g 'actual.ttadapter.mlir'`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'add_dynamic_cv_pipeline|compile-on-910-95' ca604fae8 -- third_party/ascend/backend/compiler.py third_party/ascend/lib/DynamicCVPipeline/DynamicCVPipeline.cpp`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -i -E 'fallback|fall back' ca604fae8 -- third_party/ascend/backend/compiler.py third_party/ascend/lib/DynamicCVPipeline/DynamicCVPipeline.cpp`
>
> </details>
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'signalPassFailure|SSBUFFER|scope.scope|packAllLoadUnits|packAllCustomOpUnits' ca604fae8 -- third_party/ascend/lib/DynamicCVPipeline/DynamicCVPipeline.cpp third_party/ascend/lib/DynamicCVPipeline/StandardizeOp.cpp third_party/ascend/lib/DynamicCVPipeline/StandardizeOp/PackMemref.cpp`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'def parse_options|def make_ttir|def make_ttcir|enable_dynamic_cv_pipeline' ca604fae8 -- third_party/ascend/backend/compiler.py`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec bash -lc 'git show ca604fae8:third_party/ascend/backend/compiler.py | sed -n -e 267,296p -e 597,633p -e 1120,1149p -e 1983,2000p'`
> - Ran `$base='analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base'; $entry=Get-Content "$base/shape4/manifest.json" -Raw | ConvertFrom-Json; $entry[0].original_argv; $entry[0] | Get-Member -MemberType NoteProperty | Select-Object -ExpandProperty Name; rg --no-ignore -n -o 'sym_name = "triton[^"]*"|SSBUFFER.{0,110}' "$base/shape4" "$base/shape5" -g 'native.mlir' -g 'exact.log'`
>
> </details>
>
> <details><summary>Ran a command</summary>
>
> - Ran `Get-ChildItem analysis -Directory | Where-Object Name -Match '20261201|shape4'; git status --short`
>
> </details>
>
> 源码差异里有一条直接相关的线索。`test` 顶提交删除了一个回退条件，原条件在 KDA 主 kernel 与 `triton*` 辅助函数共存时触发。历史产物显示 shape4 和 shape5 都有这类辅助函数，本轮会核对两个版本实际走的编译路径。首轮出包遇到 LLVM 缺少 `HiF8`，TA-coder 正用同一套兼容工具链构建两个版本。
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201 -Recurse -File | Select-Object -First 30 FullName,Length`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'dynamic_cv_pipeline\.rc|createDynamicCVPipelinePass|setPassResult' ca604fae8 -- third_party/ascend/lib/DynamicCVPipeline`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -F triton_ascend.dynamic_cv_pipeline.rc ca604fae8 -- third_party/ascend`
> - Ran `$base = 'analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base'; Get-Content "$base/shape4/compile01/native.mlir" -TotalCount 5; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201 -Force -Recurse -File | Select-Object -First 24 FullName,Length`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `Get-Content analysis/kda-shape4-shape5-test-main-dev-20261201/test/scripts/capture.py -TotalCount 180; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201 -Recurse -File | Select-Object -First 20 FullName,Length`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -F 'launch_metadata(' ca604fae8 -- python/triton/runtime python/triton/compiler third_party/ascend/backend`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -i -E 'TRITON_[[:alnum:]_]*(DYNAMIC_CV|SSBUFFER)|(DYNAMIC_CV|SSBUFFER)[[:alnum:]_]*TRITON' ca604fae8 -- third_party/ascend python/triton`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Created a file, edited a file, ran 3 commands</summary>
>
> - Wrote `./analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py` (+59 -0)
> - Ran `rg --no-ignore --no-heading -o 'hivm\.(hir\.)?[^ ]*sync[^ "(]*' analysis/kda-shape10-shape2-cv-20261126/test/candidates -g '*.ttadapter' | ForEach-Object { ($_ -split ':')[-1] } | Sort-Object -Unique; python --version; python analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py --help`
> - Wrote `./analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py` (+1 -1)
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py --help`
> - Ran `Get-Content analysis/kda-intra-6c006-vs-unrevert-20261123/scripts/kda_capture.py -TotalCount 190; rg -n 'REPRO|DUMP|ALWAYS' analysis/kda-intra-6c006-vs-unrevert-20261123/scripts/run_env.sh analysis/kda-shape4-shape5-test-main-dev-20261201/test -g '*.py' -g '*.sh'`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201 -Recurse -File | Select-Object -First 20 Name,Length; Get-ChildItem analysis -Directory | Where-Object Name -Match '20261201' | Select-Object Name`
> - Ran `Get-Content analysis/kda-shape4-shape5-test-main-dev-20261201/test/scripts/benchmark.py | Select-Object -Skip 100 -First 195`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> a5-ta 已核对原始测试入口和两个 `.pt` 输入的哈希。卡 7 预检空闲，wheel 的 Python ABI 也已确认匹配。`test` 构建已进入 TA 插件编译，首包到位后就启动 shape4 第一轮。
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'triton_gather|triton_stride|starts_with\("triton"\)' b4e4486da -- third_party/ascend/lib/DynamicCVPipeline`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'triton_gather|triton_stride|starts_with\("triton"\)' ca604fae8 -- third_party/ascend/lib/DynamicCVPipeline`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git diff b4e4486da..ca604fae8 -- third_party/ascend/lib/DynamicCVPipeline/Common/MemoryEffectsTracker.cpp third_party/ascend/lib/DynamicCVPipeline/Common/Utils.cpp`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'MLIR_ENABLE_DUMP|TRITON_REPRODUCER_PATH|TRITON_KERNEL_DUMP|enable_debug' ca604fae8 -- python/src third_party/ascend/backend/compiler.py`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec bash -lc 'git show ca604fae8:third_party/ascend/backend/compiler.py | sed -n -e 625,705p; git show ca604fae8:python/src/ir.cc | sed -n -e 1847,1929p'`
> - Ran `$root='analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base'; rg --no-ignore -n -o 'ssbuffer\.insertionOptimization[^,}]*|triton_ascend.dynamic_cv_pipeline.rc[^,}]*' "$root/shape4" "$root/shape5" -g '*.mlir' | Select-Object -First 12`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> 为什么要核对输入的哈希值, 以后不要做这种没有意义的检查
>
> 当时核对哈希是为了确认两个 `.pt` 文件和历史测试用的是同一份输入。这轮两个 wheel 会直接读取同一目录下的现有文件，哈希检查是多余的。我会让 TA-tester 去掉这一步，后续同类对照也直接复用现有输入。
>
> <details><summary>Edited 2 files</summary>
>
> - Wrote `./analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py` (+1 -1)
> - Wrote `./AGENTS.md` (+1 -0)
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> `test` wheel 已交给 TA-tester，`main-dev` 已开始增量构建。本轮脚本已移除 `.pt` 哈希检查，我也把这条约定写进了项目的 `AGENTS.md`。
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape4/compile01/native.mlir analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4 --test /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/test/triton-opt --main-dev /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/src/build/cmake.linux-x86_64-cpython-3.11/bin/triton-opt`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'kDynamicCVPipelineRC|kSoftFallback|FallbackReason|enableFallback' b4e4486da -- third_party/ascend/lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp third_party/ascend/lib/DynamicCVPipeline/StandardizeOp.cpp third_party/ascend/include/DynamicCVPipeline/Common/Utils.h`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec bash -lc 'git show b4e4486da:third_party/ascend/lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp | sed -n "45,230p"'`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape4/compile01/native.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug-only=add-dynamic-cv-pipeline -o /dev/null 2>analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log; head -c 8000 analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log'`
>
> </details>
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `Get-Item analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log | Select-Object Length,LastWriteTime; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test -Force -Recurse -File | Select-Object -First 15 Name,Length`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log'; rg -n -i --max-columns 300 'warning:|error:|fail(ed|ure)|unknown memory|unsupported|reject' $p | Select-Object -Last 35; Get-Content $p -Tail 12 | ForEach-Object { $_.Substring(0,[Math]::Min(180,$_.Length)) }`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `Get-Item analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log | Select-Object Length,LastWriteTime; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test -Recurse -Filter measurement.json | Select-Object FullName`
>
> </details>
>
> <details><summary>Edited a file, ran 12 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'DEBUG_TYPE|setFallbackAttr' b4e4486da -- third_party/ascend/lib/DynamicCVPipeline/Common/MemoryEffectsTracker.cpp third_party/ascend/lib/DynamicCVPipeline/SplitDataflowPass.cpp third_party/ascend/lib/DynamicCVPipeline/AnalyzeDataFlow.cpp third_party/ascend/lib/DynamicCVPipeline/SeparateMemoryFromComputePass.cpp`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape4/compile01/native.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug-only=add-dynamic-cv-pipeline,memory-effects-tracker,analyze-data-flow -o /dev/null 2>/tmp/kda-20261201-shape4-cv-trace.log; grep -E "unknown|failed|Enter pass" /tmp/kda-20261201-shape4-cv-trace.log | cut -c 1-260 | tail -15'`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1'; rg -n 'cmd list|fallback|autotun|compiled|FAILED' "$p/pytest.log" | Select-Object -First 20; Get-ChildItem "$p/dump" -Recurse -File | Select-Object -First 24 Name,Length`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1'; $c="$p/cache/7TPZ53CPIBAW232RTNG2GAXEYDMJJ4DMVVCFCBNRGGXSXD2RUYBQ"; Get-Content "$p/pytest.log" -TotalCount 34 | ForEach-Object { $_.Substring(0,[Math]::Min($_.Length,750)) }; rg -m 2 -n -o 'module attributes \{[^}]*\}|hivm\.dynamic_plan|ssbuffer.insertionOptimization' "$c/chunk_kda_bwd_kernel_intra.ttir" "$c/chunk_kda_bwd_kernel_intra.ttadapter"`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -E 'set_enable_buffer_insert_optimization|insertionOptimization' ca604fae8 -- third_party/ascend/python third_party/ascend/include/DynamicCVPipeline`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -F set_enable_buffer_insert_optimization ca604fae8`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec bash -lc 'git show ca604fae8:third_party/ascend/triton_ascend.cc | sed -n "421,438p"'`
> - Wrote `./analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py` (+36 -2)
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1/cache/7TPZ53CPIBAW232RTNG2GAXEYDMJJ4DMVVCFCBNRGGXSXD2RUYBQ/chunk_kda_bwd_kernel_intra.ttir analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4 --test /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/test/triton-opt --main-dev /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt --pytest-log analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1/pytest.log`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4'; Get-Content "$p/test.log" -TotalCount 12; Get-Content "$p/main-dev.log" -TotalCount 12`
> - Wrote `./analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py` (+1 -1)
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1/cache/7TPZ53CPIBAW232RTNG2GAXEYDMJJ4DMVVCFCBNRGGXSXD2RUYBQ/chunk_kda_bwd_kernel_intra.ttir analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4-generic --test /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/test/triton-opt --main-dev /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt --pytest-log analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1/pytest.log`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1'; $c="$p/cache/7TPZ53CPIBAW232RTNG2GAXEYDMJJ4DMVVCFCBNRGGXSXD2RUYBQ/chunk_kda_bwd_kernel_intra.ttadapter"; rg -o 'hivm\.hir\.sync_block_(set|wait)\[<[^>]+>,\s*<[^>]+>,\s*<[^>]+>' $c | Group-Object | Sort-Object Count -Descending | Select-Object Count,Name; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test -Name`
> - Ran `$base='analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-test-first-evidence/runs/shape4/test/run1/cache'; Get-ChildItem "$base/*/chunk_kda_bwd_kernel_intra.json" | ForEach-Object { $d=Get-Content $_ -Raw | ConvertFrom-Json; "$($_.Directory.Name):"; $d | Select-Object multibuffer,num_warps,num_stages,enable_dynamic_cv_pipeline,enable_mixed_cv,disable_auto_inject_block_sync,mix_mode,parallel_mode,workspace_size,block_dim,num_blocks,target,kernel_name | Format-List }`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 6 commands</summary>
>
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log'; Get-Item $p | Select-Object Length,LastWriteTime; rg -n --max-columns 260 -i 'warning:|error:|unknown memory effect|reason for failure' $p | Select-Object -Last 25`
> - Ran `wsl -d Ubuntu --exec pgrep -af offline-archived-shape4/main-dev-cv-debug.log`
> - Ran `wsl -d Ubuntu --exec ps --ppid 178978 -o pid=,args=`
> - Ran `wsl -d Ubuntu --exec kill -TERM 178985`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape4/compile01/native.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug -o /dev/null 2>analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log; rg -n -i "warning:|error:|fail(ed|ure)|unknown memory|unsupported|reject" analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape4/main-dev-cv-debug.log | cut -c 1-270 | tail -30'`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4-generic/pre-cv.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug -o /dev/null 2>/tmp/kda-20261201-shape4-cv-full.log; grep -En "warning:|error:|Cannot|Unknown memory|unsupported|errcode" /tmp/kda-20261201-shape4-cv-full.log | cut -c 1-270 | tail -30'`
>
> </details>
>
> shape4 首轮同卡结果与预期相反。`test` 是 12.275 ms，`main-dev` 是 13.635 ms，两轮 pytest 均通过。复测正在确认这个方向，随后测 shape5。离线编译已确认两版的 CV 路径不同，目前还不能用它解释实机耗时。
>
> <details><summary>Ran 7 commands</summary>
>
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/shape4-first-pair-evidence/runs/shape4'; Get-ChildItem "$p/*/run1/measurement.json" | ForEach-Object { $x=Get-Content $_ -Raw | ConvertFrom-Json; $x.rows | ForEach-Object { [pscustomobject]@{case=$x.label; version=$x.version; name=$_.name; mean=$_.mean_us} }; $x.rows[0] | Get-Member -MemberType NoteProperty | Select-Object -ExpandProperty Name }; Get-ChildItem "$p/*/run1/result_dir" -Recurse -Filter kernel_details.csv | ForEach-Object { $x=Import-Csv $_; $_.FullName; $x[0] | Select-Object 'Name','Duration(us)','Block Num','Mix Block Num','aicore_time(us)','aic_time(us)','aiv_time(us)','aic_mac_ratio','aic_mte2_ratio','aiv_vec_ratio','aiv_mte2_ratio' | Format-List }`
> - Ran `wsl -d Ubuntu --exec bash -lc 'sed -n "271236,271278p" /tmp/kda-20261201-shape4-cv-full.log | cut -c 1-330'`
> - Ran `wsl -d Ubuntu --exec bash -lc 'grep -n -m 6 -F "dynamic_cv_pipeline.rc = 1" /tmp/kda-20261201-shape4-cv-full.log | cut -c 1-290'`
> - Ran `wsl -d Ubuntu --exec bash -lc 'sed -n "255004,255034p" /tmp/kda-20261201-shape4-cv-full.log | cut -c 1-520'`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc 'sed -n -e "255024,255032p" -e "271275,271276p" /tmp/kda-20261201-shape4-cv-full.log > analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4-generic/main-dev-fallback-excerpt.log'`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec git grep -n -F -e 'Find cycle' -e 'setFallbackAttr' b4e4486da -- third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/UnifyAllocBlockPass.cpp`
> - Ran `wsl -d Ubuntu --cd /home/shaoyiyang/code/triton-ascend-syy --exec bash -lc 'git show b4e4486da:third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/UnifyAllocBlockPass.cpp | sed -n "280,358p"'`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test'; Get-ChildItem $p -Name; $run="$p/shape4-first-pair-evidence/runs/shape4/main-dev/run1"; Get-Content "$run/profiled-kernels.json" -Raw | ConvertFrom-Json | Select-Object -Property name,grid,launch_count`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> shape4 的 `test` 第二轮触发了 120 秒上限，停止前刚进入 profiler 解析，没有完整的耗时数据。进程退出后，卡 7 仍出现其他任务跑满 NPU。我会先检查是否有更稳定的卡，再让两版在同一张卡上重测。
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `rg -n 'seed|autotune|copytree|cache' analysis/kda-shape4-shape5-test-main-dev-20261201/test/scripts/benchmark.py`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> 换到卡 5 后，shape4 两版首轮都回到亚毫秒量级。`test` 为 778.7 µs，`main-dev` 为 848.0 µs，`test` 首轮快 8.18%。这轮复用了各自已编译的 kernel 和 autotune 选择，耗时是在卡 5 重新采集的。
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> shape4 复测完成。两版各两轮的波动都低于 0.1%，`test` 平均 778.87 µs，`main-dev` 平均 847.67 µs，`test` 快 8.12%。shape5 已在卡 5 开始首轮。
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape5/compile00/native.mlir analysis/kda-shape4-shape5-test-main-dev-20261201/offline-archived-shape5 --test /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/test/triton-opt --main-dev /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt`
> - Ran `Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test -Name; Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test/wheel-staging -Recurse -Filter '*.whl' | Select-Object FullName,Length`
> - Ran `Get-ChildItem analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape4-preview -Recurse -File | Select-Object -First 18 Name,Length`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape4-preview'; Get-ChildItem $p -Filter device.txt -Recurse | ForEach-Object { $_.FullName; Get-Content $_ | Select-String 'Health|Rate\(%\)|Utilization|PID' }; Get-ChildItem $p -Filter measurement.json -Recurse | ForEach-Object { $x=Get-Content $_ -Raw | ConvertFrom-Json; [pscustomobject]@{version=$x.version; time=$x.primary_us; launch=$x.profiled_kernels[0].hash; cv=$x.profiled_kernels[0].metadata.enable_dynamic_cv_pipeline; multi=$x.profiled_kernels[0].metadata.multibuffer; ratio=$x.rows[0].core_metrics.aiv_mte2_ratio } }`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-intra-6c006-vs-unrevert-20261123/ir-analysis/base/shape5/compile00/native.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug-only=unify-alloc-block,add-dynamic-cv-pipeline -o /dev/null 2>/tmp/kda-20261201-shape5-cv-trace.log; grep -En "Find cycle|allocOp has copyOp from different Block|falling back" /tmp/kda-20261201-shape5-cv-trace.log | cut -c 1-285'`
>
> </details>
>
> shape5 首轮 `test` 慢 0.93%，低于这类测试约定的 3% 劣化阈值，第二轮正在复测。shape4 的同输入离线重放已定位到 `main-dev` 的回退点：`UnifyAllocBlockPass` 在尝试合并分配块时检测到依赖环。
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec python3 analysis/kda-shape4-shape5-test-main-dev-20261201/replay_cv.py analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-preview/test-run1/cache/YGBS5GXS65MAJWJDQP6TTKY36MSSR7UAXGANOTQCZE25PZ4HL7CQ/chunk_kda_bwd_kernel_intra.ttir analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape5 --test /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/test/triton-opt --main-dev /home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt --pytest-log analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-preview/test-run1/pytest.log`
> - Ran `wsl -d Ubuntu --cd /mnt/c/dev/node-packing --exec bash -lc '/home/shaoyiyang/code/kda-intra-test-main-dev-20261201/main-dev/triton-opt analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape5/pre-cv.mlir --add_dynamic_cv_pipeline=compile-on-910-95 --debug-only=unify-alloc-block,add-dynamic-cv-pipeline -o /dev/null 2>/tmp/kda-20261201-shape5-actual-cv-trace.log; grep -B 5 -A 1 -E "Find cycle|allocOp has copyOp from different Block" /tmp/kda-20261201-shape5-actual-cv-trace.log > analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape5/main-dev-fallback-excerpt.log; cat analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape5/main-dev-fallback-excerpt.log'`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-preview'; Get-ChildItem $p -Recurse -Filter measurement.json | ForEach-Object { $x=Get-Content $_ -Raw | ConvertFrom-Json; $x.version; $x.rows[0].core_metrics | Format-List }`
> - Ran `$p='analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-preview'; rg -n -o -- '--enable-mixed-cv=[^ ]*|--enable-vf-operand-substitution=[^ ]*|--disable-auto-inject-block-sync=[^ ]*|--set-workspace-multibuffer=[^ ]*|--enable-auto-multi-buffer=[^ ]*|SSBUFFER return code=.' $p -g 'pytest.log' | Select-Object -First 32; Get-ChildItem $p -Recurse -Filter '*ttadapter' | Select-Object -ExpandProperty FullName`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran a command</summary>
>
> - Ran `$root='analysis/kda-shape4-shape5-test-main-dev-20261201'; Get-ChildItem "$root/test" -Name; Get-ChildItem "$root/test/card5-shape4-evidence" -File -ErrorAction SilentlyContinue | Select-Object Name,Length; Select-String -Path AGENTS.md -Pattern '哈希'`
>
> </details>
>
> Subagent action
>
> Action: wait
> Status: completed
> Receiver threads: 0
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `$r='analysis/kda-shape4-shape5-test-main-dev-20261201/test'; Get-ChildItem $r -Name | Where-Object { $_ -like '*shape5*' }; Get-Content "$r/card5-shape4-evidence/card5-shape4-summary.json" -TotalCount 50`
> - Ran `$r='analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-evidence'; Get-Content "$r/card5-shape5-summary.json" -TotalCount 45; Get-ChildItem "$r/runs-card5/shape5/*/*/measurement.json" | ForEach-Object { $j=Get-Content $_ -Raw | ConvertFrom-Json; [pscustomobject]@{version=$j.version; round=$j.number; scalar=$j.rows[0].core_metrics.'aic_scalar_time(us)'; mac=$j.rows[0].core_metrics.'aic_mac_time(us)'; multibuffer=$j.profiled_kernels[0].metadata.multibuffer; cv=$j.profiled_kernels[0].metadata.enable_dynamic_cv_pipeline} }; Get-ChildItem 'analysis/kda-shape4-shape5-test-main-dev-20261201/test/wheel-staging' -Recurse -Filter '*.whl' | Select-Object -ExpandProperty FullName`
>
> </details>
</details>

在 a5-ta 卡 5 上，**shape4 的 `test` 快 8.12%，shape5 的 `test` 慢 1.01%**。两版各跑两轮，8 次 pytest 全部通过。shape5 的差值稳定，但低于这类对照约定的 3% 劣化阈值。[实测总表](./analysis/kda-shape4-shape5-test-main-dev-20261201/test/performance-comparison.csv)

| Case | `mainhub/main-dev` `b4e4486d` | `test` `ca604fae8` | `test` 相对变化 |
|---|---:|---:|---:|
| shape4 | 847.67 µs | 778.87 µs | −68.80 µs（−8.12%） |
| shape5 | 8441.83 µs | 8527.40 µs | +85.57 µs（+1.01%） |

**确认的编译差异是动态 CV。** 对本轮两个 shape 的实际选中 TTIR 做同输入离线重放，`main-dev` 的 `UnifyAllocBlockPass` 在合并分配块时检测到依赖环，以 `rc=1` 回退。`test` 移除了这个 pass，两例的实际执行 IR 均有两个 CV scope 和 45 对显式 `set/wait`。[shape4 回退日志](./analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape4-generic/main-dev-fallback-excerpt.log) · [shape5 回退日志](./analysis/kda-shape4-shape5-test-main-dev-20261201/offline-shape5/main-dev-fallback-excerpt.log)

shape5 两版的 grid 和 `multibuffer=False` 一致。`test` 的 AIC scalar 分项从约 **440 µs 增至 2282 µs**，MAC 时间只增加约 0.6%。这把排查范围缩小到动态 CV 引入的同步和调度开销。当前证据还无法把总耗时增加的 85.57 µs 归因到具体哪组同步。[shape5 原始 profiler 与 IR](./analysis/kda-shape4-shape5-test-main-dev-20261201/test/card5-shape5-evidence.zip)

两个 wheel 已交付。卡 7 的数据受其他任务干扰，表中采用卡 5 的新计时。shape4 复用了各版本已编译的 kernel 和 autotune 选择。测试脚本已去掉 `.pt` 哈希检查，后续同轮对照直接复用现有输入。[wheel 目录](./analysis/kda-shape4-shape5-test-main-dev-20261201/test/wheel-staging) · [AGENTS.md](./AGENTS.md)

> triton-ascend-syy仓库的rm-kda分支, 和当前mainhub/main-dev两者在kda的shape4上性能分别是多少, 帮我定位为什么rm-kda分支会更慢

<details><summary>6 previous messages</summary>

> 我会先确认 `rm-kda` 和 `mainhub/main-dev` 的提交，查找能直接复用的 shape4 数据。需要出包或补测时，我会用 `wsl-interop`、`ta-build-wheel` 和 `q4-operator-performance`，再对照两版实际执行的 IR。
>
> 当前两个提交是 `rm-kda` `f81598166` 和 `mainhub/main-dev` `6a4375b7f`。上次测的基线是另一个提交 `b4e4486da`，本轮会重新测两版。源码里已看到 `rm-kda` 注释掉了这条 KDA kernel 的提前回退条件，实际是否走动态 CV 要等运行产物确认。
>
> `main-dev` wheel 已构建完成，`rm-kda` 还在增量编译。a5-ta 刚才在 SSH 握手阶段超时，我会先确认传包有没有完成，再启动实测，避免重复提交任务。
>
> a5-ta 已恢复响应，两版 wheel 都已构建成功，卡 5 上 `main-dev` 的首轮已经启动。离线重放确认 `main-dev` 检测到分配块依赖环并回退，`rm-kda` 则生成了动态 CV 流水。接下来要看实机是否复现变慢。
>
> 实机已复现。卡 5 上 `main-dev` 两轮平均 **734.00 µs**，`rm-kda` **808.41 µs**，慢了 **10.14%**。我会在 `rm-kda` 同一个 wheel 上固定实际选中的配置，只关动态 CV，验证这 74.42 µs 的差距是否来自 CV 路径。
>
> 第一组单变量结果推翻了“关 CV 就能恢复”的解释。固定 `multibuffer=True` 时，`rm-kda` 关 CV 后从 **808.41 µs** 变成 **959.93 µs**，且生成的二进制与 `main-dev` 的 `multibuffer=True` 候选一致。实测获胜的 `main-dev` 用的是 `False`，我会补齐这一档的 CV 开关对照。
</details>

KDA shape4 在 a5-ta 卡 5 上，**`rm-kda` 比当前 `mainhub/main-dev` 慢 74.42 µs（10.14%）**。两版各测两轮，每轮取 10 次 kernel 采样的均值。[实测与实际执行 IR](./analysis/kda-rm-kda-shape4-20261204/card5-shape4-evidence.zip)

| 分支 | 实际选中的 `multibuffer` | 动态 CV | 平均耗时 |
|---|---|---|---:|
| `mainhub/main-dev` `6a4375b7f` | `False` | 回退 | 734.00 µs |
| `rm-kda` `f81598166` | `True` | 开启 | 808.41 µs |

**回归来自动态 CV 改变了这个 shape 的调度，也改变了最快的 `multibuffer` 配置。** 在同一个 `rm-kda` wheel 上固定配置、只切换动态 CV，结果如下。[`False` 对照](./analysis/kda-rm-kda-shape4-20261204/multibuffer-false-evidence.tar.gz) · [`True` 关 CV 对照](./analysis/kda-rm-kda-shape4-20261204/cv-off-evidence.tar.gz)

| 固定配置 | CV 关闭 | CV 开启 |
|---|---:|---:|
| `multibuffer=False` | **735.25 µs** | 838.06 µs |
| `multibuffer=True` | 959.93 µs | 808.41 µs |

`False` 档关 CV 后，生成的执行二进制与 `main-dev` 的获胜二进制完全一致，耗时只差 **1.25 µs**。`True` 档开启 CV 反而更快，所以**只关 CV、保留 `rm-kda` 当前选中的 `True` 配置，会进一步变慢**。

编译上，`main-dev` 在 `UnifyAllocBlockPass` 合并分配块时检测到依赖环并回退。`rm-kda` 取消了此 kernel 与 `triton_gather` 共存时的提前回退，走 load packing 路径，实际执行 IR 有 2 个 CV scope 和 45 对显式 `set/wait`。固定 `False` 时，开启 CV 让 AIC scalar 分项从 **26.45 µs** 升到 **118.53 µs**，MAC 分项略降。实测已把回归定位到动态 CV 的同步和调度路径，单组同步的耗时贡献尚未拆分。[同输入重放与回退日志](./analysis/kda-rm-kda-shape4-20261204/offline-current-shape4/main-dev-fallback-excerpt.log)

> 两个包都选最优的multibuffer配置, 二者各个硬件的执行时间ratio和duration分别是多少?

<details><summary>1 previous message</summary>

> 我会用上一轮卡 5 上两包各自最快配置的原始 profiler CSV，汇总两轮的硬件分项耗时和占比。
</details>

shape4 在 a5-ta 卡 5 上，两包各用自己最快的 `multibuffer` 配置。下表是每包 **20 条 kernel 样本**的均值，ratio 直接取 profiler 对应列的均值。[原始 profiler CSV](./analysis/kda-rm-kda-shape4-20261204/card5-shape4-evidence.zip)

| 硬件分项 | `main-dev` MBuf=False 耗时（µs） | Ratio | `rm-kda` MBuf=True 耗时（µs） | Ratio |
|---|---:|---:|---:|---:|
| **Kernel Duration** | **734.00** | — | **808.41** | — |
| AICore 总时间 | 733.67 | — | 808.08 | — |
| AIC MAC | 298.39 | 40.68% | 298.36 | 36.93% |
| **AIC Scalar** | **26.44** | **3.60%** | **157.60** | **19.49%** |
| AIC MTE1 | 64.17 | 8.75% | 63.83 | 7.90% |
| **AIC MTE2** | **60.85** | **8.30%** | **91.08** | **11.27%** |
| AIC MTE3 | 0.001 | 0.00% | 0.001 | 0.00% |
| AIC Fixpipe | 69.37 | 9.47% | 72.08 | 8.90% |
| AIV Vector | — | 41.88% | — | 47.28% |
| AIV Scalar | — | 35.30% | — | 37.86% |
| AIV MTE2 | — | 55.84% | — | 55.14% |
| AIV MTE3 | — | 19.85% | — | 17.54% |

CSV 的 `aiv_time(us)` 和各 AIV 分项的时间列全为 `0.0`，所以表中仅列 AIV 的 ratio。

`rm-kda` 增幅最大的两项是 **AIC Scalar +131.16 µs** 和 **AIC MTE2 +30.23 µs**。MAC 耗时基本持平，占比从 40.68% 降到 36.93%。各流水可重叠，分项增量不能直接相加来解释 kernel 总耗时的 **+74.42 µs**。

> 回退之后排流水用cvPipeline, 这个跟rm-kda这个分支在ttadapter排的流水有什么区别?

<details><summary>1 previous message</summary>

> 我会对照两版实际传给 BishengIR 的 TTAdapter 和编译参数，再核对 `cvPipeline` 在后端流水中的位置。
</details>

**`main-dev` 回退后，由 BishengIR 在循环里做跨迭代预取。`rm-kda` 则在生成 TTAdapter 时，已经把 Cube、Vector、跨核搬运和同步排好了。** 我用两版实测选中的 TTAdapter 重放了原始后端编译命令，抓了 `CVPipelining` 前后 IR。

| | `main-dev` 回退路径 | `rm-kda` 动态 CV 路径 |
|---|---|---|
| 排流水的位置 | BishengIR 的 `CVPipelining`，实测走 **Skew / Preload** | TA 的 `add_dynamic_cv_pipeline`，产物直接写入 TTAdapter |
| 调度粒度 | 对两个内层 `scf.for` 分别排流水。一个拆成 **V → C** 两级，另一个拆成 **V → C → V** 三级。用 `preload_num` 错开不同迭代的工作 | 按计算块和跨核依赖排好顺序，生成 **一个 Vector scope 和一个 Cube scope**，在 scope 内安排计算、数据交换和 buffer 复用 |
| 跨核同步 | 进入 `CVPipelining` 时还没有显式 block `set/wait`，后续由 BishengIR 插入 | 进入 BishengIR 时已经有 **45 对**显式 `set/wait`，并传 `--disable-auto-inject-block-sync=True` |
| 后端 `CVPipelining` 前后 | 生成 5 个带 `preload_num` 的 scope，两个循环标记为 `hivm.cv_pipelined_loop` | pass 仍被调用，**前后 IR 逐字一致**，保留 TA 已排好的流水 |

[main-dev 的 CVPipelining 前后 IR](./analysis/kda-rm-kda-shape4-20261204/backend-ir/main-dev/cv-passes.log:618) · [rm-kda 的 CVPipelining 前后 IR](./analysis/kda-rm-kda-shape4-20261204/backend-ir/rm-kda/cv-passes.log:1283)

一个值得注意的结果是，实测编译保存的后端最终 HIVM IR 中，`main-dev` 有 **93 对**静态 block `set/wait`，`rm-kda` 有 **45 对**，但 `main-dev` 仍然更快。静态条数只反映 IR 中有多少个同步位置。两条路径的循环结构、同步位置和所等待的硬件 pipe 都不同。当前证据把 shape4 的耗时差定位到这两种调度路径，具体哪一组等待占了关键路径还没有拆出来。[main-dev 后端最终 IR](./analysis/kda-rm-kda-shape4-20261204/backend-ir/main-dev/module.hivm.opt.mlir) · [rm-kda 后端最终 IR](./analysis/kda-rm-kda-shape4-20261204/backend-ir/rm-kda/module.hivm.opt.mlir)

> 这个算子存在两个cv交互的循环, 第一个是V->C, 第二个是V->C->V, 第一个循环之后存在一个V, 然后两个循环之间还存在其他CV运算, 两种方案对两个循环内的cv交互和循环间的处理方式有什么不同?

<details><summary>1 previous message</summary>

> 我会沿实际 IR 把第一个循环、循环后的 Vector 计算、中间的 CV 运算和第二个循环串起来，核对两版分别在哪些地方允许重叠、在哪些地方等待。
</details>

两条路径有两个不同点。**`main-dev` 分别在两个循环内部排固定拍差的流水，保留循环之间的计算位置。`rm-kda` 把循环拆到 Vector 和 Cube 两侧独立推进，并把原来夹在两个循环之间的对角块计算移到了第二个循环之后。**

先看 shape4 的实际边界。`BT=64`、`BC=32`，所以 `NC=2`。同一个逻辑 tile 中，`i_i=1` 时只进入第一个循环，`i_i=0` 时只进入第二个循环，各执行一次有效迭代。因此，下面的「循环之间」描述的是 **IR 中的调度位置**。分析实机重叠时，要看各自分支以及相邻 tile 的执行。

| 位置 | `main-dev` 回退后走 BishengIR `CVPipelining` | `rm-kda` 在 TTAdapter 排动态 CV |
|---|---|---|
| **第一个循环 `V→C`** | Vector 准备 `b_kg`，`preload_num=1`。Cube 做两个 dot，`preload_num=0`，`b_dq2/b_dk2` 作为循环累加结果。 | 拆成 V 侧和 C 侧各自的 `scf.while`。V 写好输入后通过 `MTE3→MTE1` 通知 C，C 消费后归还 buffer；C 侧两个 dot 各有推进计数。 |
| **第一个循环后的 V** | 两个累加结果退出循环后才经 Fixpipe 送到 UB，V 再计算 `b_gqn` 并缩放 `b_dq2/b_dk2`。这段 V 留在第一个流水循环外。 | 同样消费第一个循环的累加结果。C 侧在循环出口通过 `FIX→V` 发 flag **4/5**，V 侧逐个等待后再做缩放。这段 V 仍接在第一个循环后。 |
| **原来夹在两循环之间的运算** | 对角 `qk` 的 `gather / mask / exp / dot / Fixpipe`，以及后续 `b_db` 归约和相关写回，仍位于第一个循环之后、第二个循环之前。 | 第二个循环被提前到对角 `qk` 的两个 Cube dot 之前。V 侧也先完成第二个循环，再进入后续对角块准备、归约和写回。等 buffer 归还和结果就绪的位置由显式 flag 连起来。 |
| **第二个循环 `V→C→V`** | 拆成固定三级 **V 准备 → C dot/Fixpipe → V 累加 `b_dkt`**，`preload_num` 分别为 **2、1、0**。 | V 侧一个 `while` 中分别推进 `q` 输入准备、`k` 输入准备和结果消费；C 侧分别推进两个 dot。各段根据 `ssbuf` 进度计数和 buffer 条件决定能否执行。V 等 `FIX→V` 结果，累加后通过 `V→FIX` 归还输出槽。 |

[main-dev 第一个循环及循环后 V](./analysis/kda-rm-kda-shape4-20261204/backend-ir/main-dev/cv-passes.log:736) · [main-dev 中间运算](./analysis/kda-rm-kda-shape4-20261204/backend-ir/main-dev/cv-passes.log:846) · [main-dev 第二个循环](./analysis/kda-rm-kda-shape4-20261204/backend-ir/main-dev/cv-passes.log:1027) · [rm-kda 第一循环退出与第二循环进入](./analysis/kda-rm-kda-shape4-20261204/backend-ir/rm-kda/cv-passes.log:1013) · [rm-kda 第二循环退出后执行对角 dot](./analysis/kda-rm-kda-shape4-20261204/backend-ir/rm-kda/cv-passes.log:1207)

这也解释了该优先看哪里。**shape4 每个 tile 的有效循环只有一拍，循环内跨迭代重叠的空间有限。** `rm-kda` 仍有 `ssbuf` 计数读取、阶段条件判断和槽位交接，且对角 `qk` 的启动位置变了。这些差异与实测 AIC Scalar 时间增加相符。现有证据可以确认调度顺序和交接方式的变化，具体多少耗时来自计数与分支、多少来自等待，还没有逐项拆分。

Model changed

gpt-6.2-sol -> gpt-6.2-astra

> 你觉得这些差异哪些可能导致rm-kda的性能劣化

我认为 `rm-kda` 劣化的首要嫌疑是**动态流水的调度开销过大，其次是循环间的调度顺序导致 C/V 重叠度下降**。结合 shape4 的特征，这两个问题值得优先关注。

## 1. 动态流水的调度开销过大 ⭐⭐⭐⭐⭐

这是目前实机数据支持最充分的怀疑方向。

| 硬件单元 | main-dev | rm-kda | 耗时变化 |
|---|---:|---:|---:|
| 总耗时 | 734.00 μs | 808.41 μs | +74.42 μs |
| Cube Scalar | 26.44 μs | 157.60 μs | **+131.16 μs** |
| Cube MAC | 298.39 μs | 298.36 μs | -0.03 μs |
| Cube MTE2 | 60.85 μs | 91.08 μs | +30.23 μs |
| Cube Fixpipe | 69.37 μs | 72.08 μs | +2.71 μs |

`rm-kda` 的 Cube Scalar 耗时达到原来的 **5.96 倍**。

从 IR 看，两种方案的调度方式存在明显区别。

| 项目 | cvPipeline | rm-kda |
|---|---|---|
| 循环结构 | `scf.for` | `scf.while` |
| 流水调度 | 编译期确定各 stage | 运行时判断各 block 能否执行 |
| 迭代管理 | 固定偏移 | 多个独立计数器 |
| 数据就绪判断 | 固定流水关系 | volatile ssbuf load、条件判断 |
| Buffer 管理 | 静态流水安排 | 动态选择环形 buffer |

尤其是第二个 V→C→V 循环，rm-kda 在 Vector 侧有三个独立的调度 block，Cube 侧有两个，需要反复判断各自的执行条件。

而 **shape4 的 NC=2，每个有效内层循环实际上只有一次迭代**。

这意味着动态流水几乎没有循环内稳态执行的机会，却仍然需要承担完整的动态调度成本。

我认为这是最值得优先验证的方向。

## 2. 循环间的运算被移动到第二个循环之后 ⭐⭐⭐⭐

这是我认为从排流水策略上最值得关注的差异。

根据之前提取的 IR，两种方案的主要执行顺序可以简化为：

**main-dev 的 cvPipeline**

```text
Loop1
  V → C
      ↓
Loop1 Exit V
      ↓
中间 V → C → V
      ↓
Loop2
  V → C → V
      ↓
后续 V → C → V
```

**rm-kda**

```text
Loop1
  V → C
      ↓
Loop1 Exit V
      ↓
Loop2
  V → C → V
      ↓
中间 V → C → V
      ↓
后续 V → C → V
```

这里最值得怀疑的是，rm-kda 将中间的两次 diagonal QK Matmul 移动到了第二个循环之后。

在 Cube 侧可以直接观察到：

```text
Loop2 while
    ↓
四个跨核同步等待
    ↓
Diagonal QK Matmul × 2
    ↓
Diagonal KK Matmul × 2
```

这可能带来两个问题。

- 第二个循环等待 Vector 准备数据时，Cube 无法利用原本位于两个循环之间的、已经满足依赖的 Matmul 填补空闲时间。
- 多个 Matmul 集中在后半段执行，使前半段 Cube 出现空洞，后半段 Vector 等待 Cube 返回结果。

对于 shape4，这一点尤其重要。两个内层循环互斥执行，原本期望通过两个循环之间的动态调度获得的收益可能很有限。

不过，目前还需要结合实际流水时间线确认这些 Matmul 的数据就绪时间。

## 3. 第二个循环的 V→C→V 被拆分得过细 ⭐⭐⭐⭐

第二个循环是两种流水方案差异最大的地方。

### cvPipeline

```text
Stage 2    V：准备两组 Matmul 输入
Stage 1    C：执行两次 Matmul
Stage 0    V：累加两次 Matmul 结果
```

### rm-kda

```text
V Block35 ──→ C Block17 ──┐
                           ├──→ V Block37
V Block36 ──→ C Block19 ──┘
```

rm-kda 将两个 Matmul 的生产和消费分别进行调度。

理论上，这能让第一个 Matmul 更早开始。但是在当前 shape 下，可能产生以下额外成本。

- 两组独立的生产者、消费者状态维护。
- 两组独立的 buffer 可用性判断。
- 两个 Cube block 分别判断是否可以执行。
- 最后的 Vector 累加需要等待两组结果就绪。

如果两个 Matmul 本身的计算量不足以覆盖这些开销，拆分调度就会产生负收益。

**我倾向于尝试将两个 Vector 生产 block 合并，同时将两个 Cube Matmul block 合并，保留 V→C→V 三级流水。**

## 4. 第一个循环退出后的 V 形成同步等待 ⭐⭐⭐

第一个循环的计算结构是：

```text
V 生成 b_kg
    ↓
C 累加 b_dq2、b_dk2
    ↓
Fixpipe
    ↓
V 执行 exp 和 mul
```

rm-kda 中，这里存在两组明确的跨核同步。

```text
Cube                         Vector

Fixpipe b_dq2 ── flag4 ──→ wait
Fixpipe b_dk2 ── flag5 ──→ wait
                            ↓
                          exp / mul
```

这个位置的潜在问题是，第二个循环中部分独立的 Vector 输入准备，可能被排在上述等待之后。

如果这些操作可以提前执行，就有机会利用等待 Cube 返回结果的时间。

不过，main-dev 同样存在第一个循环结果返回 Vector 的真实数据依赖，因此我认为这里的优先级低于前面三个问题。

## 5. Multibuffer 引起的数据搬运变化 ⭐⭐⭐

之前的控制变量实验也说明 multibuffer 和流水方案之间有很强的关联。

| 流水方案 | MB=False | MB=True |
|---|---:|---:|
| cvPipeline | **735.25 μs** | 959.93 μs |
| rm-kda 动态流水 | 838.06 μs | **808.41 μs** |

动态流水开启 multibuffer 获益约 30 μs，但其最优配置下，Cube MTE2 仍比 main-dev 多出约 30 μs。

这里需要进一步检查：

- 相同输入是否被重复搬入 L1。
- 两个循环之间能否复用已经搬入的数据。
- 不同 block 的 buffer 分配是否影响数据复用。
- Matmul 调度顺序变化是否改变了搬运与计算的重叠关系。

## 我的定位优先级

| 优先级 | 怀疑原因 | 建议验证方案 |
|---|---|---|
| P0 | 动态 while 调度开销 | 针对单次迭代消除动态调度判断 |
| P0 | 循环间 CV 运算后移 | 保持原有循环间 CV 运算顺序 |
| P1 | 第二个循环 block 拆分过细 | 合并两个生产 block 和两个 Matmul block |
| P1 | 第一个循环退出后等待 | 提前调度无依赖的 Vector 运算 |
| P2 | MTE2 搬运增加 | 对比实际搬运指令与数据复用 |

**我最怀疑的是前两个问题叠加。**

shape4 本身没有足够的内层迭代次数来发挥动态流水的优势，同时 rm-kda 又改变了循环间计算的调度顺序，可能损失了原有的 C/V 重叠机会。

另外，Cube Scalar 增加的 131 μs 已经超过整体劣化的 74 μs。由于各硬件单元存在并行执行，这些时间不能直接相加，但这个现象足以让我把动态调度成本放在第一位。

下一步最有价值的是抓取两种方案的仿真流水，对齐两个循环及中间 Matmul，确认 **Cube 到底是在执行 Scalar 调度、等待 Vector 输入，还是等待 buffer 释放**。这样才能把当前的嫌疑排序进一步收敛到具体的性能根因。

> 问题应该是第一个for循环之后, rm-kda等待了来自CUBE的fixpipe, 但是事实上, 可以在VECTOR和CUBE中同时添加一个ssbuffer的计数器来判断驻留的matmul是否执行. 你参考main-dev在normalizematmul之后的那个ir, 将这种用counter判断的计数引进到rm-kda的ttadapter中, 你先改写一下对应的ttadapter, 然后给我改写前后

<details><summary>3 previous messages</summary>

> 我会用 `npu-kernel-analysis` 和 `wsl-interop` 查看 main-dev 的 `NormalizeMatmul` 后 IR，再改写 rm-kda 的 shape4 `ttadapter`，保留原件并给出前后对照。
>
> 原 IR 里，Vector 在计算 `b_gqn` 前就等了 flag 5 和 4。这个指数计算只依赖 Vector 已有的数据，可以前移。我也抓到了 main-dev 两次 `NormalizeMatmul` 的输出，正在核对计数和同步的关系。
>
> 改写已完成，正在用原参数做后端编译。这里有个影响性能判断的细节，shape4 进入第一个循环的外层分支时，循环就会执行一次，所以单加 counter 预计跳不过这两次等待。我会把纯 counter 版和前移 `exp2` 的版本分开，方便对照。
</details>

已经参考 main-dev 的 `NormalizeMatmul` 后 IR，改写了 rm-kda 的 shape4 `ttadapter`，原始版本和改写版本均已通过后端编译。

## 1. 改写前后的文件

| 文件 | 说明 |
|---|---|
| [main-dev NormalizeMatmul 后 IR](./analysis/kda-rm-kda-shape4-20261204/counter/norm.mlir#L645) | 参考实现 |
| [改写前 ttadapter](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter#L393) | rm-kda 原始版本 |
| [改写后 ttadapter](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L406) | 引入 SSBuffer counter |
| [改写前后完整 diff](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.diff) | 仅 counter 相关修改 |
| [额外前移 exp2 版本](./analysis/kda-rm-kda-shape4-20261204/counter/after.ttadapter#L406) | Counter + 提前计算 b_gqn |

## 2. main-dev 的参考实现

[NormalizeMatmul 后 IR 第 645 行](./analysis/kda-rm-kda-shape4-20261204/counter/norm.mlir#L645) 为两个驻留 L0C 的 Matmul 分别创建 counter。

```mlir
%alloca = memref.alloca()
    {normalize_matmul_counter = 0 : i32} : memref<i32>

%alloca_98 = memref.alloca()
    {normalize_matmul_counter = 1 : i32} : memref<i32>
```

每次 Matmul 执行之后递增对应的 counter。

```mlir
%257 = hivm.hir.mmadL1 ...
%258 = arith.addi %252, %c1_i32 : i32
memref.store %258, %alloca[]
    {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>}
    : memref<i32>
```

循环退出后根据 counter 判断是否需要执行 Fixpipe。

```mlir
%203 = memref.load %alloca[] ...
%204 = arith.cmpi eq, %203, %c0_i32 : i32

%205 = scf.if %204 -> (tensor<32x128xf32>) {
  scf.yield %10 : tensor<32x128xf32>
} else {
  hivm.hir.fixpipe ...
  scf.yield %214 : tensor<32x128xf32>
} {fallback_not_exec}
```

核心就是记录实际执行次数，处理驻留 Matmul 没有执行的情况。

## 3. rm-kda 改写前后

以下省略部分类型和无关操作。

### Cube 侧

**改写前**

```mlir
scf.while ... {
  scf.if %ready_dq {
    linalg.matmul ...
  }
  scf.if %ready_dk {
    linalg.matmul ...
  }
}

hivm.hir.fixpipe ...
sync_block_set FIX -> V flag = 4

hivm.hir.fixpipe ...
sync_block_set FIX -> V flag = 5
```

**改写后**

```mlir
store 0, %c_dq_cnt
store 0, %c_dk_cnt

scf.while ... {
  scf.if %ready_dq {
    linalg.matmul ...
    %c_dq_cnt += 1
  }
  scf.if %ready_dk {
    linalg.matmul ...
    %c_dk_cnt += 1
  }
}

scf.if %c_dk_ran {
  hivm.hir.fixpipe ...
  sync_block_set FIX -> V flag = 4
}

scf.if %c_dq_ran {
  hivm.hir.fixpipe ...
  sync_block_set FIX -> V flag = 5
}
```

两个 Matmul 独立计数，只在对应的调度 block 真正执行时递增。

[查看 Cube 侧完整改写](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L1584)

### Vector 侧

**改写前**

```mlir
scf.while ... {
  ...
}

sync_block_wait FIX -> V flag = 5
%dq = bufferization.to_tensor ...

sync_block_wait FIX -> V flag = 4
%dk = bufferization.to_tensor ...

%dq_result = arith.select %cond, %dq, %zero
%dk_result = arith.select %cond, %dk, %zero
```

**改写后**

```mlir
store 0, %v_pair_cnt

scf.while ... {
  scf.if %ready {
    // 向两个 Matmul 提供输入
    ...
    %v_pair_cnt += 1
  }
}

%v_pair_total = memref.load %v_pair_cnt[]
%v_pair_ran = arith.cmpi sgt, %v_pair_total, %c0_i32

%results:2 = scf.if %v_pair_ran {
  sync_block_wait FIX -> V flag = 5
  %dq = bufferization.to_tensor ...

  sync_block_wait FIX -> V flag = 4
  %dk = bufferization.to_tensor ...

  scf.yield %dq, %dk
} else {
  scf.yield %zero, %zero
}
```

Vector 侧两个 Matmul 的输入在同一个调度 block 内发布，因此共用一个 counter，两个 AIV 各自维护自己的计数。

[查看 Vector 侧完整改写](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L266)

## 4. SSBuffer 分配

沿用 rm-kda 原有的 SSBuffer 地址分配方式。

| Counter | 地址偏移 | 用途 |
|---|---:|---|
| 原有 counter | 24～80 及对应 AIV 偏移 | 保持不变 |
| `v_pair_cnt` | 88 + sub_block_idx × 1024 | Vector 发布次数 |
| `c_dq_cnt` | 96 | Cube dq Matmul 执行次数 |
| `c_dk_cnt` | 104 | Cube dk Matmul 执行次数 |

新增的 counter 均使用 volatile load。

## 5. 编译验证

使用原来 rm-kda 最优的 `multibuffer=True` 编译参数。

| 方案 | 后端编译 | kernel.o 大小 |
|---|---|---:|
| 原始 rm-kda | 通过 | 73,176 B |
| Counter | 通过 | 73,688 B |
| Counter + exp2 前移 | 通过 | 73,688 B |

两个改写版本最终生成的 AIC、AIV 和完整 kernel 二进制均完全一致。

**目前仅完成 IR 改写及后端编译，尚未进行实机精度和性能测试。**

另外有一点值得注意，当前 shape4 的第一个循环外层已经存在 `i_i > 0` 判断，进入该分支后实际迭代次数为 1。因此，这版 counter 改写虽然实现了条件 Fixpipe 和条件 wait，但在有效迭代中依然需要等待 Cube 返回结果。

如果目标是彻底消除第一个循环退出位置的阻塞，还需要进一步考虑将依赖 Fixpipe 的 Vector 消费操作延迟调度，让其他独立 Vector 运算先执行。

> 实测情况呢?

<details><summary>4 previous messages</summary>

> 我会用 `q4-operator-performance` 在 a5-ta 上实测 shape4，先跑原版和两个改写版，再复测并对比输出，确认实际执行的是对应的二进制。
>
> <details><summary>Ran 7 commands</summary>
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; gc C:/Users/WINDOWS/.codex/skills/q4-operator-performance/SKILL.md|select -First 46; gc scripts/cv_control.py|select -First 100; rg -n 'def |import |profile|launch|npubin' scripts/benchmark.py`
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; (gc scripts/benchmark.py)[18..64+137..200]; gc scripts/kda_perf_observe.py; gc C:/Users/WINDOWS/.codex/skills/q4-operator-performance/references/a5-ta.md|select -First 12`
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; ssh a5-ta 'cd ~/test/kda-rm-kda-shape4-20261204; source run_env.sh >/dev/null; npu-smi info -t proc-mem -i 5; tail -85 ~/test/Q3TritonKernel/tests/fla_perf/kda_kernels/chunk_kda_bwd_kernel_intra/test*perf.py; ls -l counter/*/kernel.o; grep -n "self.kernel\|init_handles" packages/rm-kda/*/triton/compiler/compiler.py'`
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; (gc scripts/benchmark.py)[93..124+200..254]; ls evidence/runs-card5/shape4/rm-kda/run1/cache/GZTN*/ -Name`
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; ssh a5-ta 'source ~/env.sh >/dev/null; npu-smi info | head -42; sed -n "910,980p" ~/test/Q3TritonKernel/src/kernels/fla/ops/kda/chunk_intra.py; cd ~/test/kda-rm-kda-shape4-20261204; ls -l runs-card5/shape4/rm-kda/run1/cache/GZTN*/*npubin'`
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; cd counter; @'
> from pathlib import Path
> p=Path('../scripts')
> s=(p/'kda_perf_observe.py').read_text().replace('    original_metadata =', '''    init = CompiledKernel._init_handles_impl
>     def inject(self,*args,**kwargs):
>         if TARGET in self.name:
>             assert self.metadata.multibuffer
>             path=Path(os.environ["EXACT_BIN"])
>             self.kernel=path.read_bytes()
>             save("loaded.json",dict(path=str(path),size=len(self.kernel),name=self.name))
>         return init(self,*args,**kwargs)
>     CompiledKernel._init_handles_impl=inject
>     original_metadata =''').replace('                record = {','                assert self.kernel == Path(os.environ["EXACT_BIN"]).read_bytes()\n                record = {').replace('        original = item.module.profiling_test','''        import torch
>         fn=item.module.chunk_kda_bwd_intra
>         def check(*a,**kw):
>             result=fn(*a,**kw)
>             if not in_profiler and not (RUN/"output.json").exists():
>                 ref=Path(os.environ["REF_DIR"])
>                 stats={}
>                 for k,t in zip(("dq","dk","db","dg"),result):
>                     x=t.detach().cpu()
>                     file=ref/(k+".pt")
>                     if RUN==ref:torch.save(x,file)
>                     y=torch.load(file,map_location="cpu",weights_only=True)
>                     stats[k]=dict(equal=torch.equal(x,y),max_abs=(x.float()-y.float()).abs().max().item(),finite=torch.isfinite(x).all().item(),shape=list(x.shape))
>                 save("output.json",stats)
>             return result
>         item.module.chunk_kda_bwd_intra=check
>         original = item.module.profiling_test''')
> Path('counter_observe.py').write_text(s)
> s=(p/'benchmark.py').read_text().replace('kda_perf_observe','counter_observe')
> s=s.split('def export(')[0]+"""
> device='5'
> os.environ['KDA_FIXED_MULTIBUFFER']='1'
> pkg=load_json(ROOT/'wheels/rm-kda/installation.json')
> tag='sscnt01-'
> os.environ['REF_DIR']=str(runs_root(device)/'shape4'/(tag+'before')/'run1')
> rows={k:[] for k in ['before','counter-only','after']}
> for i in range(1,5):
>  for k,v in rows.items():
>     if i>2 and summarize(v)['first_relative_diff']<=.02: continue
>     os.environ['EXACT_BIN']=str(ROOT/'counter'/k/'kernel.o')
>     row=run_case(tag+k,'shape4',i,device,pkg)
>     v.append(row)
>     run=Path(row['path'])
>     assert row['status']=='passed' and row['profiled_kernels'] and (run/'loaded.json').exists(),run
>     print(load_json(run/'output.json'),flush=True)
>  save(ROOT/'counter'/'results.json',{k:summarize(v) for k,v in rows.items()})
> print((ROOT/'counter'/'results.json').read_text())
> """
> Path('counter_bench.py').write_text(s)
> '@ |Set-Content gen.py -Encoding ascii; & C:/Users/WINDOWS/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe gen.py`
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; scp counter_bench.py counter_observe.py a5-ta:test/kda-rm-kda-shape4-20261204/scripts/; ssh a5-ta 'cd ~/test/kda-rm-kda-shape4-20261204; source run_env.sh >/dev/null; python -u scripts/counter_bench.py 2>&1 | tee counter/bench.log'`
>
> </details>
>
> 测试已在 5 号卡启动。卡上有其他进程驻留，启动前计算利用率为 0。我会用同轮重测的原版做基线，逐项比较 `dq`、`dk`、`db`、`dg`。
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; ssh a5-ta 'cd ~/test/kda-rm-kda-shape4-20261204; tail -c 1000 runs-card5/shape4/sscnt01-before/run1/pytest.log; tail -3 counter/bench.log'`
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; ssh a5-ta 'cd ~/test/kda-rm-kda-shape4-20261204; source run_env.sh >/dev/null; npu-smi info | head -27; head -36 runs-card5/shape4/sscnt01-before/run1/measurement.json |tail -19; tail -4 counter/bench.log'`
> - Ran `cd C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204/counter; ssh a5-ta 'cd ~/test/kda-rm-kda-shape4-20261204; cd runs-card5/shape4; for d in sscnt01-before rm-kda; do f=$(find $d/run1 -name kernel_details.csv |head -1); head -1 "$f" |cut -c1-650; grep chunk_kda "$f"|head -1|cut -c1-640; done; source ~/env.sh >/dev/null; npu-smi info |sed -n "16,25p"; cmp ../../counter/before/kernel.o rm-kda/run1/cache/GZTN*/*npubin && echo identical'`
>
> </details>
</details>

> 你先看一下 是不是shape4 的 第一个循环的第一轮是不是没有执行?

<details><summary>2 previous messages</summary>

> 我先核对 shape4 的实际输入、外层条件和第一轮的调度条件，区分整个循环没进入和 `while` 第一次轮询没执行 Matmul。
>
> <details><summary>Ran a command</summary>
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; $a=gc counter/before.ttadapter; foreach($i in (151..163+211..215+1573..1577+1594..1601+1657..1668)){ "$i "+(($a[$i-1] -replace ' loc\(.*','' -replace ' : tensor.*','' -replace ' : memref.*','').Trim())}`
>
> </details>
</details>

是的，**shape4 在第一个逻辑 tile 上，第一个循环确实没有执行。** 而且进一步看，存在固定的物理核分工。

### 1. 第一个循环的执行条件

shape4 的参数为：

```python
BT = 64
BC = 32
NC = 2

i_i = i_kc % NC

if i_i > 0:
    for i_j in range(0, i_i):
        # V -> C
```

因此：

| i_kc | i_i | 第一个循环 | 第二个循环 |
|---|---:|---|---|
| 0 | 0 | 不执行 | 执行一次 |
| 1 | 1 | 执行一次 | 不执行 |

### 2. 更关键的是物理核分配

查看 [实际后端 IR](./analysis/kda-rm-kda-shape4-20261204/backend-ir/rm-kda/cv-passes.log#L51)，外层循环为：

```mlir
scf.for %arg20 = %block_idx to %total step %c28_i32 {
    %4 = arith.remsi %arg20, %arg17 : i32
    ...
    %31 = arith.remsi %4, %c2_i32 : i32
}
```

shape4 的 grid 为 `(2, 64, 32)`，物理 Cube 核数为 28。

由于步长 28 是偶数，`i_i` 在同一个物理核上始终不变。

| 物理 Cube 核 | 第一个循环 | 第二个循环 |
|---|---|---|
| 0、2、4、…、26 | 始终不执行 | 每轮执行一次 |
| 1、3、5、…、27 | 每轮执行一次 | 始终不执行 |

### 3. 对之前 counter 改写的影响

我重新检查了原始 ttadapter，发现一个关键问题。

原始版本的 Fixpipe 和 wait 已经被外层 `scf.if` 包住了。

```mlir
scf.if %i_i_gt_0 {
    scf.while ...
    fixpipe
    sync_block_set
}
```

Vector 侧同样如此。

```mlir
scf.if %i_i_gt_0 {
    scf.while ...
    sync_block_wait
    ...
}
```

所以偶数核跳过第一个循环时，也会同时跳过对应的 Fixpipe 和 wait。

**之前我添加的 counter 位于这个外层 if 内部，无法进一步消除这部分等待。**

另外，如果你指的是 Cube 的 `scf.while` 第一次调度时 Matmul 是否实际执行，那需要单独区分。首次轮询时，若两个 AIV 尚未发布数据，两个 Matmul 都会跳过，随后继续轮询。这种情况确实可能发生，具体执行次数还需要动态取证。

> 但是加了counter之后对于不执行的场景, 可以不用等fixpipe, 你试一下刚刚的改好的ttadapter测下性能?

<details><summary>4 previous messages</summary>

> 我会用 `q4-operator-performance` 复测刚才改好的 `ttadapter`。先查上次 counter 版超时停在哪一步，再选健康、空闲的卡，同卡跑原版和两个改写版。
>
> 上次 counter 版在进入 profiler 前就出现了异常，`dq` 一致，`dk`、`db`、`dg` 出现了 Inf 或 NaN。我会用 `ascend-precision-debugging` 检查复现情况，并把耗时和结果正确性分开报告。
>
> 上次超时发生在 profiler 解析阶段，原始设备数据已经写出。我把解析移到测试进程外，保留原来的 10 次采样和同步方式。5 号卡负载波动很大，这轮会单独检查各次读数是否可比。
>
> 这次连原版也在读取设备属性时达到 120 秒上限，还没启动 kernel。已确认测试进程释放了设备。我会直接复用已编译的二进制，缩短启动路径，优先拿到三版同轮数据。
</details>

改写后的 counter 版本已经在 a5-ta 的 5 号卡上实际执行，但**出现了精度异常，暂时无法得出有效的性能结论**。

### Shape4 实测结果

| 方案 | 本轮平均耗时 | 精度 |
|---|---:|---|
| rm-kda 原版 | 12,588.87 μs | 基准 |
| Counter 版 | 34,457.19 μs | 异常 |

当前设备负载异常，原版此前正常耗时为 808.41 μs。Counter 版的单次采样甚至在 13,548～114,863 μs 之间波动，因此上述数据不能用于判断优化收益。

### 精度对比

| 输出 | 与原版对比 |
|---|---|
| dq | 完全一致 |
| dk | 出现 Inf |
| db | 出现 NaN |
| dg | 出现 Inf |

[实机采样数据](./analysis/kda-rm-kda-shape4-20261204/counter/recovered.csv) · [精度对比结果](./analysis/kda-rm-kda-shape4-20261204/counter/recovered-output.json)

后续两次复测均超时，已停止测试并确认设备释放。其余可见卡均处于 Alarm 状态。

**目前我更关注 dk 的异常。** dq 正确而 dk 错误，建议优先检查第二个驻留 Matmul 对应的 counter、Fixpipe flag 4 和 UB buffer 复用关系。当前还不能确定是改写引入的同步问题，还是设备异常导致的。

> 你修改前后的ttadapter分别是什么?

<details><summary>1 previous message</summary>

> 我会核对实测加载的二进制和对应的 `ttadapter`，把原版、实测改写版和额外前移 `exp2` 的版本分清楚。
</details>

刚才实测使用的是下面两个文件：

| 版本 | ttadapter |
|---|---|
| 修改前 | [before.ttadapter](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter) |
| 修改后 | [counter-only.ttadapter](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter) |
| 完整差异 | [counter-only.diff](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.diff) |

### 具体修改位置

| 修改内容 | 修改前 | 修改后 |
|---|---|---|
| Vector counter 初始化 | [L266](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter#L266) | [L266](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L266) |
| Vector 条件 wait | [L397](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter#L397) | [L406](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L406) |
| Cube counter 初始化 | [L1573](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter#L1573) | [L1584](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L1584) |
| Cube 条件 Fixpipe | [L1727](./analysis/kda-rm-kda-shape4-20261204/counter/before.ttadapter#L1727) | [L1753](./analysis/kda-rm-kda-shape4-20261204/counter/counter-only.ttadapter#L1753) |

另外还有一个额外前移 `exp2` 的 [after.ttadapter](./analysis/kda-rm-kda-shape4-20261204/counter/after.ttadapter)，它与 `counter-only.ttadapter` 编译生成的二进制完全一致。

a5-ta 上的文件也保留在：

```text
/home/s00943453/test/kda-rm-kda-shape4-20261204/counter/
├── before.ttadapter
├── counter-only.ttadapter
└── after.ttadapter
```

> 你用load-pack-wy-bak分支出一个包, 重复上面的步骤, 先生成ttadapter, 然后修改ttadapter为counter的模式

<details><summary>5 previous messages</summary>

> 我会用 `ta-build-wheel` 给 `load-pack-wy-bak` 出包，再用 `npu-kernel-analysis` 和 `wsl-interop` 生成 shape4 的原始 `ttadapter`，按这个分支实际生成的 IR 改写 counter，并保留前后文件和 diff。
>
> <details><summary>Ran 7 commands</summary>
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; gc C:/Users/WINDOWS/.codex/skills/ta-build-wheel/SKILL.md; ls wheels -Recurse -File|select Name,Length; gc replay_cv.py|select -First 90`
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/triton-ascend-syy; git status -sb|head; git branch -a |grep load-pack-wy-bak; git worktree list|head -25; head -55 AGENTS.md; ls -d ~/bin/llvm-f6*; ls ~/anaconda3/envs/ta/bin/python3; ls /tmp|grep -E "kda|syy" |head -35'`
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; git rev-parse load-pack-wy-bak syyhub/load-pack-wy-bak; git status --short|head; git submodule status --recursive |head; git diff HEAD load-pack-wy-bak --stat|tail -7; ls ..; for f in ~/AGENTS.md ~/code/AGENTS.md ../AGENTS.md AGENTS.md; do if test -f $f;then head -35 $f;fi;done; grep -nE "patch|bdist_wheel" setup.py third_party/ascend/build/setup_patch.py |head; pgrep -af "^ninja|^python3 setup.py"|head; df -h .'`
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; export PATH=$HOME/anaconda3/envs/ta/bin:$PATH; out=/mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; mkdir -p $out; git diff HEAD load-pack-wy-bak -- "*PackMemref.cpp"; git diff --name-only |tail -15; git status --short >$out/pre-build-status.txt; git diff >$out/pre-build.patch; command -v python3; git switch --detach load-pack-wy-bak >$out/switch.log 2>&1 && git rev-parse HEAD && LLVM_SYSPATH=$HOME/bin/llvm-f6ded0be-0886b17f-ubuntu-x64 TRITON_BUILD_WITH_CCACHE=true TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF TRITON_WHEEL_NAME=triton-ascend TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" MAX_JOBS=6 python3 setup.py bdist_wheel --dist-dir $out >$out/build.log 2>&1; rc=$?; tail -6 $out/build.log; exit $rc'`
> - Ran `$d='C:/dev/node-packing/analysis/kda-rm-kda-shape4-20261204'; Set-Location $d; mkdir ../kda-wy-bak-shape4-20261204 -Force|out-null; gc C:/Users/WINDOWS/.codex/skills/ta-build-wheel/SKILL.md|select -Last 15; gc offline-current-shape4/summary.json |select -First 12`
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; @'
> set -e
> out=$PWD
> cd ~/code/kda-intra-test-main-dev-20261201/src
> export PATH=$HOME/anaconda3/envs/ta/bin:/usr/local/bin:/usr/bin:/bin
> git status --short >$out/pre-build-status.txt
> git diff >$out/pre-build.patch
> git switch --detach load-pack-wy-bak >$out/switch.log 2>&1
> git rev-parse HEAD
> command -v python3
> rc=0
> LLVM_SYSPATH=$HOME/bin/llvm-f6ded0be-0886b17f-ubuntu-x64 TRITON_BUILD_WITH_CCACHE=true TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF TRITON_WHEEL_NAME=triton-ascend TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" MAX_JOBS=6 python3 setup.py bdist_wheel --dist-dir $out >$out/build.log 2>&1 || rc=$?
> echo $rc >$out/build.exit
> tail -5 $out/build.log
> exit $rc
> '@|Set-Content build.sh -Encoding ascii`
> - Ran `wsl -d Ubuntu -- bash -lc 'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; sed -i "s/\r$//" build.sh; bash build.sh'`
>
> </details>
>
> `load-pack-wy-bak` 指向 `4b1d1564`，比 `rm-kda` 多了一个针对 KDA 的回退判断。我会先保留原包的默认输出，再单独生成可改写的动态流水 IR，明确标注绕过回退的步骤。
>
> <details><summary>Denied a request, ran 23 commands</summary>
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; gc build.log -Tail 8; ls -Name; gc ../kda-rm-kda-shape4-20261204/offline-current-shape4/summary.json|select -First 6; gc C:/Users/WINDOWS/.codex/skills/ta-build-wheel/SKILL.md|select -Last 4; rg 'func.func.*@triton|func.call @triton' ../kda-rm-kda-shape4-20261204/counter/before.ttadapter|%{$_.Substring(0,[math]::min(95,$_.Length))}|select -First 7`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; ls build/*/bin/triton-opt; grep -nE "ttadapter|dynamic_cv_pipeline|pass_pipeline|pass_manager" third_party/ascend/backend/compiler.py|head -40; git status --short|tail -6; git diff --stat f81598166 HEAD'`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; sed -n "546,628p;683,698p" third_party/ascend/backend/compiler.py'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; ls ../kda-rm-kda-shape4-20261204/evidence/runs-card5/shape4/rm-kda/run1/cache/GZTN*/*|select Name; gc ../kda-rm-kda-shape4-20261204/offline-current-shape4/replay-input.ttir.mlir|select -First 3; ls -Name; gc ../kda-rm-kda-shape4-20261204/counter/rewrite.py|select -Last 13`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; $m=gc (ls ../kda-rm-kda-shape4-20261204/evidence/runs-card5/shape4/rm-kda/run1/cache/GZTN*/*json).FullName|ConvertFrom-Json; $m|select target,compile_mode,compile_on_910_95,target_arch,debug,enable_dynamic_cv_pipeline,enable_mixed_cv,disable_auto_inject_block_sync,set_workspace_multibuffer; rg 'tt.func public' ../kda-rm-kda-shape4-20261204/offline-current-shape4/replay-input.ttir.mlir|%{$_.Substring(0,100)}`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; @'
> import zipfile,hashlib,json,sys,types,os
> from pathlib import Path
> w=next(Path.cwd().glob('*.whl'))
> pkg=Path.home()/'code/kda-wy-bak-20261204/pkg'
> if not pkg.exists():
>  with zipfile.ZipFile(w) as z:
>   assert z.testzip() is None
>   print(w,w.stat().st_size,hashlib.sha256(w.read_bytes()).hexdigest())
>   for n in z.namelist():
>    if n.endswith(('.dist-info/METADATA','.dist-info/WHEEL')):print(z.read(n).decode().splitlines()[:6])
>   z.extractall(pkg)
> sys.path.insert(0,str(pkg))
> from triton._C.libtriton import ir,ascend
> import triton.backends.ascend.compiler as c
> print(c.__file__)
> old=Path('../kda-rm-kda-shape4-20261204')
> cache=next((old/'evidence/runs-card5/shape4/rm-kda/run1/cache').glob('GZTN*'))
> for variant in ('default','before'):
>  meta=json.loads(next(cache.glob('*.json')).read_text())
>  meta['target']=types.SimpleNamespace(**meta['target'])
>  for k in ['enable_mixed_cv','disable_auto_inject_block_sync','set_workspace_multibuffer']:meta[k]=None
>  meta['debug']=False
>  opt=types.SimpleNamespace(**meta)
>  ctx=ir.context()
>  ir.load_dialects(ctx)
>  ascend.load_dialects(ctx)
>  name='chunk_kda_bwd_kernel_intra'
>  text=next(cache.glob('*.ttir')).read_text()
>  if variant=='before':text=text.replace('@'+name+'(','@probe_'+name+'(')
>  src=Path(variant+'.ttir');src.write_text(text)
>  mod=ir.parse_mlir_module(str(src),ctx)
>  result=c.ttir_to_linalg(mod,meta,opt)
>  print(variant,type(result),meta['enable_dynamic_cv_pipeline'])
>  Path(variant+'.ttadapter').write_text(result.replace('@probe_'+name,'@'+name))
> '@|Set-Content generate.py -Encoding ascii`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; @'
> set -e
> export PATH=$HOME/anaconda3/envs/ta/bin:/usr/local/bin:/usr/bin:/bin
> python3 -u generate.py >generate.log 2>&1 || { tail -14 generate.log; exit 1; }
> tail -10 generate.log
> '@|Set-Content gen.sh -Encoding ascii`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; sed -i "s/\r$//" gen.sh; bash gen.sh'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; gc generate.log -First 3|Set-Content wheel-info.txt; gc wheel-info.txt; (gc default.ttir)[20].Substring(0,180)`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; grep -A10 "def load_dialects" third_party/ascend/backend/compiler.py; grep -n "load_dialects\|register_dialect" third_party/ascend/backend/compiler.py'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; (gc generate.py -Raw).Replace('ascend.load_dialects(ctx)','c.AscendBackend.load_dialects(None,ctx)') |Set-Content generate.py -Encoding ascii`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; bash gen.sh 2>&1|tail -8'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; (gc generate.py -Raw).Replace(' result=c.ttir_to_linalg',' mod.context=ctx; result=c.ttir_to_linalg') |Set-Content generate.py -Encoding ascii`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; bash gen.sh 2>&1|tail -8'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; ls *ttadapter|ft Name,Length; rg -n 'scf.while|sync_block_wait.*PIPE_FIX.*flag = [45] |linalg.matmul |probe_' before.ttadapter|%{$_.Substring(0,[math]::min(95,$_.Length))}|select -First 17; rg -n 'scf.for|linalg.matmul |arith.select.*tensor<32x128xf32>' default.ttadapter|%{$_.Substring(0,[math]::min(112,$_.Length))}|select -First 13; git diff --no-index --stat ../kda-rm-kda-shape4-20261204/counter/before.ttadapter before.ttadapter`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; $a=gc before.ttadapter; foreach($i in (300..344+1476..1492+1548..1604)){if ($a[$i-1] -match 'sync_block|store|yield|scf.if|while|fixpipe|select|fill|cmpi|matmul|to_tensor|mulf'){"$i "+$a[$i-1].Trim().Substring(0,[math]::min(103,$a[$i-1].Trim().Length))}}; rg -n 'get_sub_block|constant 1024|pointer_cast' before.ttadapter|select -First 16`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; git grep -n chunk_kda_bwd_kernel_intra -- third_party/ascend/lib |head -24; sed -n "630,663p" third_party/ascend/backend/compiler.py'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; gc before.ttadapter|select -First 7; rg -n 'triton_gather' default.ttadapter|select -First 3; (gc default.ttadapter)[180..189]`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd ~/code/kda-intra-test-main-dev-20261201/src; sed -n "664,678p" third_party/ascend/backend/compiler.py; sed -n "43,65p" third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/MergeCubeBlock.cpp'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; $s=gc generate.py -Raw; $s=$s.Replace("('default','before')","('default','pre-cv')").Replace("if variant=='before':text=text.replace('@'+name+'(','@probe_'+name+'(')","if variant=='pre-cv':meta['enable_dynamic_cv_pipeline']=False"); $s=$s.Substring(0,$s.IndexOf(" Path(variant+'.ttadapter')")); $s+=@'
>  if variant=='default':
>   Path('default.ttadapter').write_text(result)
>  else:
>   ascend.passes.ttir.set_enable_buffer_insert_optimization(mod)
>   pre=mod.get_asm(enable_debug_info=True)
>   assert pre.count('@triton_gather')==2
>   Path('pre-cv.mlir').write_text(pre.replace('@triton_gather','@probe_gather'))
>   tmp=ir.parse_mlir_module('pre-cv.mlir',ctx); tmp.context=ctx
>   pm=ir.pass_manager(ctx)
>   ascend.passes.ttir.add_dynamic_cv_pipeline(pm,True)
>   pm.run(tmp,'dynamic_cv')
>   print('rc',c._get_then_remove_rc(tmp,'triton_ascend.dynamic_cv_pipeline.rc'))
>   Path('before.ttadapter').write_text(tmp.get_asm(enable_debug_info=True).replace('@probe_gather','@triton_gather'))
> '@; $s|Set-Content generate.py -Encoding ascii`
>
> - Ran `wsl -d Ubuntu -- bash -lc 'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; bash gen.sh 2>&1|tail -7; grep -n scf.while before.ttadapter|cut -c1-76'`
>
> - Ran `$d='C:/dev/node-packing/analysis/kda-wy-bak-shape4-20261204'; Set-Location $d; (gc generate.py -Raw).Replace('mod.get_asm(enable_debug_info=True)','str(mod)').Replace('tmp.get_asm(enable_debug_info=True)','str(tmp)')|Set-Content generate.py -Encoding ascii`
>
> <details><summary>Ran <code>'&quot;C:\\Program Files\\WindowsApps\\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\\dependencies\\native\\powershell\\pwsh.exe&quot; -Command &quot;wsl -d Ubuntu -- bash -lc '&quot;'&quot;'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; bash gen.sh 2&gt;&amp;1|tail -7; grep -n scf.while before.ttadapter|cut -c1-76'&quot;'&quot;'&quot;'</code></summary>
>
> ```bash
> $ '"C:\\Program Files\\WindowsApps\\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\\dependencies\\native\\powershell\\pwsh.exe" -Command "wsl -d Ubuntu -- bash -lc '"'"'cd /mnt/c/dev/node-packing/analysis/kda-wy-bak-shape4-20261204; bash gen.sh 2>&1|tail -7; grep -n scf.while before.ttadapter|cut -c1-76'"'"'"'
> ```
>
> Running
>
> Auto-review
>
> Status: denied
> Rationale: Automatic approval review failed: You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/settings/usage to purchase more credits or try again at 8:11 PM.
>
> </details>
>
> </details>
>
> System error
>
> You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/settings/usage to purchase more credits or try again at 8:11 PM.
</details>
