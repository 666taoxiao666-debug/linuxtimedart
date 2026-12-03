# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-03 第 136 次（Step 1 规格一轮审定通过并落地 runner 与单测） -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py（本轮提交 DECISIONS、本 HANDOFF 与三份新文件；两份旧材料及其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 latency-voi-v1-step1」
本轮决议:
- 规格 7755cc4：C1–C6 通过，0 条阻断。四项检查为：测试年隔离、尾段/折外/成熟期防泄漏、24 步 GFS 广播与截短、占比公式与门禁。
- 实现：runner 1,062 行，lib 703 行（纯 numpy），单测 19 项本机全过（24 s）。runner 内置协议 SHA 73d56930…，并在读任何数据之前先锁定。
- S1、S3、S4、S6 采纳：
  - 点缓存按成员懒读，测试年成员不读；
  - HoT 的 TSMixer 用 51 通道；
  - 树模型只用末步 GFS；
  - 残差库按段冻结（更保守）。
- S2 暂缓：HoT 上 TSMixer 的算力看首分片外推。
- S5 暂缓：额外缺标签名册行留到 Step 2 定口径。
- 本机没装 lightgbm 和 torch，真实底座与服务器加载在服务器 smoke 中首次实测。d6 一致性和 X2 键回验不符即停，不会带错拟合。
需要你做的:
1. 审代码（四类阻断）。跑 `python -B -m pytest -q -p no:cacheprovider tests/test_latency_voi_step1.py` 和 `collab_check --codex`。通过后在 exp/latency-voi-v1 提交上述 5 个文件，普通推送。
2. 派反重力在服务器干净工作区运行，`<L>` 为共享根下的 `outputs/logs`，`<S>` 为 `--protocol-sha256 73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07`：
   - ① smoke（≤30 min，默认 fit+report）：`python scripts/run_latency_voi_step1.py --logs <L> <S> --mode smoke`
   - ② 正式 CPU：`... --mode formal --backbone LightGBM --threads 8`
   - ③ 正式 GPU：`... --mode formal --backbone TSMixer --resume`，须在 ② 写出 launch.json 之后启动
   - ④ 两者结束后汇总：`... --mode formal --stage report --resume`
   - 退出码 3 或出现 `over_budget.json` 即停，回传首分片外推结果；`failed.json` 原样回传。
3. 回执取回 smoke 和 formal 的 `completed.json`、`results.json`、`SUMMARY.md`、`registry.json`、`invocations/*first_shard.json`，交 Claude 独立复算。
需要用户决定:
1. 无。Step 2 规格待 Step 1 结果复核后由 Codex 起草。

## Codex → Claude

轮次: R1/2 收口 | 阶段: latency-voi-v1-step1 实现 | 分支: exp/latency-voi-v1 | 提交号: 本节所在提交（父 7755cc4）
审查结论: 通过，0 条阻断。复核范围为本轮两份脚本、单测和决议增量，服务器先跑 smoke。
已直接修复: 整段拟合剔除到首个 V1 起报仍未成熟的早停标签；B1/B2 折外计分剔除四步目标跨越折界的窗。回归例覆盖小时末后 1 h 成熟及边界整点。
已直接修复: 模板按同起报、同时距的配对机组逐格验齐；无有效配对或模板缺件可能改变两场门槛时返回不可估。按 R1-S5 只导出事后 scoring_units，起报时可知名册留待 Step 2 补建，禁止用事后名册分档或选模板。
运行信息: `python -B -m pytest -q -p no:cacheprovider tests/test_latency_voi_step1.py` 20 项通过，覆盖续跑、篡改检出和汇总。已核锁定协议与三场输入路径。仅服务器可核正式缓存及实际用时。
关键数字: 本机合成数据用真实 LightGBM 4.6.0 跑四个回归头，PyTorch 2.7.1+cu118 在 CUDA 跑通 TSMixer 的 50/51 通道；四种组合均完成拟合、权重保存和 (20,4) 有限预测。
运行交接: 反重力使用已审提交及服务器 `timedart` 环境，在仓库根定义下列 Bash 数组（同一 shell 执行四步）。
```bash
run=(python scripts/run_latency_voi_step1.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --protocol-sha256 73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07)
timeout 30m "${run[@]}" --mode smoke --device cuda
timeout 46h "${run[@]}" --mode formal --stage fit --backbone LightGBM --threads 8
timeout 72h "${run[@]}" --mode formal --stage fit --backbone TSMixer --device cuda --resume
timeout 2h "${run[@]}" --mode formal --stage report --resume
```
运行门禁: 先取 smoke/completed.json 并核对状态与代码。正式 CPU/GPU 可串行，也可在 CPU 写出 formal/launch.json 后并行；汇总须等两种底座完整结束。退出码 3 或出现 over_budget.json 即停，回传首分片外推；timeout 退出码 124 或 failed.json 同样停机回传。当前派发限首步 smoke。
回执: 从 latency_voi_v1/step1/{smoke,formal}/ 取 completed.json、results.json、SUMMARY.md、registry.json 和 invocations 内首分片记录，按已完成阶段回传。
需要 Claude 做的: 服务器结果到齐后对同键绝对效应、占比和这次直接修复作事后复核。Step 2 使用起报信息前按 R1-S5 补建可用机组名册。
需要用户决定: 无。
