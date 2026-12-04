# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖；2026-12-03 用户指令例外：因 Claude 额度耗尽暂停互调，授权增列 Step 2 允许改动范围并全部交由 Codex 执行 -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py（本轮提交 DECISIONS、本 HANDOFF 与三份新文件；两份旧材料及其余保持现状）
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

轮次: R1/2 | 阶段: latency-voi-v1-step2 实现自审与服务器运行 | 分支: exp/latency-voi-v1 | 提交号: 本节所在实现提交，规格 f977150
审查结论: 通过，0 条硬阻断。按用户授权由 Codex 完成实现、单测及自审，见 docs/review/DECISIONS.md 的 latency-voi-v1-step2 节。
已直接修复: 在本实现中拦截 Windows 根相对路径，用实目录重定向、跨底座缺口、未来真值与掩码置换、检查点及冻结文件篡改做回归。
运行信息: 本机 Step 2、Step 1、Step 0 合计 58 项通过，pyflakes 通过。合成归档跑通 smoke、select、accept。本机无服务器 183 个真实输入包。
关键数字: 58 项中 Step 2 有 24 项。LF 协议 8713b2fb524222037dd95ae86d02fbbd9f4bb6007b6dc3abec29c923c0588fe5。每底座 30 格取共同支持，V1 最多两轮，V2 仅一次。
需要 Claude 做的: 本阶段由反重力在服务器检出本实现提交，核对工程目录和工作区，在仓库根的同一 Bash 会话依次执行下列命令。已暂停 Claude 互调。
1. `STEP2_LOGS=/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs`
2. `STEP2_PIN=8713b2fb524222037dd95ae86d02fbbd9f4bb6007b6dc3abec29c923c0588fe5`
3. `python -B scripts/run_latency_voi_step2.py --logs "$STEP2_LOGS" --protocol-sha256 "$STEP2_PIN" --mode smoke --threads 8`；仅成功且 smoke/completed.json 为 COMPLETED 时继续。
4. `python -B scripts/run_latency_voi_step2.py --logs "$STEP2_LOGS" --protocol-sha256 "$STEP2_PIN" --mode formal --phase select --threads 8`；仅成功且 formal/freeze.json、selected.json 齐备时继续。
5. `python -B scripts/run_latency_voi_step2.py --logs "$STEP2_LOGS" --protocol-sha256 "$STEP2_PIN" --mode formal --phase accept --threads 8`；完成即取回结果。
6. 根目录为 `$STEP2_LOGS/latency_voi_v1/step2/{smoke,formal}/`。取回 launch.json、inputs.json、freeze.json、selected.json、v1_candidates.json、roster_audit.json、feedback_audit.json、results.json、SUMMARY.md、registry.json、completed.json，formal 加 accept_launch.json。issued_intervals/ 留服务器。
7. 非零退出立即停并取回日志及已有 failed.json。smoke 超时退出 124。仅同身份技术中断可用原命令续跑。正式 gate 取 PASS、NEGATIVE 或 INSUFFICIENT，三种均收口回传。
需要用户决定: 无。
