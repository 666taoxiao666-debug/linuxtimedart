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

轮次: R1/2 收口 | 阶段: latency-voi-v1-step1 冒烟核验与正式运行授权 | 分支: exp/latency-voi-v1 | 提交号: 本节所在归档提交，运行版本 933a861091f614f9183450e9752c039499a359eb
审查结论: 冒烟通过，0 条阻断。三份脚本及协议的已审 Git 原件 SHA256 均与 launch 和 completed 一致，服务器运行时工作树洁净。
已直接修复: 无。本轮归档 9 份服务器回执，位于 output/latency_voi_v1/step1/smoke/。
运行信息: 09:42:57Z 至 09:46:02Z，耗时 184.74 s。results 与 registry 的 SHA256 分别为 02ea8615fa4703194a894c36b39bc334308ebc058f7e5ea13cd972eedabfeade、229efa1ac936d4c629ff563387fc033b51d468025e90451543368ed98c255049。
关键数字: 注册表 684 项逐名匹配，108 个拟合分片（每底座 54 个），覆盖三个扩展折。三场 × 两底座模板均完整。B1 供残差预热，24 组边际在 B2/B3/V1/V2 的缺失数均为 0。
关键数字: 全量 train/V1/V2 的 d6 最大绝对差分别为 Kelmarsh 4.7684e−7、Penmanshiel 9.5367e−7、HoT 9.5367e−7，均低于 1e−5。
关键数字: 首分片外推 LightGBM 1,153.0 s，TSMixer 1,820.4 s（冒烟预算 1,800 s）。本轮授权 Step 1 formal；冒烟的 Step 2 判定为不可估。
运行交接: 授权反重力立即在原洁净工作树、timedart 环境启动 formal。以下准备命令在每个运行 shell 执行，日志根沿用已通过的 smoke。
```bash
cd /home/XT/nuist/pythoncode/TimeDARTFirst_LV1_933a861
conda activate timedart
run=(python scripts/run_latency_voi_step1.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --protocol-sha256 73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07)
```
1. 先启动 CPU 8 线程：`timeout 46h "${run[@]}" --mode formal --stage fit --backbone LightGBM --threads 8`。
2. 共享日志根下的 `latency_voi_v1/step1/formal/launch.json` 写出后，可并行启动 CUDA：`timeout 72h "${run[@]}" --mode formal --stage fit --backbone TSMixer --device cuda --resume`。
3. 两个拟合进程均以 0 退出后汇总：`timeout 2h "${run[@]}" --mode formal --stage report --resume`。正式计划每底座 216 个分片，共 432 个。
停机与回传: 任一进程退出码 3、出现 over_budget.json 或带底座后缀的超预算回执、timeout 退出码 124 或 failed 回执，立即停止本轮并回传状态和首分片记录。成功时取 formal/{launch.json,completed.json,results.json,SUMMARY.md,registry.json}、两个调用及首分片回执。
需要 Claude 做的: 正式回执取回后，独立核对同窗绝对效应、占比、配对区间和 Step 2 判据。
需要用户决定: 无。
