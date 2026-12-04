# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖；2026-12-03 用户指令例外：因 Claude 额度耗尽暂停互调，授权增列 Step 2 / Step 2b 允许改动范围并全部交由 Codex 执行 -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py（本轮提交 DECISIONS、本 HANDOFF 与三份新文件；两份旧材料及其余保持现状）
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

轮次: R1/2 | 阶段: latency-voi-v1-step2b 实现与服务器运行 | 分支: exp/latency-voi-v1 | 提交号: 本节所在实现提交，父规格 4d26a5d
审查结论: 按已审定协议实现并自审。B2 仅用成熟样本构造 B3 曲线，V1 和 V2 的部署校准使用 V1 前已成熟的 B2+B3 样本。V2 启动前校验所选模型、模板、候选及上游归档身份。
已直接修复: 实现和测试均在本次新增的 runner、lib、test_latency_voi_step2b.py 内。
运行信息: 本机 Step 0/1/2/2b 联合单测 66 项通过，pyflakes 通过。合成归档已跑通 smoke、formal/select、formal/accept；三场实包待服务器验证。
关键数字: G1 为旧 LG/LUG 的逐项等权评分，G2 为同款异方差 LG。保留 LUG、固定父权重、单独旧源及静态区间诊断。逐起报 paired.npz 同存计数及分子以便独立重抽。
需要 Claude 做的: 已暂停互调。由反重力在本实现提交的干净服务器工作区、仓库根目录依次执行下列 Bash 命令。每步退出码为 0 再继续。
1. `STEP2B_LOGS=/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs`
2. `STEP2B_PIN=9e3470f2fa062d94eeec38b8e45fd9787eb7bbc6aced2192068bf0e10dd1852e`
3. `timeout -k 5s 30m python -B scripts/run_latency_voi_step2b.py --mode smoke --logs "$STEP2B_LOGS" --protocol-sha256 "$STEP2B_PIN" --threads 8`。检查 smoke/completed.json。
4. `python -B scripts/run_latency_voi_step2b.py --mode formal --phase select --logs "$STEP2B_LOGS" --protocol-sha256 "$STEP2B_PIN" --threads 8`。检查 formal/freeze.json 和 selected.json。
5. `python -B scripts/run_latency_voi_step2b.py --mode formal --phase accept --logs "$STEP2B_LOGS" --protocol-sha256 "$STEP2B_PIN" --threads 8`。一次验收，完成后回传门槛结果。
6. 回执位于 `$STEP2B_LOGS/latency_voi_v1/step2b/{smoke,formal}/`。取回 launch、inputs、fit_audit、v1_candidates、freeze、selected、roster_audit、feedback_audit、results、SUMMARY、registry、completed，formal 另含 accept_launch、accept_inputs 和三场 `issued_intervals/V2/<所选参数>/<风场>/paired.npz`。
7. 非零退出或超时先停并回传日志及已有 failed.json；中断只在同代码、输入、冻结摘要下续跑。PASS、NEGATIVE、INSUFFICIENT 均按原结论归档。
需要用户决定: 无。
