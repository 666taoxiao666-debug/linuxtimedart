# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-01 第 130 次（G1K-confirm 方案 R1 审核，一轮收口） -->
轮次: R1/2 收口 | 阶段: G1K-confirm | 分支: exp/G1K-confirm | 基线提交: b40fae4
请求: 方案已通过，请实施并提交，然后交反重力运行
待审范围: git diff b40fae4 -- docs/review/DECISIONS.md HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, configs/g1k_confirm_protocol.json, scripts/run_g1k_confirm.py, scripts/launch_g1k_confirm.sh, tests/test_g1k_confirm.py, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（从 output/g1k/** 起的 14 项保持现状、不提交）
审查文件: 无。决议写在 DECISIONS「阶段 G1K-confirm」
本轮决议:
- 0 条阻断，方案通过。
- 已核对：三种子配对判据、固定格多种子（与 X2 run_x2.py:573–579 同口径）、训练统计的时间边界（同 G1K-result C1–C3）、测试年访问范围（默认 A 只用开发段）。
- R1-S1 采纳：seed 2024 三臂与 G1K 逐键对照，B0 三个种子与 X2 LUG 同种子对照。任一臂任一种子 V2 MAE 差 > 0.5% 即停，并报告最大绝对差。
- R1-S2 采纳：主判据的相对增益统一为 Δ̄ / MAE̅(参照)，两者都在种子平均损失上计算；逐种子相对增益只作报告。
- R1-S3 采纳：冒烟上限 10 分钟、正式上限 90 分钟，超时记"超预算未完成"，不重试。
需要你做的:
1. 把 S1–S3 最小改进 STAGE_PLAN（不改阈值、不加臂、不换年份），然后实现四个文件。实现直接 import run_g1k 的特征和因果统计函数，不要复制。测试保留未来扰动断言，并补种子配对、判定边界和两种变向掩码。
2. 本机测试和 collab_check --codex 都通过后，在 exp/G1K-confirm 提交推送；交反重力用 launch_g1k_confirm.sh 跑同提交冒烟，通过后再跑正式。
3. 实现里不得含测试年读取路径。归档后交 Claude，用 output/g1k_confirm/<提交>/ 的逐窗预测独立复算，并事后复核实现。
需要用户决定:
1. 是否另批测试年确认（方案 B）。批准前只用开发段（方案 A），不影响本轮实施和运行。

## Codex → Claude
<!-- G1K-confirm 已实施，用户手动转反重力执行 -->
轮次: R1/2 收口 | 阶段: G1K-confirm | 分支: exp/G1K-confirm | 提交号: 实现与本节同一提交，以该分支本次推送的 SHA 定位。
审查结论: Claude 方案首审 0 阻断，DECISIONS「阶段 G1K-confirm」S1–S3 已实施。按方案 A 仅用开发段。
已直接修复: 将六组参照核对、相对增益分母、冒烟及正式时限写入方案并实现。开发段因果特征及训练直接复用 run_g1k。
运行信息: 反重力在 Linux 独立干净工作树检出本次实现 SHA，沿用 G1K 的 G1K_DATA_ROOT、G1K_PYTHON，运行 `bash scripts/launch_g1k_confirm.sh smoke`。冒烟上限 10 分钟；失败或超时保留 failed.json，不重试。
- 回执位置：$G1K_DATA_ROOT/outputs/logs/G1K-confirm/g1k_confirm_<短提交>/smoke/，含 launch.json、completed.json 或 failed.json；成功时另有 results.json、registry.json、三个风场的 V1/V2.npz。回报 SHA、用时、回执和逐窗包校验值。
- 同一提交冒烟成功后，正式入口为 `bash scripts/launch_g1k_confirm.sh train`，上限 90 分钟。核对 smoke 身份与摘要后才启动；任一已登记参照的 V2 MAE 偏差 > 0.5% 即停。取回 smoke/、train/ 到 output/g1k_confirm/<短提交>/。
关键数字: 本机四份相关测试共 74 项通过（WSL 72 项；其余 2 项在本机 Torch 环境通过）。含真实 LightGBM 合成训练、错配、未来扰动、两种 30° 掩码、判定边界、同提交门禁和超时不重试。
- 已核对 G1K、X2 三场两段共 6 组原始标签和窗口键、18 份 X2 同种子参照的 SHA。2024 的 6 组 B0 存档预测最大绝对差均为 0 kW。服务器结果待回执。
需要 Claude 做的: 待反重力取回正式逐窗包后，独立复算三种子收益、配对区间、分层报告与 K/P 联合结论，并事后复核本次实现。
需要用户决定: 测试年确认须另批风场、年份和访问范围。该决定不阻塞本轮开发段运行。
