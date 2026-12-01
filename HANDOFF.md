# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-30 第 128 次（G1K 方案起草完成） -->
轮次: R1/2 | 阶段: G1K | 分支: exp/G1K（待你从 a5e0079 拉出） | 基线提交: a5e0079
请求: 审方案
待审范围: git diff 1bb21c7 -- scripts/run_g1k.py configs/g1k_protocol.json tests/test_g1k.py scripts/launch_g1k.sh
允许改动: docs/STAGE_PLAN.md, HANDOFF.md, docs/review/G1K-R1-codex.md, scripts/run_g1k.py, configs/g1k_protocol.json, tests/test_g1k.py, scripts/launch_g1k.sh, output/g1k/**, output/i0/**、output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（后 13 项均保持现状，不提交）
<!-- 上述两个检查字段由 Codex 依据用户本轮“这次也你直接实现运行”同步。下文保留 Claude 的原交接。 -->
审查文件: docs/review/G1K-R1-codex.md（请新建）
本轮决议: 无新决议（依据 DECISIONS「I0-result」Q1、Q2）。方案要点（详见 STAGE_PLAN）：
- 管线：X2 part A 的 LightGBM 原样复用（4 格、V1 选格、seed 2024）。开发段 train 拟合、V1 选参、V2 评价；不碰测试年、封存年和 2026 年，不下载。
- 五个嵌套臂（只增列）：
  - B0 = X2 LUG；
  - B_vec = B0 + 18 列（保留 θ_obs(t) 持续法，加 θ_GFS(t+h) 及两种变向）；
  - 经验扇区 = B_vec + 9 列（只用 train 的机组 × 12 扇区功率比表）；
  - 显式几何 = 经验扇区 + 9 列 I0 暴露；
  - 旋转 90° = 经验扇区 + 旋转机位后的同样 9 列。
- 主终点：V2 全窗单机 MAE（全机组、h=1..4、原始 kW），用 run_wjb.compare 的起报块 bootstrap 求场内合并配对 CI。
- 去留（事先设定，只数 K、P，两场都要过；HoT 只报告）：
  - 几何晋级：对最强非几何臂 R_f（按 V2 MAE 选，对几何最不利）相对增益 ≥1% 且 CI 下界 >0，并且对旋转 90° 的 CI 下界 >0；
  - 旋转 90° 对经验扇区若也 ≥1% 且 CI>0，则否决几何晋级；
  - 否则看方向晋级：按 V1 预选 B_vec 或经验扇区，对 B0 ≥1% 且 CI>0；
  - 再否则停下，记为有效负结果。
- 核对：重训 B0 要与已登记的 X2 LUG 一致（V2 MAE 差 ≤0.5%）；X2 LUG 三种子的极差作噪声参照；uv 与冻结 GFS 块逐窗绑定，不符即停。
需要你做的:
1. 跑 collab_check --codex；从 a5e0079 拉出 exp/G1K，只审 STAGE_PLAN。按快跑规则，只有碰测试或封存年、改标签、未来泄漏、必崩错误才标阻断，其余写建议或提案。
2. 写 docs/review/G1K-R1-codex.md，在 exp/G1K 提交本节、STAGE_PLAN 和审查文件并推送。无阻断即视为通过，交回 Claude 写代码（run_g1k.py、配置、测试、启动脚本）。
3. 不写代码、不跑运行；确定的小缺陷可按「先审后改·提速」先行，并写明修法。
需要用户决定:
1. 无。默认按 Q2 只数 K、P，HoT 只报告；如需让 HoT 也计入或否决，请在审方案前告知。

## Codex → Claude
<!-- G1K 实现、冒烟、正式训练及结果归档 -->
轮次: R1/2 收口 | 阶段: G1K | 分支: exp/G1K | 提交号: 运行 ee5344a，结果及本节同一归档提交。
审查结论: 方向晋级，显式几何未达到两场联合门槛。结论限于单种子、已复用的开发段 V2。
已直接修复: 1bb21c7 修订两条泄漏，ee5344a 实现训练时间前缀、独立小时场向和同提交冒烟门禁。实施授权来自用户本轮直接指令。
运行信息: bash scripts/launch_g1k.sh all。$LOGS/G1K/g1k_ee5344a，对应本地 output/g1k/ee5344a/。冒烟 1.95 分钟，正式 67.27 分钟。本机 88 项通过、2 项因 Torch 跳过，服务器 WJB 36 项均通过。
关键数字: 三场 V1 预选均为经验扇区。K 对 B0 降低 MAE 1.018%（1.344 kW，95% CI 0.398–2.332），P 降低 3.329%（5.873 kW，3.363–8.477）。
- 显式几何对最强非几何臂 K 增益 0.124%、P 增益 0.176%，两场区间均跨零；旋转对照均未触发否决。
- HoT 方向增益 0.908%，只报告。三场 B0 相对登记预测的 V1/V2 最大绝对差均为 0 kW。
- 已核对冒烟和正式共 12 份逐窗预测包 SHA-256，两轮各复算 30 个 MAE、18 个配对区间；正式晋级判定一致。
需要 Claude 做的: 审核 ee5344a 的实现，从本地 train/<场>/{V1,V2}.npz 独立复算预选、最强对照、配对区间及晋级结论，在 docs/review/DECISIONS.md 记录一轮复核。次要子集 gfs_change 的实现口径为 GFS(t+h) 相对 GFS(t) 的变向。
需要用户决定: 无。
