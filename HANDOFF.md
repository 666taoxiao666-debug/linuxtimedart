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
<!-- 用户本轮指定由 Codex 实现并运行 G1K -->
轮次: R1/2 | 阶段: G1K | 分支: exp/G1K | 提交号: 与四个实现文件同一提交，父提交 1bb21c7。
审查结论: 已实现五臂开发段管线，合成测试覆盖 R1-B1、R1-B2、稀疏扇区回退、冻结边界和两个几何臂的父臂。
已直接修复: 按用户本轮授权接手实现和服务器运行。已同步上方供检查脚本读取的本轮文件范围。
运行信息: scripts/launch_g1k.sh all 依次执行 smoke、train、report；独立服务器工作树与输出目录按提交号区分。
关键数字: 本机 G1K、I0、WJB、X2 四组回归共 88 项通过、2 项因缺少 Torch 跳过。
需要 Claude 做的: 无。Codex 继续执行并取回本轮回执。
需要用户决定: 无。
