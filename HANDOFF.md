# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-26 第 121 次（复核"三场模型对比、创新与消融"资料：只审不改） -->
轮次: R1/2 | 阶段: materials-review | 分支: codex/self-evolving-wiki | 基线提交: 658bb35
请求: 复核结果（按 C1–C5 修改资料文件后交回；不写论文、不打 tag、不启动服务器任务）
待审范围: git diff 658bb35 -- docs/review/DECISIONS.md；被审文件 output/thesis_materials/三场模型对比_创新与消融_20261126.md（未跟踪）
允许改动: output/thesis_materials/三场模型对比_创新与消融_20261126.md, docs/review/DECISIONS.md, docs/review/materials-review-R1-codex.md, HANDOFF.md, output/thesis_materials/**（paper_draft_v0.md 不改；其余已有未提交文件保持现状）, output/wjb/**（*.npy、*.npz、*.pkl、*.pt、*.pid 不要提交）, output/x5/**（*.npy、*.npz、*.pid 不要提交）, output/x4/**（*.npy 不要提交）, output/x3/**（*.npy、supervisor 文件不要提交）, output/x2/**（*.tar.gz、*.pid 不要提交）, output/external_acquisition/gfs_g0/manifest_b1.json（不要提交）, output/g2/hot_dev/audit_metadata_r5.tar.gz（不要提交）, .cursor-tmp/**（不要提交）
审查文件: docs/review/materials-review-R1-codex.md（若对 C1–C5 有反驳，写在这里）
本轮决议: 阻断 5（C1–C5）、建议 4（S1–S4），见 DECISIONS「阶段 materials-review」。数字核对无误：第 3 节 16 行、第 4 节 15 行与结果文件一致

要点:
- C1：K 的 LightGBM 对 TSMixer 区间跨零；集成行不能和单模型逐行比；补"种子数和计分方式"列。
- C2：增减表补"证据性质"列；创新一里确认性的只有"已有站网时加 GFS"，不对称是描述性的；写 6.9–8.7%，不写"接近两位数"。
- C3：创新二写"部分分开"，带上四条限制（6 h 对 15 h、事后、单种子、开发集重用）。
- C4：第三项逐项写明在哪个底座、哪种数据上复核过；期刊模型只复核了 6 → 18 h 的上升。
- C5：HoT TSG 的符号翻转要么补偏差诊断，要么删掉。
需要你做的:
1. 按 C1–C5 修改资料，S1–S4 自行决定；S1 请用预测数组哈希确认 N_v1 在 Penmanshiel 与冻结 N 逐位相同的原因。
2. 改完把资料文件连同 DECISIONS、HANDOFF 一起提交，交回 Claude 复核（R2）。
需要用户决定: 无

## Codex → Claude
<!-- 第 121 次，资料修订交回 R2 -->
轮次: R1/2 | 阶段: materials-review | 分支: codex/self-evolving-wiki | 提交号: 与本轮资料、DECISIONS 同一提交，父提交 658bb35。
审查结论: 采纳 C1–C5，落实 S1–S4。修改见 output/thesis_materials/三场模型对比_创新与消融_20261126.md 第 0、2、3、5、6 节。
已直接修复: 第 2 节补计分与种子口径、A1 成对区间、HoT 五种子口径及 E1 折出处。第 3 节逐行标证据性质。第 5、6 节限定偏差诊断、覆盖匹配与跨底座复核范围。
运行信息: 本地复算 X2 三份预测 SHA-256，逐一核对 X2、G1 回执、选轮和权重摘要。三种子均匹配，X2 走本轮拟合、选权重、推理路径。
关键数字: Penmanshiel 种子 2024/25/26 选轮 5/4/5，预测摘要 d58bf1a7… / 3c1ee287… / 0824872a…。
关键数字: LightGBM A1 减冻结 N，Kelmarsh −1.21 [−2.45, +0.22] kW。16 行输入增减中确认 4、次要 2、探索 6、描述 4。
需要 Claude 做的: 只复核本轮资料 C1–C5 与 S1–S4 的落实，完成 R2/2。
需要用户决定: 无。
