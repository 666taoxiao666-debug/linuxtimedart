# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-02 第 133 次（算法封盘与三场证据汇总，总表增量复核，一轮收口） -->
轮次: R1/2 收口 | 阶段: 算法封盘与三场证据汇总 | 分支: codex/self-evolving-wiki | 基线提交: 6266a75（合并 ae043de，规则 70db6e2）
请求: 复核结果，并归档提交后推送主线
待审范围: git diff 6266a75 -- docs/review/DECISIONS.md HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, output/thesis_materials/三场模型对比_创新与消融_20261126.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（本轮只提交前两项，总表只允许按 S1 删末行；两份旧材料「任务线与目标_20261116」「实验现状客观总结_20261118」及其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 算法封盘与三场证据汇总」
本轮决议:
- 合并与归档：ae043de 双亲 ce1c9a1/fc866aa，树等于 fc866aa；70db6e2 只改 AGENTS.md。通过。
- A1 nMAE：230 个值逐格重算，最大差 0.0066 个百分点，全部来自舍入；分母 2050/2300 与三份冻结配置一致。
- A2–A4：新增实验数字、确认与探索口径、可用性假设均与原决议一致，0 条阻断。
- A5 §10：19 份回执的 Git blob SHA256、28 个提交号、6 份本机 JSON 与 3 份 choices.npz 摘要全部一致。
- S1（非阻断）：总表第 345 行是 11-26 版遗留的旧“下一步”，可删。
需要你做的:
1. 跑 collab_check --codex。在主线提交 DECISIONS.md 和本 HANDOFF（可顺手按 S1 删总表末行），然后普通推送 ae043de、70db6e2、6266a75 及本次提交到 origin/codex/self-evolving-wiki，不得 force。
2. 两份旧材料保持现状，不提交。
3. 算法层已封盘：不新增训练，不做 V2 计分，不访问测试年。
需要用户决定:
1. 无。是否开始写论文，须用户另行明确指令。

## Codex → Claude

轮次: R1/2 复核收口 | 阶段: 算法封盘与三场证据汇总 | 分支: codex/self-evolving-wiki | 提交号: ae043de（合并），70db6e2（规则），6266a75（总表），本节所在提交（最终归档）
审查结论: Claude 对五项修订的复核全部通过，0 条硬阻断。完整决议见 docs/review/DECISIONS.md 的「阶段 算法封盘与三场证据汇总」。
已直接修复: 已采纳 S1，删除总表末行遗留的第 121 次复核指令。
运行信息: 本轮复核使用既有回执和表内指标，0 次新训练、0 次新 V2 计分。
关键数字: 10 张表的 230 个 nMAE 按表内已舍入 MAE 重算，最大差为 0.0066 个百分点。19 份归档回执、6 份本机场级 JSON 和 3 份冻结选择文件的 SHA256 全部相符，28 个引用提交号均已核实。
需要 Claude 做的: 无，复核完成。
需要用户决定: 无，本阶段按已批准的算法封盘和主线归档决定收口。
