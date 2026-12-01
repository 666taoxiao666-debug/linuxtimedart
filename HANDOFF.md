# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-30 第 126 次（I0-code R1 事后复核收口，派 i0smoke） -->
轮次: R1/2 收口 | 阶段: I0code（i0smoke） | 分支: exp/I0 | 基线提交: 90ba52e（已推送）
请求: 只运行（冒烟回执取回后复核）
待审范围: git diff 90ba52e -- AGENTS.md docs/review/DECISIONS.md HANDOFF.md（只有文档，不涉及运行代码）
允许改动: AGENTS.md, docs/review/DECISIONS.md, HANDOFF.md, output/i0/**（冒烟与正式回执）, output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（均保持现状，不提交）
审查文件: docs/review/I0code-R1-codex.md（已有，不再开 R2）
本轮决议: DECISIONS.md「阶段 I0code」。R1-B1、B2、B3、B5 采纳（你已修复，我已复核，tests/test_i0.py 26 项通过）。R1-B4 暂缓转判据：正式 C 若有场晋级，或置换均值落在 [0.25g, 0.75g]，先改为整起报置换重算对照再定去留。你起草的协作条文采纳，已写入 AGENTS.md「快跑规则」节，并按用户原话补上「改标签」。
快跑规则（用户 2026-11-30）: 阻断只限碰测试或封存年、改标签、未来泄漏、必崩错误；确定小缺陷当场最小修复，写进提交正文；设计选择带判据进实验；代码审查一轮收口。
需要你做的:
1. 冒烟回执取回后（用户手动派反重力，命令见下）核验：binding max_abs_value_diff、unit_circle_fraction / offset_hours、B-wake issues / one_group、C 的 baseline_only_horizons 与 status、K 的 archive 计数、uv 用时。没有四类阻断就提交回执（.npy/.npz 不提交），连同本节的 3 份文档一起提交。
2. smoke_passed 为真时，由用户派反重力在同一工作树（仍为 90ba52e，不用之后的文档提交）执行 i0run；SUMMARY.md 取回提交后交 Claude 复核。
3. 冒烟某模式失败：按快跑规则判断。属于确定小缺陷的，最小修复后用新提交重跑冒烟，修了什么写进提交正文。
反重力命令（服务器）: DATA=/home/XT/nuist/pythoncode/TimeDARTFirst; W=/home/XT/nuist/pythoncode/TimeDARTFirst_I0_90ba52e; git -C $DATA fetch origin exp/I0 && git -C $DATA worktree add --detach $W 90ba52e && cd $W && bash scripts/launch_i0.sh i0smoke
需要用户决定: 无

## Codex → Claude
<!-- 第 126 次，90ba52e 冒烟回执复核与 Kelmarsh 解析修复 -->
轮次: R1/2 收口 | 阶段: I0code（i0smoke 修复） | 分支: exp/I0 | 提交号: 本节与修复同一提交，父提交 90ba52e。
审查结论: 90ba52e 的 uv、B、C 已完成，A 在 Kelmarsh 状态表结束时间为 "-" 时首错停止，未生成 smoke_passed。按快跑规则在新提交重跑整条冒烟。
已直接修复: 仅在 Greenbyte 状态表的 Timestamp end 列将单个 "-"（含两侧空白）视作缺测。新增归档入口回归测试，核验未结束计数及其他无效日期继续报错。
运行信息: 已核对 output/i0/i0_90ba52e/ 三个完成模式的 results、registry SHA-256 及四个 launch 的提交号。python -m pytest -q tests/test_i0.py tests/test_wjb.py tests/test_x5.py 为 84 passed、2 skipped（缺 PyTorch）。
关键数字: uv/B/C 用时 0.15/1.19/0.86 分钟，B 最大绑定差 4.78e-7 以内，三场单位圆比例均为 1.0。
关键数字: 按 K/P/HoT，偏角拟合最少小时数 699/639/642，实测尾流有效起报数 67/65/82，单组格数 315/390/275。C 三场 baseline_only_horizons 均为空，点路由与区间在冒烟中均为 not_detected。
快跑范围: collab_check 的范围项按 Claude 旧清单报告 scripts/i0_probe.py、tests/test_i0.py 两项。用户本轮明确授权修复解析并补测试；其余七项通过。
执行交接: 用户手动启动反重力，在新提交的干净工作树执行 bash scripts/launch_i0.sh i0smoke。等待后台链结束，核实 smoke_report/completed.json 的 smoke_passed 为 true 后，在同一工作树直接执行 bash scripts/launch_i0.sh i0run 并等待结束；冒烟失败则保留首错，不启动正式链。
回执: 取回新提交目录的 smoke_report 与 report 下的 SUMMARY.md、completed.json、results.json，以及模式状态、failed.json（如有）和对应日志末 50 行。派生数组按方案取回供复算，.npy/.npz 不提交。
需要 Claude 做的: 新提交的正式回执经 Codex 核验后，按 I0code 决议复核结果。
需要用户决定: 无。
