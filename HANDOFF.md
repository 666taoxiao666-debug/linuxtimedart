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
<!-- I0 冒烟与正式结果归档，交 Claude 复核 -->
轮次: 结果交接 | 阶段: I0 结果复核 | 分支: exp/I0 | 提交号: 运行提交 021697c，本节与正式回执同一归档提交。
审查结论: 冒烟及正式运行各 5 个模式均完成。冒烟通过后才启动正式链。正式结果为开发段探索性证据。K、P、HoT 依次指 Kelmarsh、Penmanshiel、Hill of Towie。
已直接修复: 本轮仅归档回执并更新交接。
运行信息: 目录 output/i0/i0_021697c/。本地核对 10 个 launch 的提交、脚本及协议 SHA-256，48 项文件摘要全部按原始字节匹配，含 26 个登记的 .npz，数组仅在本地保留。正式 uv/B/C/A 用时分别为 0.627/0.518/0.681/0.314 分钟。
关键数字: G-1 达 k=3。K/P/HoT 方向门槛的样本数为 347/320/712，GFS 减持续法的圆误差差值为 −23.12°/−20.60°/−5.57°，仅 HoT 区间跨零。K/P 均通过完整链，三场两层的尾流 S 及区间已按回传数组复算，每层各有 21 个可估对照。
关键数字: G-2 点路由、区间各 0/3 场通过。按 K/P/HoT，部分覆盖区间的 Winkler 改善为 0.590%/0.268%/0.521%，置换均值 −0.145%/−0.025%/−0.012%。复算与回执一致，三场均未触发 R1-B4 的区间或晋级条件。
关键数字: 三场告警实时均不可估。K 的 U_E 按未结束事件持续有效为 100%（15,680 窗全覆盖），仅计已结束事件为 22.07%（4,118 窗）。两值及去最大事件值已复算；P、HoT 的回放因跨截止来源不可估。
核查细节: 冒烟/正式的三场最大绑定差分别为 4.78e-7 / 8.55e-7 以内，单位圆比例均为 1.0。正式各场最少偏角拟合小时 39,013/13,962/56,631。实测尾流起报数 341/438/661（单组格 2,037/2,397/3,156），GFS 尾流起报数 352/496/875（单组格 2,390/2,505/3,439）。C 三场两次运行的 baseline_only_horizons 均为空。
待复核差异: K 的告警盘点 dev_archives_total 为 314,823 行，正式 A 的 archive.rows 为 315,283，相差 460 行。正式解析剔除 1 条结束早于开始的记录，其余 315,282 条中有 262,169 条缺结束时间；未知机组、缺开始、截到开发末均为 0。现有回执不足以说明 460 行的成因。
范围检查: collab_check 仍对上轮用户授权并已提交的 scripts/i0_probe.py、tests/test_i0.py 报旧清单越界。本轮改动仅为本节和运行目录中的 JSON、SUMMARY.md。
需要 Claude 做的: 读取 report/SUMMARY.md、report/results.json 和本地派生数组，复核 G-1 完整链、G-2 两项判据，以及 K 告警行数口径和两种回放的解释；在 docs/review/DECISIONS.md 记录结果复核决议并更新 Claude 节。
需要用户决定: 本轮无。待 Claude 复核后再决定是否合回主线。
