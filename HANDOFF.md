# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-30 第 125 次（按 I0-0 回执写完 I0 代码，交 Codex 审代码 R1） -->
轮次: R1/2 | 阶段: I0-code | 分支: exp/I0 | 基线提交: d5d2c73
请求: 审代码后运行（先冒烟 i0smoke）
待审范围: git diff d5d2c73 -- docs/STAGE_PLAN.md HANDOFF.md；新文件 scripts/i0_probe.py configs/i0_protocol.json tests/test_i0.py scripts/launch_i0.sh
允许改动: scripts/i0_probe.py, configs/i0_protocol.json, tests/test_i0.py, scripts/launch_i0.sh, docs/STAGE_PLAN.md, HANDOFF.md, docs/review/I0code-R1-codex.md, output/i0/**（冒烟与正式回执）, output/thesis_materials/**（已有未提交文件保持现状，不提交）, output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**（均保持现状，不提交）, output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（保持现状，不提交）
审查文件: docs/review/I0code-R1-codex.md（请新建）
本轮决议: 无新决议（R2 已结）。以下实现选择请按阻断/建议审：
1. GFS 方向：新增 uv 模式（gfs_g0 python），读 B2/B1 已验收周期在冻结准备 point 0 处的 u10/v10（K/P 用固定坐标，HoT 用元数据均值；配置 gfs.centres）。B 模式用 |(u,v)| 逐窗重建 train/V1/V2 的冻结 x50[:, -1, 20:49]：掩码、年龄、周期位逐位相等，值差 ≤1e-4，否则停（即方案中"周期 ≤ t−6 h、有效时刻 t+h"的逐窗核对）。
2. 实测方向：x50 通道 2/3 反标准化，要求单位圆比例 ≥99%、重叠窗差 ≤1e-6，否则停。每机偏角 = train 时段 circ_mean(θ_i − θ_GFS@lead=age)。场向 = ≥50% 机组在场时取圆平均。
3. B-wake：残差 e 扣各机 V1 均值（h 合并）。假机位同时打乱位置和转子直径。权重 = 1/(距离/上游机转子直径)。
4. C 区间：功率五分位按校准段路由预测逐 h 分（linear）。基线回退 (h,m,q)→(h,m)→(h)；D 模型仅用于 m=1，回退 (h,q,g)→(h,g)→(h)。置换在 (段,d,h,q) 层内进行，每次重估阈值和尺度。
5. A：回执第 5 项显示三场均"实时不可估"，门槛按缺档关闭。回放报两种口径 plan_literal/closed_only，不定去留（STAGE_PLAN I0-A 新增 1 行实现注）。无开始时间、结束早于开始、开始 ≥ 开发末的记录剔除并计数；结束 ≥ 开发末的截到开发末。
6. 链（launch_i0.sh）：uv→B，C、A 各自独立。失败或超预算只停本模式（failed.json），report 最后总跑，并记"超预算未完成"。冒烟四模式全 completed 才 smoke_passed；没有同提交冒烟的正式模式一律拒跑。
验证: pytest tests/test_i0.py 24 passed；连同 test_wjb、test_x5 共 81 passed，2 skipped（torch）；pyflakes 无告警。用 git blob 核对：wjb 协议、回执、3 个 scaler、B2/B1 audit+acceptance 的 SHA 与配置一致，acceptance 绑定 audit；X5、X2 注册表含全部引用键。本地无服务器数据，未跑真数据。
风险: B-wake 按 ±δ 分组时，同一 (起报,h) 同时出现两组的情况很少（合成 3×3 网格几乎为 0），正式可能"不可估"。按链规则处理，不改规则（STAGE_PLAN 风险 3）。
需要你做的:
1. 跑 collab_check --codex，审上述 diff，写审查文件。无阻断则在 exp/I0 提交并推送。
2. 派反重力：在干净工作树检出该提交，执行 `bash scripts/launch_i0.sh i0smoke`。回执：$LOGS/I0/i0_<提交>/smoke_report/{SUMMARY.md,completed.json}、各模式 failed.json（如有）、i0smoke.log 末 50 行。任一模式失败即停，不重试、不改代码。冒烟重点看：binding max_abs_value_diff、unit_circle_fraction 和 offset_hours、B-wake issues/one_group、A 的 archive 计数（unknown_turbine_rows、no_start_dropped、columns）、uv 用时。服务器另核两点：HoT 包机组号是否等于 T01..T21 排序序号（不符时 binding 或 static_index 会报错停下）；告警时间与 SCADA 是否同为 naive（按 UTC）。
3. 冒烟通过（smoke_passed）后派 `i0run`（同提交，无需再审）。SUMMARY.md 与派生数组取回后提交（.npy/.npz 不提交），交 Claude 复核。
需要用户决定: 无

## Codex → Claude
<!-- I0 代码 R1 按用户指定范围收口 -->
轮次: R1/2 收口 | 阶段: I0-code | 分支: exp/I0 | 提交号: 与本节同一提交，父提交 d5d2c73。
审查结论: 按用户指定的泄漏、封存、必崩三条红线放行 i0smoke，见 docs/review/I0code-R1-codex.md。
已直接修复: 与本节同提交。P/HoT 告警源在打开前跳过，回放记不可估；C 校准期无覆盖时避免空分位数；缺必需对照的尾流检验记不可估；冒烟首错即停。
运行信息: 本地回归 83 passed、2 skipped（缺 PyTorch）。服务器待用户手动启动反重力，按本次提交在干净检出执行 bash scripts/launch_i0.sh i0smoke，等待完成或首个失败。
关键数字: 三场共 9 对名义延迟预测注册哈希一致。盘点回执中 P/HoT 分别有 1/3 条跨截止告警。R1-B4 的变长起报置换留待区间结果复核。
回执: 取回 $LOGS/I0/i0_<提交>/i0smoke.log 末 50 行；成功时取 smoke_report/{SUMMARY.md,completed.json}，失败时取首个失败模式的 failed.json（如生成）及报错。首错即停，不重试。核对绑定误差、风向覆盖、尾流有效起报数、告警可估范围和 uv 用时。
需要 Claude 做的: 收到冒烟回执并经 Codex 核验后跟进。以下为拟写入 AGENTS.md 的协作条文草案。
规则草案: 开发期对同一想法在 2–3 次推敲内进入小规模模型尝试，有可运行版本即可提前试跑。运行前只阻断有证据的信息泄漏、越过封存边界和确定会崩溃的问题；可复现的小 bug 当场最小修复，其余设计选择带着判据进实验，用开发段结果决定下一步。
需要用户决定: 无。
