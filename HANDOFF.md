# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 按用户 2026-12-09 续办指令由 Codex 对齐字段。历史允许范围保留供门禁核对。 -->
轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: codex/self-evolving-wiki | 基线提交: cbe6998
请求: 按用户批准将七组 Elexon 结算证据并入主线，核对原件与阶段回归，更新总台账。
待审范围: git diff cbe6998 -- HANDOFF.md docs/review/DECISIONS.md output/thesis_materials/延迟失盖与决策价值_Step0至5证据收口_20261208.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step4b*.json, scripts/run_latency_voi_step4b*.py, scripts/latency_voi_step4b*.py, tests/test_latency_voi_step4b*.py, configs/latency_voi_step5*.json, scripts/run_latency_voi_step5*.py, scripts/latency_voi_step5*.py, tests/test_latency_voi_step5*.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py, configs/elexon_market_voi_v1_protocol.json, scripts/*elexon_market_voi*.py, tests/test_elexon_market_voi_v1.py, output/elexon_market_voi_v1/**
审查文件: 冻结方案见 docs/STAGE_PLAN.md，协议提交 533e37a。
本轮决议: 用户已批准合并，实验归档 6d28fd3。
需要你做的: 主线校验后同步远端。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: peer-power-v2 | 分支: exp/peer-power-v2 | 提交号: 承接 57fa8e7
审查结论: 用户要求继续优化同场机组信息，按原训练参数和验收口径做一次等维特征替换，待事后复核。上方 Claude 节仍是旧结算任务。
已直接修复: 第一轮训练无技术故障。第二轮仅新增脚本、配置和测试，前版、主线与标签保持原样。
运行信息: 首轮 0101bdb_r1 已结束，36 次拟合、42 项产物哈希相符，耗时 8.92 分钟，未通过。新轮使用独立目录 outputs/logs/peer_power_v2/，先验三场冒烟再运行一次，结束停监控。
关键数字: 首轮较 B_vec 的 V1 平均收益依次 −0.316/−0.148/−0.176 kW，V2 为 +0.249/+0.038/−0.642 kW。V1 平均绝对预测变动 25.40/28.46/21.95 kW。
本轮口径: 原三场 36 次拟合，对照 B_vec 及首轮。两主场须各自 MAE 降幅 ≥1%、区间下界为正、三种子全改善。HoT 描述。V2 重复使用只作探索。
验证: Windows 20 项通过，3 项依赖 Linux fcntl。服务器须 23 项全通过。未合主线。
本轮范围: git diff 57fa8e7 -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v2.json scripts/run_peer_power_v2.py tests/test_peer_power_v2.py output/peer_power_v2
需要 Claude 做的: 事后复核时间戳约定、同批机组、方位和原样本绑定。
需要用户决定: collab_check 仍按上方旧任务判范围越界及分支不符。保留独立实验分支，若后续合回，需先对齐和审核。
