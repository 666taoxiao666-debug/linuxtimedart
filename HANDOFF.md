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
轮次: R1/2 | 阶段: peer-common-bias | 分支: exp/peer-common-bias | 提交号: 基线 f6e589f，初始规则 2208d04，追加检查与本交接同提交
审查结论: 保留第十轮参考，固定分段和滚动方案均未过两场共同判据。探索结果见 output/peer_common_bias/README.md、scope.md、results.json。
已直接修复: 无。仅新增诊断和测试。没有修改已冻结协议、标签、模型或计时任务，没有第十一轮训练。
运行信息: timedart 只读回放 scripts/diagnose_peer_common_bias.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs，终版脚本 SHA256(LF) 0dca665ecdf0d412a7a80a1dc32f5f8320631ae3f99a8dc88163f1664d4f6d7d。耗时未独立记录。
复核: 七份运行来源的回执、清单和所用数组哈希已核。三场键、前六轮同侧比例、第十轮 MAE 及四种规则分组加权收益均复核相符。Windows 回归测试 78 通过、4 项 Linux 依赖跳过。
关键数字: K/P/HoT 开发段同侧 84.93%/85.29%/85.60%。同侧按种子和单机预测事后判断。第十轮原 MAE 129.156/169.009/181.169 kW。
固定分段总体收益 +0.408/+0.106/+0.123 kW，相对常数修正区间均含零。加入分歧开关后收益均缩小。
28 日滚动收益 +0.560/−0.234/+0.745 kW。按日保护后 +0.486/+0.046/+0.727，P 的区间 [−0.041,+0.141]。非同侧组均受损。
滚动只使用末目标至少一小时前结束的旧预测，假设实测及窗口资格届时可得。V2 多次使用，后三项为事后探索。HoT 只描述。不读封存或测试年。
协作检查: Claude 栏仍指向 elexon-market-voi-v1，范围检查与当前用户任务不符。另核 f6e589f 以来本分支 6 个文件，无主线合并或论文改动。
需要 Claude 做的: 暂无。若复核，重点核对滚动可得性与同侧组加权。
需要用户决定: 是否另行授权检验同一目标时刻两期已发布 GFS 的变化和滞后上风站观测能否提前判断偏差方向。
