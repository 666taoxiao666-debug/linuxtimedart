# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 按用户 2026-12-09 续办指令由 Codex 对齐字段。历史允许范围保留供门禁核对。 -->
轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: exp/elexon-market-voi-v1 | 基线提交: 0949079
请求: 复核实现、回归测试、提交推送，交反重力在服务器回放七组数据。
待审范围: git diff 0949079 -- docs/STAGE_PLAN.md configs/elexon_market_voi_v1_protocol.json scripts/*elexon_market_voi*.py tests/test_elexon_market_voi_v1.py HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step4b*.json, scripts/run_latency_voi_step4b*.py, scripts/latency_voi_step4b*.py, tests/test_latency_voi_step4b*.py, configs/latency_voi_step5*.json, scripts/run_latency_voi_step5*.py, scripts/latency_voi_step5*.py, tests/test_latency_voi_step5*.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py, configs/elexon_market_voi_v1_protocol.json, scripts/*elexon_market_voi*.py, tests/test_elexon_market_voi_v1.py, output/elexon_market_voi_v1/**
审查文件: 冻结方案见 docs/STAGE_PLAN.md，协议提交 533e37a。
本轮决议: 反重力已初审，运行阶段沿用原始预测和名册。
需要你做的: 本地验证后提交。反重力先验 HoT_V2，再运行全部。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: exp/elexon-market-voi-v1 | 提交号: 运行 39d2378，服务器检出 717aa1e。
审查结论: 七组市场结算回执已独立复算，数值一致；主时距的测站收益因场年和模型设置而异。
已直接修复: 本轮仅归档证据。SHA256SUMS 与核心 JSON 按原始字节入库。
运行信息: 7,410 份 SHA 全过；按半小时原件复核电价、关闸、申报、现金流和尾部，逐组重抽 7 日块与 8 起报块各 2,000 次，210 个面板、420 个分组，区间端点最大差 4.11e-13 以内。
本机测试: Elexon 10 项与 Step 0–5 的 82 项通过。额外全仓 pytest 在 Windows 收集历史测试时缺少 Unix fcntl 和 xarray；WSL 启动报 ERROR_NO_SYSTEM_RESOURCES。
关键数字: h2/h3/h4 已匹配 24,943/49,871/49,871 个半小时，分别缺价 229/473/473。历史价格均缺少起报前的版本发布时间，动态臂全部回退，NOT_IDENTIFIABLE。
h3 全时段净收入点估计 −0.215 至 +0.640 £/MWh。70 格中 7 日块 16 正、1 负、53 跨零，两套区间均为正 14 格。HoT 2025 有 8/10 格七日区间为正，HoT 2024 为 0/10。
h3 全时段尾部偏差成本减轻的七日区间 24 正、0 负、46 跨零；SP>P 子集为 9 正、5 负、56 跨零。CVaR95 以每半小时英镑计，绝对尾部受小时电量等分假设影响。
排查入口: output/elexon_market_voi_v1/panel_summary.csv 含每场年、底座、延迟、时距与子集的点估计及两套区间。results/<case>/inputs.json 追溯价格和预测来源，completed.json 登记面板 SHA。
本机或服务器从原件目录运行 sha256sum -c SHA256SUMS；在仓库根运行 python -B scripts/audit_elexon_market_voi.py output/elexon_market_voi_v1/results/<case>。价格原件及 NPZ 均保留在磁盘。
需要 Claude 做的: 无。
需要用户决定: 建议批准将实验分支合入 codex/self-evolving-wiki，以局部经济收益与尾部结果收官。
