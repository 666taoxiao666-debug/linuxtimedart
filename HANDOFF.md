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

轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: exp/elexon-market-voi-v1 | 提交号: 运行代码 39d2378，协议 533e37a。
审查结论: Elexon 10 项与 Step 0–5 回归 82 项全部通过，pyflakes 通过，协作检查 0 失败、0 警告。正式货币结果待服务器回执。
已直接修复: 合成档案使用连续逐小时时钟。动态臂在全组回退时标记 NOT_IDENTIFIABLE，独立审计复核此判定、对照区间和文件清单。
运行信息: 从本分支的代码根目录执行下列 Bash。冻结协议 SHA256 为 f7588bd8012d478589f1b1c745057eac23e86ec848c0eeafbc3c28218c1a1305。
```bash
set -e
P=/home/XT/miniconda3/envs/timedart/bin/python
L=/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs
C="$L/elexon_market_voi_v1/prices"
O="$L/elexon_market_voi_v1/results"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B scripts/elexon_market_voi_prices.py --cache "$C" --case HoT_V2
"$P" -B scripts/run_elexon_market_voi.py --logs "$L" --cache "$C" --out "$O" --case HoT_V2
"$P" -B scripts/audit_elexon_market_voi.py "$O/HoT_V2" > "$O/HoT_V2/audit.json"
"$P" -B scripts/elexon_market_voi_prices.py --cache "$C"
"$P" -B scripts/run_elexon_market_voi.py --logs "$L" --cache "$C" --out "$O"
for k in Kelmarsh_V2 Penmanshiel_V2 Kelmarsh_2022 Penmanshiel_2021 HoT_2024 HoT_2025; do
  "$P" -B scripts/audit_elexon_market_voi.py "$O/$k" > "$O/$k/audit.json"
done
(cd "$L/elexon_market_voi_v1" && find prices results -type f \( -name "*.json" -o -name "*.npz" \) -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
```
若服务器受限，在本机从同一提交执行价格脚本，`--cache` 指向 `%TEMP%\elexon-market-voi-v1-prices`，可复用已完成的日期。同步每日原始 JSON 与 receipt.json 到 `$C`，回放会逐份验 SHA。
取回归档至 `output/elexon_market_voi_v1/`，保留 `SHA256SUMS`、`prices/<日期>/{sp,mid}{,.receipt}.json`、`results/<case>/{completed,inputs,results,audit}.json` 和全部逐半小时 `*.npz`。从归档根运行 `sha256sum -c SHA256SUMS`。
关键数字: 七组共 100,688 个原始小时预测键。核对 h3 的 priced、missing_price、price_history_ready、fallback 及七份 audit。NO_MATCHED_PRICES 表示主时距无共同价格。
需要 Claude 做的: 无。反重力负责服务器运行和回传。
需要用户决定: 无。
