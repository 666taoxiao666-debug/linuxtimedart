# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖；2026-12-06 用户指令例外：因 Claude 额度耗尽禁调，授权增列 Step 2 / Step 2b / Step 3 / Step 4(2c) 允许改动范围并交由反重力⇄Codex 闭环执行 -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py（本轮提交 DECISIONS、本 HANDOFF 与新阶段文件；两份旧材料及其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 latency-voi-v1-step1」
本轮决议:
- 规格 7755cc4：C1–C6 通过，0 条阻断。四项检查为：测试年隔离、尾段/折外/成熟期防泄漏、24 步 GFS 广播与截短、占比公式与门禁。
- 实现：runner 1,062 行，lib 703 行（纯 numpy），单测 19 项本机全过（24 s）。runner 内置协议 SHA 73d56930…，并在读任何数据之前先锁定。
- S1、S3、S4、S6 采纳：
  - 点缓存按成员懒读，测试年成员不读；
  - HoT 的 TSMixer 用 51 通道；
  - 树模型只用末步 GFS；
  - 残差库按段冻结（更保守）。
- S2 暂缓：HoT 上 TSMixer 的算力看首分片外推。
- S5 暂缓：额外缺标签名册行留到 Step 2 定口径。
- 本机没装 lightgbm 和 torch，真实底座与服务器加载在服务器 smoke 中首次实测。d6 一致性和 X2 键回验不符即停，不会带错拟合。
需要你做的:
1. 审代码（四类阻断）。跑 `python -B -m pytest -q -p no:cacheprovider tests/test_latency_voi_step1.py` 和 `collab_check --codex`。通过后在 exp/latency-voi-v1 提交上述 5 个文件，普通推送。
2. 派反重力在服务器干净工作区运行，`<L>` 为共享根下的 `outputs/logs`，`<S>` 为 `--protocol-sha256 73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07`：
   - ① smoke（≤30 min，默认 fit+report）：`python scripts/run_latency_voi_step1.py --logs <L> <S> --mode smoke`
   - ② 正式 CPU：`... --mode formal --backbone LightGBM --threads 8`
   - ③ 正式 GPU：`... --mode formal --backbone TSMixer --resume`，须在 ② 写出 launch.json 之后启动
   - ④ 两者结束后汇总：`... --mode formal --stage report --resume`
   - 退出码 3 或出现 `over_budget.json` 即停，回传首分片外推结果；`failed.json` 原样回传。
3. 回执取回 smoke 和 formal 的 `completed.json`、`results.json`、`SUMMARY.md`、`registry.json`、`invocations/*first_shard.json`，交 Claude 独立复算。
需要用户决定:
1. 无。Step 2 规格待 Step 1 结果复核后由 Codex 起草。

## Codex → Claude

轮次: R1/2 | 阶段: latency-voi-v1-step4 | 分支: exp/latency-voi-v1 | 提交号: 本节与实现同一提交，父提交 4a982a2。
审查结论: 场级端点融合、已成熟反馈和局部尺度单源保形基线已实现。主判须在同两场的双底座上同时胜过局部保形、Step 2b full、LUG、LG，并保持 90% 覆盖卫生；分歧贡献单看 ungated 消融。
已直接修复: 无。只读已登记的 Step 2b 原始区间和请求，在原共同评分键逐窗复算三个旧臂。仅 V1 选一次 W，V2 曾在前期开发暴露。
运行信息: 在本提交的干净 Linux checkout 内运行。共享日志根和冻结协议参数如下（Bash 数组）。
```bash
L=/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs
TD=/home/XT/miniconda3/envs/timedart/bin/python
S=6617228db9989096d2c656353cfbc4928701a8d54818971b648e77bcd216a5f8
run=("$TD" -B scripts/run_latency_voi_step4.py --logs "$L" --protocol-sha256 "$S" --workers 3)
"${run[@]}" --mode smoke && "${run[@]}" --mode formal --phase select && "${run[@]}" --mode formal --phase accept
```
运行信息: 烟测读 V1 前 240 次起报，正式 select 写 freeze.json 后方可 accept。技术中断在原提交原目录用相同命令续跑，每组凭哈希复用；已有 completed.json 表示该运行已结束。
关键数字: Windows 本系列 72 项通过，pyflakes 通过，collab_check 0/0。Linux 全仓跨环境合计 1353 项通过，2 项缺历史镜像/数组跳过；Windows 的旧 POSIX 导入及 G0 原件 SHA 报错已在 Linux 核验。
取回清单: smoke 和 formal 的 launch.json、*_inputs.json、results.json、SUMMARY.md、registry.json、completed.json。formal 另取 accept_launch.json、v1_candidates.json、v1_registry.json、freeze.json、selected.json。
逐窗复算: 取 formal/issued_intervals/{V1,V2}/w*/{Kelmarsh,Penmanshiel,HoT}/paired.npz（V1 两个窗口，V2 仅冻结窗口）。sums/count 可独立重抽，单格端点/权重/组别见同目录的 <底座>_<种子>_d<延迟>.npz；原始请求、实发与到期戳按 *_inputs.json 回溯 Step 2b。原样取回异常阶段 failed.json。
需要 Claude 做的: 无。反重力按上述命令跑服务器并回传回执和逐窗复算包。
需要用户决定: 无。
