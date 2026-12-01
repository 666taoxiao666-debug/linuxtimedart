# G1K 开发段结果

联合判定为 **方向晋级**。HoT 只报告。

| 场 | B0 | B_vec | 经验扇区 | 显式几何 | 旋转 90° |
|---|---:|---:|---:|---:|---:|
| Kelmarsh | 132.101 | 130.973 | 130.756 | 130.594 | 130.833 |
| Penmanshiel | 176.458 | 170.578 | 170.584 | 170.279 | 170.962 |
| HoT | 186.179 | 183.342 | 184.489 | 183.048 | 182.934 |

表中为 V2 全窗 MAE（kW）。配对增益正值表示候选臂误差更低。

## Kelmarsh

- geometry 对 sector（geometry_ref）增益 0.12%，差值 0.162 kW，95% CI [-0.348, 0.689] kW。
- geometry 对 rot90（geometry_rot）增益 0.18%，差值 0.239 kW，95% CI [-0.194, 0.744] kW。
- rot90 对 sector（veto）增益 -0.06%，差值 -0.077 kW，95% CI [-0.539, 0.381] kW。
- sector 对 B0（direction）增益 1.02%，差值 1.344 kW，95% CI [0.398, 2.332] kW。
- B_vec 对 B0（vector）增益 0.85%，差值 1.128 kW，95% CI [0.109, 2.265] kW。
- sector 对 B_vec（sector）增益 0.17%，差值 0.217 kW，95% CI [-0.535, 0.990] kW。

几何条件 False，旋转否决 False，方向条件 True。

## Penmanshiel

- geometry 对 B_vec（geometry_ref）增益 0.18%，差值 0.300 kW，95% CI [-0.635, 1.149] kW。
- geometry 对 rot90（geometry_rot）增益 0.40%，差值 0.683 kW，95% CI [-0.817, 2.172] kW。
- rot90 对 sector（veto）增益 -0.22%，差值 -0.378 kW，95% CI [-1.715, 1.097] kW。
- sector 对 B0（direction）增益 3.33%，差值 5.873 kW，95% CI [3.363, 8.477] kW。
- B_vec 对 B0（vector）增益 3.33%，差值 5.879 kW，95% CI [3.406, 8.481] kW。
- sector 对 B_vec（sector）增益 -0.00%，差值 -0.006 kW，95% CI [-0.949, 0.837] kW。

几何条件 False，旋转否决 False，方向条件 True。

## HoT

- geometry 对 B_vec（geometry_ref）增益 0.16%，差值 0.294 kW，95% CI [-0.363, 1.030] kW。
- geometry 对 rot90（geometry_rot）增益 -0.06%，差值 -0.114 kW，95% CI [-0.657, 0.519] kW。
- rot90 对 sector（veto）增益 0.84%，差值 1.555 kW，95% CI [0.861, 2.345] kW。
- sector 对 B0（direction）增益 0.91%，差值 1.690 kW，95% CI [0.117, 3.240] kW。
- B_vec 对 B0（vector）增益 1.52%，差值 2.837 kW，95% CI [1.513, 4.314] kW。
- sector 对 B_vec（sector）增益 -0.63%，差值 -1.147 kW，95% CI [-1.976, -0.385] kW。

几何条件 False，旋转否决 False，方向条件 False。

本轮使用 seed 2024，V2 为多次复用的开发段。K、P 两场按 V1 均选中经验扇区，达到事先设定的方向晋级条件。
