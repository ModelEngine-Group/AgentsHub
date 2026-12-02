# 验收材料

## 样例工程

`fixture_project/` 是一个可复现的最小 Keil 工程：

- STM32H743VITx + HAL，Target `demo`
- `Core/Src/stm32h7xx_it.c:8` 故意放 `HAL_Delay(1)`，用于触发 `isr_blocking`
- `MDK-ARM/build_demo.log` 是一份 0 error / 0 warning 的构建日志，供 `read_build_log` 解析
- `.stm32_copilot.yaml` 是工程画像模板，**使用前把 `root_dir` 改成样例工程在本机的绝对路径，`svd_path` 改成 Keil Pack 内 SVD 的实际路径**

## 跑验收

1. 先按 `../mcps/stm32copilot/README.md` 启动 MCP 服务。
2. 设置环境变量后运行：

```bash
set NEXENT_BASE=http://127.0.0.1:3000
set NEXENT_EMAIL=<你的 Nexent 账号>
set NEXENT_PASSWORD=<密码>
set BRIDGE_PYTHON=<装了 mcp 依赖的 python.exe>
python run_eval.py "工程根目录是 <fixture_project 绝对路径>。查 TIM1 的 BDTR 寄存器 MOE 位在第几位。" --out result.json --raw stream.sse
```

`--bridge` 参数可以让脚本自动拉起 / 终止 MCP 适配层。

## 验收用例

| # | 问题 | 预期调度 | 结果 |
|---|---|---|---|
| 1 | TIM1 BDTR MOE 位与绝对地址 | `hw_expert` + `query_svd` | 通过：bit15 / `0x40010044` |
| 2 | 实时性 + 构建产物双维度体检 | `rt_reviewer` + `build_diag` | 通过：3 个子智能体，6 次工具调用 |
| 3 | 中断阻塞审查 | `rt_reviewer` + `check_static_rules` | 通过：`stm32h7xx_it.c:8` 命中 `isr_blocking` |
| 4 | 构建日志 Flash/RAM | `build_diag` + `read_build_log` | 通过：Flash 42 972 B / RAM 28 296 B |
| 5 | 受控改码（只出 plan） | `firmware_dev` + `plan_source_edit` | 通过：生成 plan，diff 正确，未落盘 |

完整判定口径与平台问题见 `验收表.md`。
