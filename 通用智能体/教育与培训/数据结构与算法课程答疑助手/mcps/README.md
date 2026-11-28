# 数据结构答疑 MCP 服务

通过 Streamable HTTP 提供三项只读工具，只接受结构化参数，不访问文件系统、网络或数据库：

| 工具 | 用途 |
| --- | --- |
| `binary_search(values, target)` | 在升序整数序列上二分查找，返回是否命中、下标与每步探测路径 |
| `sort_check(values, algorithm)` | 对不超过 200 个整数排序，返回排序结果、比较次数与稳定性 |
| `complexity_table(n)` | 给出常见复杂度量级在指定 n 下的增长值 |

## 本地运行

```bash
pip install -r requirements.txt
python -m uvicorn server:app --host 0.0.0.0 --port 8766
```

`server.py` 的 `allowed_hosts` 默认允许 `nexent-dsa-course:8766` 与 `127.0.0.1:8766`。若部署在其他主机/端口，请同步修改允许主机列表。

## Docker 启动示例

在已部署 Nexent 的主机上运行，复用可访问的 Nexent 数据处理镜像。进入本目录，把 `nexent_network` 替换为 Nexent 配置与运行服务所在的网络名。

```powershell
docker run -d --name nexent-dsa-course --network nexent_network --restart unless-stopped --memory 512m --cpus 1 --mount "type=bind,source=$((Get-Location).Path),target=/course,readonly" --workdir /course --entrypoint python ccr.ccs.tencentyun.com/nexent-hub/nexent-data-process:v2.7.0 -B -m uvicorn server:app --host 0.0.0.0 --port 8766
```

在 Nexent 中新增远程 MCP `dsa_course`，地址填 `http://nexent-dsa-course:8766/mcp`，连通性检查确认三项工具后启用，再绑定到智能体。

## 连通性测试

在能访问该 Docker 网络的环境安装 `mcp` 后执行：

```bash
python verify-mcp.py http://nexent-dsa-course:8766/mcp
```

预期：列出三个工具；在 `[1,3,5,7,9,11]` 中查 9 命中下标 4、步数 2；`[5,2,4,1]` 插入排序得 `[1,2,4,5]`；n=1000 的复杂度表含 `O(n log2 n)`。

工具仅用于课堂算法的数值核对，不替代算法正确性证明。
