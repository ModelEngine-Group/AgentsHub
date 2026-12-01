"""Read-only algorithm verification tools for the data-structures course assistant.

Provides three MCP tools over Streamable HTTP:
  binary_search - trace binary search on a sorted integer list
  sort_check    - sort a small integer list and report comparison counts
  complexity_table - compare growth of common complexity classes at a given n
"""

from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

mcp = FastMCP(
    "dsa_course",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["nexent-dsa-course:8766", "nexent-config:8766", "127.0.0.1:8766", "localhost:8766"],
        allowed_origins=[],
    ),
)

MAX_LEN = 200
MAX_ABS = 10**9


def _validate_ints(values: list[int]) -> str | None:
    if not isinstance(values, list) or len(values) > MAX_LEN:
        return f"values 必须是列表且长度不超过 {MAX_LEN}"
    if any(not isinstance(v, int) or isinstance(v, bool) or abs(v) > MAX_ABS for v in values):
        return f"元素必须为整数且绝对值不超过 {MAX_ABS}"
    return None


@mcp.tool()
def binary_search(values: list[int], target: int) -> dict:
    """在升序整数序列上做二分查找，返回是否命中、下标与每步探测的下标路径。"""
    err = _validate_ints(values)
    if err:
        return {"error": err}
    if values != sorted(values):
        return {"error": "values 必须为升序排列，二分查找的前提是有序"}
    low, high = 0, len(values) - 1
    steps = []
    while low <= high:
        mid = (low + high) // 2
        steps.append({"low": low, "high": high, "mid": mid, "value": values[mid]})
        if values[mid] == target:
            return {"found": True, "index": mid, "steps": steps, "step_count": len(steps)}
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return {"found": False, "index": -1, "steps": steps, "step_count": len(steps)}


@mcp.tool()
def sort_check(
    values: list[int],
    algorithm: Literal["insertion", "selection", "bubble", "quick", "merge"] = "insertion",
) -> dict:
    """对小规模整数序列排序，返回排序结果、比较次数与是否稳定，用于核对课堂算法。"""
    err = _validate_ints(values)
    if err:
        return {"error": err}
    stable = algorithm in ("insertion", "bubble", "merge")
    comparisons = 0
    data = list(values)

    if algorithm == "insertion":
        for i in range(1, len(data)):
            key = data[i]
            j = i - 1
            while j >= 0:
                comparisons += 1
                if data[j] > key:
                    data[j + 1] = data[j]
                    j -= 1
                else:
                    break
            data[j + 1] = key
    elif algorithm == "selection":
        for i in range(len(data)):
            min_idx = i
            for j in range(i + 1, len(data)):
                comparisons += 1
                if data[j] < data[min_idx]:
                    min_idx = j
            data[i], data[min_idx] = data[min_idx], data[i]
    elif algorithm == "bubble":
        n = len(data)
        for i in range(n):
            swapped = False
            for j in range(0, n - 1 - i):
                comparisons += 1
                if data[j] > data[j + 1]:
                    data[j], data[j + 1] = data[j + 1], data[j]
                    swapped = True
            if not swapped:
                break
    elif algorithm == "quick":
        def partition(lo: int, hi: int) -> int:
            nonlocal comparisons
            pivot = data[hi]
            i = lo - 1
            for j in range(lo, hi):
                comparisons += 1
                if data[j] <= pivot:
                    i += 1
                    data[i], data[j] = data[j], data[i]
            data[i + 1], data[hi] = data[hi], data[i + 1]
            return i + 1

        def quick(lo: int, hi: int) -> None:
            if lo < hi:
                p = partition(lo, hi)
                quick(lo, p - 1)
                quick(p + 1, hi)

        quick(0, len(data) - 1)
    else:  # merge
        def merge(left: list[int], right: list[int]) -> list[int]:
            nonlocal comparisons
            out = []
            i = j = 0
            while i < len(left) and j < len(right):
                comparisons += 1
                if left[i] <= right[j]:
                    out.append(left[i])
                    i += 1
                else:
                    out.append(right[j])
                    j += 1
            out.extend(left[i:])
            out.extend(right[j:])
            return out

        def mergesort(arr: list[int]) -> list[int]:
            if len(arr) <= 1:
                return arr
            mid = len(arr) // 2
            return merge(mergesort(arr[:mid]), mergesort(arr[mid:]))

        data = mergesort(data)

    return {
        "algorithm": algorithm,
        "input": values,
        "sorted": data,
        "comparisons": comparisons,
        "stable": stable,
        "n": len(values),
    }


@mcp.tool()
def complexity_table(n: int) -> dict:
    """给出常见复杂度量级在指定 n 下的增长值，辅助比较算法效率。"""
    import math

    if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n > 10**9:
        return {"error": "n 必须为 1 到 1000000000 之间的整数"}
    values = {
        "O(1)": 1,
        "O(log2 n)": round(math.log2(n), 3),
        "O(n)": n,
        "O(n log2 n)": round(n * math.log2(n), 3),
        "O(n^2)": n * n,
        "O(n^3)": n**3,
    }
    return {"n": n, "growth": values}


mcp_app = mcp.streamable_http_app()
app = mcp_app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8766, log_level="info")
