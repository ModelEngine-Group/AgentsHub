"""Local smoke test for the DSA MCP tools. Run against a reachable server URL.

Usage: python verify-mcp.py [server_url]
Default URL: http://127.0.0.1:8766/mcp
Requires: pip install mcp
"""

import asyncio
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8766/mcp"


async def main() -> None:
    async with streamablehttp_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = [tool.name for tool in tools.tools]
            print("tools:", names)
            assert {"binary_search", "sort_check", "complexity_table"} <= set(names), "缺少工具"

            r = await session.call_tool("binary_search", {"values": [1, 3, 5, 7, 9, 11], "target": 9})
            print("binary_search(9):", r.content[0].text)
            assert '"found": true' in r.content[0].text.lower().replace("true", "true")

            r = await session.call_tool("sort_check", {"values": [5, 2, 4, 1], "algorithm": "insertion"})
            print("sort_check:", r.content[0].text)
            assert "sorted" in r.content[0].text

            r = await session.call_tool("complexity_table", {"n": 1000})
            print("complexity_table(1000):", r.content[0].text)
            assert "O(n log2 n)" in r.content[0].text
            print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
