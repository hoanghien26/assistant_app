import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Đảm bảo import được app package
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

from app.mcp.mcp_client import MCPClient

async def main():
    print("=== Khởi chạy MCP Client Notion ===")
    async with MCPClient() as client:
        # 1. Lấy danh sách tools
        tools = await client.list_tools()
        print(f"\n[+] Tìm thấy {len(tools)} tool(s) trên MCP Server:")
        for t in tools:
            name = t.get("name")
            desc = t.get("description", "")
            print(f"  - {name}: {desc[:80]}...")

        # 2. Test kết nối Notion với API Key trong .env
        print("\n[+] Đang kiểm tra kết nối Notion...")
        res = await client.call_tool("notion_connect")
        print("Kết quả notion_connect:", res)

        # 3. Test tìm kiếm trên Notion
        print("\n[+] Test tìm kiếm workspace Notion...")
        search_res = await client.call_tool("notion_search", {"query": "", "page_size": 5})
        print("Kết quả notion_search:")
        if isinstance(search_res, dict) and search_res.get("status") == "success":
            results = search_res.get("results", [])
            print(f"  Tìm thấy {len(results)} items:")
            for item in results:
                print(f"    - [{item.get('type')}] {item.get('title')} ({item.get('url')})")
        else:
            print(" ", search_res)

if __name__ == "__main__":
    asyncio.run(main())