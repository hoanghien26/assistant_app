import { Client } from "@notionhq/client";

/**
 * Danh sách định nghĩa Tools Notion chuẩn MCP.
 */
export const NOTION_TOOLS = [
  {
    name: "notion_connect",
    description: "Xác minh kết nối Notion và lấy thông tin workspace / bot hiện tại.",
    inputSchema: {
      type: "object",
      properties: {},
      required: [],
    },
  },
  {
    name: "notion_search",
    description: "Tìm kiếm các trang (pages) hoặc cơ sở dữ liệu (databases) trong Notion theo từ khóa query.",
    inputSchema: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "Từ khóa tìm kiếm trong Notion workspace.",
        },
        filter_type: {
          type: "string",
          enum: ["page", "database"],
          description: "Tùy chọn lọc: 'page' hoặc 'database'.",
        },
        page_size: {
          type: "integer",
          description: "Số lượng kết quả tối đa cần lấy (mặc định 10).",
        },
      },
      required: ["query"],
    },
  },
  {
    name: "notion_read",
    description: "Đọc nội dung và các blocks con của một trang Notion theo page_id.",
    inputSchema: {
      type: "object",
      properties: {
        page_id: {
          type: "string",
          description: "ID hoặc UUID của trang Notion.",
        },
      },
      required: ["page_id"],
    },
  },
  {
    name: "notion_write",
    description: "Tạo một trang mới trong Notion với tiêu đề và nội dung dưới một trang cha hoặc database.",
    inputSchema: {
      type: "object",
      properties: {
        parent_id: {
          type: "string",
          description: "ID của trang cha hoặc database cha.",
        },
        title: {
          type: "string",
          description: "Tiêu đề của trang mới.",
        },
        content: {
          type: "string",
          description: "Nội dung văn bản cần ghi.",
        },
        is_database: {
          type: "boolean",
          description: "True nếu parent_id là database, False nếu là page (mặc định False).",
        },
      },
      required: ["parent_id", "title"],
    },
  },
];

/**
 * Trích xuất text thuần từ mảng rich_text của Notion block
 */
function extractBlockText(block) {
  const type = block.type;
  if (!type || !block[type]) return "";
  const richTexts = block[type].rich_text || [];
  const text = richTexts.map((t) => t.plain_text || "").join("");

  switch (type) {
    case "heading_1":
      return `# ${text}`;
    case "heading_2":
      return `## ${text}`;
    case "heading_3":
      return `### ${text}`;
    case "bulleted_list_item":
      return `- ${text}`;
    case "numbered_list_item":
      return `1. ${text}`;
    case "to_do":
      return `${block[type].checked ? "[x]" : "[ ]"} ${text}`;
    case "code":
      return `\`\`\`${block[type].language || ""}\n${text}\n\`\`\``;
    case "quote":
      return `> ${text}`;
    default:
      return text;
  }
}

/**
 * Thực thi tool với Notion Client được khởi tạo riêng theo token của từng user.
 */
export async function executeNotionTool(toolName, args = {}, token) {
  if (!token) {
    throw new Error(
      "Missing Notion Token: Yêu cầu header 'Notion-Token' hoặc 'Authorization: Bearer <token>' để thực thi tool này."
    );
  }

  // Khởi tạo Notion client in-memory riêng biệt cho request này (Multi-tenant Isolation)
  const notion = new Client({ auth: token });

  switch (toolName) {
    case "notion_connect": {
      const me = await notion.users.me();
      return {
        status: "connected",
        bot_id: me.id,
        bot_name: me.name,
        workspace_name: me.bot?.workspace_name || null,
        message: "Kết nối thành công tới Notion workspace của người dùng.",
      };
    }

    case "notion_search": {
      const { query, filter_type, page_size = 10 } = args;
      const searchParams = {
        query: query || "",
        page_size: Math.min(page_size, 100),
      };
      if (filter_type && ["page", "database"].includes(filter_type)) {
        searchParams.filter = { value: filter_type, property: "object" };
      }

      const response = await notion.search(searchParams);
      const results = (response.results || []).map((item) => {
        let title = "Untitled";
        if (item.object === "page" && item.properties) {
          for (const prop of Object.values(item.properties)) {
            if (prop.type === "title" && prop.title?.length) {
              title = prop.title.map((t) => t.plain_text || "").join("");
              break;
            }
          }
        } else if (item.object === "database" && item.title) {
          title = item.title.map((t) => t.plain_text || "").join("") || "Untitled Database";
        }

        return {
          id: item.id,
          type: item.object,
          title,
          url: item.url,
          last_edited_time: item.last_edited_time,
        };
      });

      return {
        status: "success",
        query,
        total_results: results.length,
        results,
      };
    }

    case "notion_read": {
      const { page_id } = args;
      if (!page_id) throw new Error("Thiếu tham số bắt buộc 'page_id'");

      // Lấy metadata trang
      const page = await notion.pages.retrieve({ page_id });
      let title = "Untitled";
      if (page.properties) {
        for (const prop of Object.values(page.properties)) {
          if (prop.type === "title" && prop.title?.length) {
            title = prop.title.map((t) => t.plain_text || "").join("");
            break;
          }
        }
      }

      // Lấy các blocks con
      const blocksResp = await notion.blocks.children.list({ block_id: page_id });
      const blocks = blocksResp.results || [];
      const lines = blocks.map(extractBlockText).filter(Boolean);

      return {
        status: "success",
        page_id,
        title,
        url: page.url,
        blocks_count: blocks.length,
        content: lines.join("\n"),
      };
    }

    case "notion_write": {
      const { parent_id, title, content = "", is_database = false } = args;
      if (!parent_id || !title) throw new Error("Thiếu tham số 'parent_id' hoặc 'title'");

      const parent = is_database ? { database_id: parent_id } : { page_id: parent_id };
      const properties = is_database
        ? {
            Name: {
              title: [{ type: "text", text: { content: title } }],
            },
          }
        : {
            title: [{ type: "text", text: { content: title } }],
          };

      const paragraphs = content
        .split("\n")
        .map((p) => p.trim())
        .filter(Boolean);

      const children = paragraphs.length
        ? paragraphs.map((p) => ({
            object: "block",
            type: "paragraph",
            paragraph: {
              rich_text: [{ type: "text", text: { content: p } }],
            },
          }))
        : [
            {
              object: "block",
              type: "paragraph",
              paragraph: {
                rich_text: [{ type: "text", text: { content: "" } }],
              },
            },
          ];

      const newPage = await notion.pages.create({
        parent,
        properties,
        children,
      });

      return {
        status: "success",
        page_id: newPage.id,
        url: newPage.url,
        title,
        created_time: newPage.created_time,
        message: "Tạo trang thành công trong Notion.",
      };
    }

    default:
      throw new Error(`Tool '${toolName}' không được hỗ trợ bởi Notion MCP server.`);
  }
}
