"""
MCPサーバーモジュール

Model Context Protocol (MCP) サーバーの本体です。
LLMクライアント（Claude等）がsemantic_searchツールを使用してDanbooruタグを検索できます。
"""

import logging
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from pydantic import BaseModel, Field

from .config import DEFAULT_TOP_K, MAX_TOP_K
from .embeddings import EmbeddingManager
from .database import TagDatabase, SearchResult
from .exceptions import DanbooruRAGError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

server = Server("danbooru-rag")


class SemanticSearchInput(BaseModel):
    """semantic_searchツールの入力スキーマ"""
    query: str = Field(
        description="検索したい内容を自然言語で記述。例: '青い髪の女の子', 'fantasy landscape'"
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description=f"返す結果の数（1-{MAX_TOP_K}、デフォルト: {DEFAULT_TOP_K}）"
    )


class SemanticSearchOutput(BaseModel):
    """semantic_searchツールの出力スキーマ"""
    query: str = Field(description="元の検索クエリ")
    results: list[SearchResult] = Field(description="マッチしたタグのリスト")
    total_found: int = Field(description="返された結果の数")


SEMANTIC_SEARCH_DESCRIPTION = """
Danbooruタグをセマンティック検索します。

自然言語のクエリから、関連するDanbooruタグを見つけます。
SDXLアニメモデルのプロンプト作成に役立ちます。

検索はキーワードマッチではなくセマンティック（意味的）検索です。
例えば「青い髪」で検索すると、"blue hair" だけでなく
"colored hair" や "hair color" なども見つかります。

使用例:
- "青い髪の女の子" → blue hair, 1girl, colored hair など
- "夕焼けの風景" → sunset, scenery, sky, landscape など
- "猫耳のキャラクター" → cat ears, animal ears, kemonomimi など
""".strip()


def get_tools() -> list[Tool]:
    """利用可能なツールのリストを返す"""
    return [
        Tool(
            name="semantic_search",
            description=SEMANTIC_SEARCH_DESCRIPTION,
            inputSchema=SemanticSearchInput.model_json_schema()
        )
    ]


async def handle_semantic_search(arguments: dict[str, Any]) -> SemanticSearchOutput:
    """
    semantic_searchツールの実装

    Args:
        arguments: ツール呼び出しの引数（query, top_k）

    Returns:
        検索結果
    """
    input_data = SemanticSearchInput(**arguments)
    logger.info(f"検索クエリ: {input_data.query} (top_k={input_data.top_k})")

    db = TagDatabase.get_instance()

    if not db.table_exists():
        from .exceptions import DatabaseNotInitializedError
        raise DatabaseNotInitializedError()

    query_vector = EmbeddingManager.embed_query(input_data.query)
    results = db.search(query_vector, input_data.top_k)

    logger.info(f"検索完了: {len(results)} 件")

    return SemanticSearchOutput(
        query=input_data.query,
        results=results,
        total_found=len(results)
    )


@server.list_tools()
async def list_tools() -> list[Tool]:
    """利用可能なツール一覧を返す"""
    return get_tools()


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """
    ツール呼び出しを処理する

    Args:
        name: ツール名
        arguments: ツールの引数

    Returns:
        結果をJSON文字列として返す
    """
    logger.info(f"ツール呼び出し: {name}")

    try:
        if name == "semantic_search":
            result = await handle_semantic_search(arguments)
            return [TextContent(type="text", text=result.model_dump_json(indent=2))]
        else:
            raise ValueError(f"未知のツール: {name}")

    except DanbooruRAGError as e:
        logger.error(f"処理エラー: {e}")
        raise
    except Exception as e:
        logger.error(f"予期しないエラー: {e}", exc_info=True)
        raise


async def run_server():
    """MCPサーバーを起動"""
    logger.info("Danbooru RAG MCPサーバーを起動中...")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


def ensure_database_initialized():
    """データベースが初期化されていることを確認（初回起動時は自動構築）"""
    db = TagDatabase.get_instance()

    if not db.table_exists():
        logger.info("データベースが見つかりません。初回起動のため自動構築を開始します...")
        from .builder import build_index
        build_index()
        logger.info("データベースの自動構築が完了しました。")


def main():
    """エントリーポイント"""
    import asyncio

    ensure_database_initialized()
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
