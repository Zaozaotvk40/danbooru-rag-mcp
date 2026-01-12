"""
例外モジュール

アプリケーション固有の例外クラスを定義します。
"""


class DanbooruRAGError(Exception):
    """Danbooru RAGアプリケーションの基底例外クラス"""
    pass


class DatabaseNotInitializedError(DanbooruRAGError):
    """データベースが初期化されていない場合の例外"""

    def __init__(self, message: str | None = None):
        super().__init__(
            message or
            "データベースが初期化されていません。"
            "'python scripts/build_index.py' を実行してください。"
        )


class EmbeddingError(DanbooruRAGError):
    """埋め込み生成に失敗した場合の例外"""

    def __init__(self, message: str, original_error: Exception | None = None):
        self.original_error = original_error
        super().__init__(message)


class SearchError(DanbooruRAGError):
    """検索処理に失敗した場合の例外"""

    def __init__(self, message: str, query: str | None = None):
        self.query = query
        super().__init__(message)
