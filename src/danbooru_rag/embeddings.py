"""
埋め込みモジュール

テキストをベクトル（数値の配列）に変換する機能を提供します。
E5モデルはクエリとドキュメントに異なるプレフィックスを使用します。
"""

import logging

from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    E5_QUERY_PREFIX,
    E5_PASSAGE_PREFIX,
)
from .exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    埋め込みモデルの管理クラス

    クラスメソッドでモデルを共有し、遅延読み込みでメモリ効率を向上。
    """

    _model: SentenceTransformer | None = None

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        """
        埋め込みモデルを取得（初回アクセス時にロード）

        Returns:
            読み込み済みの埋め込みモデル

        Raises:
            EmbeddingError: モデルのロードに失敗した場合
        """
        if cls._model is None:
            try:
                logger.info(f"埋め込みモデルをロード中: {EMBEDDING_MODEL}")
                cls._model = SentenceTransformer(EMBEDDING_MODEL)
                logger.info("埋め込みモデルのロード完了")
            except Exception as e:
                raise EmbeddingError(
                    f"埋め込みモデルのロードに失敗: {e}",
                    original_error=e
                )
        return cls._model

    @classmethod
    def _add_prefix(cls, text: str, prefix: str) -> str:
        """テキストにプレフィックスを追加"""
        return f"{prefix}{text}"

    @classmethod
    def embed_query(cls, text: str) -> list[float]:
        """
        検索クエリを埋め込みベクトルに変換

        Args:
            text: 検索クエリ

        Returns:
            384次元の埋め込みベクトル

        Raises:
            EmbeddingError: 埋め込み生成に失敗した場合
        """
        try:
            model = cls.get_model()
            prefixed_text = cls._add_prefix(text, E5_QUERY_PREFIX)
            embedding = model.encode(
                prefixed_text,
                normalize_embeddings=True
            )
            return embedding.tolist()

        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(
                f"クエリの埋め込み生成に失敗: {e}",
                original_error=e
            )

    @classmethod
    def embed_passages(cls, texts: list[str]) -> list[list[float]]:
        """
        複数のパッセージを埋め込みベクトルに変換（インデックス構築用）

        Args:
            texts: パッセージのリスト

        Returns:
            各パッセージの埋め込みベクトルのリスト

        Raises:
            EmbeddingError: 埋め込み生成に失敗した場合
        """
        try:
            model = cls.get_model()
            prefixed_texts = [
                cls._add_prefix(text, E5_PASSAGE_PREFIX)
                for text in texts
            ]
            embeddings = model.encode(
                prefixed_texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            return embeddings.tolist()

        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(
                f"パッセージの埋め込み生成に失敗: {e}",
                original_error=e
            )

    @classmethod
    def get_embedding_dim(cls) -> int:
        """埋め込みベクトルの次元数を取得"""
        return EMBEDDING_DIM

    @classmethod
    def reset(cls) -> None:
        """モデルをリセット（テスト用）"""
        cls._model = None
