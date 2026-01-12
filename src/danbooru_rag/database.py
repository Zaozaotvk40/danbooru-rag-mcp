"""
データベースモジュール

LanceDBを使用したベクトルデータベースの操作を担当します。
タグデータの保存と類似度検索を行います。
"""

import logging

import lancedb
from pydantic import BaseModel, ConfigDict

from .config import TABLE_NAME, LANCEDB_PATH
from .exceptions import DatabaseNotInitializedError, SearchError

logger = logging.getLogger(__name__)


class DanbooruTag(BaseModel):
    """
    Danbooruタグのデータモデル

    Attributes:
        tag: タグ名（例: "blue hair", "1girl"）
        rank: 人気順位（1が最も人気）
        frequency: Danbooruでの出現回数
        vector: 埋め込みベクトル（384次元）
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tag: str
    rank: int
    frequency: int
    vector: list[float]


class SearchResult(BaseModel):
    """
    検索結果のデータモデル

    Attributes:
        tag: タグ名
        rank: 人気順位
        frequency: 出現回数
        score: 類似度スコア（0-1、1が最も類似）
    """
    tag: str
    rank: int
    frequency: int
    score: float


def distance_to_similarity(distance: float) -> float:
    """
    L2距離を類似度スコアに変換

    正規化済みベクトルの場合:
    コサイン類似度 = 1 - L2距離 / 2

    Args:
        distance: L2距離（0以上）

    Returns:
        類似度スコア（0-1、1が最も類似）
    """
    similarity = 1 - distance / 2
    return max(0.0, min(1.0, similarity))


class TagDatabase:
    """
    タグデータベースの管理クラス

    LanceDBへの接続とCRUD操作を担当します。
    """

    _instance: "TagDatabase | None" = None

    def __init__(self, db_path: str):
        """
        データベースに接続

        Args:
            db_path: LanceDBのデータディレクトリパス
        """
        logger.info(f"LanceDBに接続: {db_path}")
        self._db_path = db_path
        self.db = lancedb.connect(db_path)
        self._table = None

    @classmethod
    def get_instance(cls) -> "TagDatabase":
        """シングルトンインスタンスを取得"""
        if cls._instance is None:
            cls._instance = cls(str(LANCEDB_PATH))
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """シングルトンインスタンスをリセット（テスト用）"""
        cls._instance = None

    @property
    def table(self):
        """タグテーブルを取得（遅延読み込み）"""
        if self._table is None:
            if not self.table_exists():
                raise DatabaseNotInitializedError()
            self._table = self.db.open_table(TABLE_NAME)
        return self._table

    def table_exists(self) -> bool:
        """タグテーブルが存在するか確認"""
        return TABLE_NAME in self.db.table_names()

    def create_table(self, tags: list[DanbooruTag]) -> None:
        """
        タグテーブルを作成

        Args:
            tags: 保存するタグデータのリスト
        """
        logger.info(f"テーブル '{TABLE_NAME}' を作成中（{len(tags)} 件）")

        data = [tag.model_dump() for tag in tags]

        self._table = self.db.create_table(
            TABLE_NAME,
            data=data,
            mode="overwrite"
        )

        logger.info("テーブル作成完了")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10
    ) -> list[SearchResult]:
        """
        ベクトル類似度検索を実行

        Args:
            query_vector: 検索クエリの埋め込みベクトル（384次元）
            top_k: 返す結果の数

        Returns:
            類似度の高い順にソートされた検索結果

        Raises:
            DatabaseNotInitializedError: データベースが初期化されていない場合
            SearchError: 検索に失敗した場合
        """
        logger.debug(f"検索実行: top_k={top_k}")

        try:
            results = (
                self.table
                .search(query_vector)
                .limit(top_k)
                .to_list()
            )

            search_results = [
                SearchResult(
                    tag=r["tag"],
                    rank=r["rank"],
                    frequency=r["frequency"],
                    score=round(
                        distance_to_similarity(r.get("_distance", 0)),
                        4
                    )
                )
                for r in results
            ]

            logger.debug(f"検索完了: {len(search_results)} 件")
            return search_results

        except DatabaseNotInitializedError:
            raise
        except Exception as e:
            raise SearchError(f"検索に失敗しました: {e}")
