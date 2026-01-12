"""
検索機能の統合テスト

このテストファイルではデータベース検索機能の動作を検証します。
一時的なデータベースを作成してテストを行います。

テスト実行: uv run pytest tests/test_search.py -v

リファクタリング:
- カスタム例外のテストを追加
- distance_to_similarity関数のテストを追加
- シングルトンのリセットテストを追加
"""

import pytest
import tempfile
from pathlib import Path

# テスト対象をインポート
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from danbooru_rag.database import (
    TagDatabase,
    DanbooruTag,
    SearchResult,
    distance_to_similarity,
)
from danbooru_rag.embeddings import EmbeddingManager
from danbooru_rag.exceptions import DatabaseNotInitializedError


@pytest.fixture
def temp_db():
    """
    テスト用の一時データベースを作成するフィクスチャ

    テストごとに新しいデータベースが作成され、
    テスト終了後に自動的に削除されます。

    サンプルデータ:
    - blue hair: 青い髪（頻度: 398642）
    - 1girl: 女の子1人（頻度: 4114588）
    - red eyes: 赤い目（頻度: 874986）
    - cat ears: 猫耳（頻度: 234567）
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TagDatabase(tmpdir)

        # サンプルタグデータ
        sample_tags = [
            ("blue hair", 56, 398642),
            ("1girl", 1, 4114588),
            ("red eyes", 24, 874986),
            ("cat ears", 89, 234567),
            ("smile", 9, 1847264),
        ]

        # 埋め込みを生成
        tag_names = [t[0] for t in sample_tags]
        embeddings = EmbeddingManager.embed_passages(tag_names)

        # DanbooruTagエントリを作成
        entries = [
            DanbooruTag(
                tag=name,
                rank=rank,
                frequency=freq,
                vector=vec
            )
            for (name, rank, freq), vec in zip(sample_tags, embeddings)
        ]

        # テーブルを作成
        db.create_table(entries)

        yield db


class TestDistanceToSimilarity:
    """distance_to_similarity関数のテスト"""

    def test_zero_distance_gives_one(self):
        """距離0は類似度1を返す"""
        assert distance_to_similarity(0.0) == 1.0

    def test_distance_two_gives_zero(self):
        """距離2は類似度0を返す（正規化ベクトルの最大距離）"""
        assert distance_to_similarity(2.0) == 0.0

    def test_clipping_negative(self):
        """負の値は0にクリップされる"""
        assert distance_to_similarity(3.0) == 0.0

    def test_clipping_over_one(self):
        """1を超える値は1にクリップされる"""
        assert distance_to_similarity(-1.0) == 1.0

    def test_middle_value(self):
        """中間値のテスト"""
        # distance=1.0 → similarity=0.5
        assert distance_to_similarity(1.0) == 0.5


class TestTagDatabase:
    """TagDatabaseクラスのテスト"""

    def test_table_exists(self, temp_db):
        """
        テーブルの存在確認が正しく動作することを確認
        """
        assert temp_db.table_exists(), \
            "テーブル作成後はtable_exists()がTrueを返すはずです"

    def test_search_returns_results(self, temp_db):
        """
        検索が結果を返すことを確認
        """
        query_vec = EmbeddingManager.embed_query("blue hair")
        results = temp_db.search(query_vec, top_k=3)

        assert len(results) > 0, \
            "検索結果が0件であってはなりません"

    def test_search_finds_relevant_tags(self, temp_db):
        """
        検索が関連性の高いタグを見つけることを確認

        「blue hair」で検索すると、blue hairタグが上位に来るはずです。
        """
        query_vec = EmbeddingManager.embed_query("blue hair")
        results = temp_db.search(query_vec, top_k=5)

        # blue hairが結果に含まれることを確認
        tags = [r.tag for r in results]
        assert "blue hair" in tags, \
            f"'blue hair'が検索結果に含まれるはずです。実際の結果: {tags}"

    def test_search_respects_top_k(self, temp_db):
        """
        top_kパラメータが正しく機能することを確認
        """
        query_vec = EmbeddingManager.embed_query("anime character")

        results_2 = temp_db.search(query_vec, top_k=2)
        results_5 = temp_db.search(query_vec, top_k=5)

        assert len(results_2) == 2, f"top_k=2で{len(results_2)}件返されました"
        assert len(results_5) == 5, f"top_k=5で{len(results_5)}件返されました"

    def test_results_have_required_fields(self, temp_db):
        """
        検索結果が必要なフィールドを持つことを確認
        """
        query_vec = EmbeddingManager.embed_query("cat")
        results = temp_db.search(query_vec, top_k=1)

        assert len(results) > 0, "検索結果が必要です"

        result = results[0]
        assert isinstance(result, SearchResult), \
            "結果はSearchResultインスタンスである必要があります"
        assert hasattr(result, "tag"), "tagフィールドが必要です"
        assert hasattr(result, "rank"), "rankフィールドが必要です"
        assert hasattr(result, "frequency"), "frequencyフィールドが必要です"
        assert hasattr(result, "score"), "scoreフィールドが必要です"

    def test_results_sorted_by_similarity(self, temp_db):
        """
        検索結果が類似度の降順でソートされていることを確認
        """
        query_vec = EmbeddingManager.embed_query("anime girl")
        results = temp_db.search(query_vec, top_k=5)

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True), \
            "結果は類似度の降順でソートされるべきです"

    def test_similarity_score_range(self, temp_db):
        """
        類似度スコアが0-1の範囲内であることを確認
        """
        query_vec = EmbeddingManager.embed_query("test query")
        results = temp_db.search(query_vec, top_k=5)

        for result in results:
            assert 0 <= result.score <= 1, \
                f"類似度スコアは0-1の範囲内である必要があります: {result.score}"

    def test_database_not_initialized_error(self):
        """
        初期化されていないデータベースにアクセスするとエラーが発生することを確認
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db = TagDatabase(tmpdir)
            # テーブルを作成せずにアクセス

            with pytest.raises(DatabaseNotInitializedError):
                _ = db.table

    def test_singleton_instance(self):
        """
        シングルトンインスタンスが正しく動作することを確認
        """
        # リセット
        TagDatabase.reset_instance()

        # 最初のインスタンス取得
        instance1 = TagDatabase.get_instance()
        instance2 = TagDatabase.get_instance()

        assert instance1 is instance2, \
            "get_instance()は常に同じインスタンスを返すべきです"

        # クリーンアップ
        TagDatabase.reset_instance()


class TestDanbooruTagModel:
    """DanbooruTagモデルのテスト"""

    def test_create_valid_tag(self):
        """
        有効なタグデータでDanbooruTagが作成できることを確認
        """
        tag = DanbooruTag(
            tag="test_tag",
            rank=1,
            frequency=1000,
            vector=[0.1] * 384
        )

        assert tag.tag == "test_tag"
        assert tag.rank == 1
        assert tag.frequency == 1000
        assert len(tag.vector) == 384


class TestSearchResult:
    """SearchResultモデルのテスト"""

    def test_create_search_result(self):
        """
        SearchResultが正しく作成できることを確認
        """
        result = SearchResult(
            tag="blue hair",
            rank=56,
            frequency=398642,
            score=0.8923
        )

        assert result.tag == "blue hair"
        assert result.rank == 56
        assert result.frequency == 398642
        assert result.score == 0.8923

    def test_search_result_json(self):
        """
        SearchResultがJSON化できることを確認
        """
        result = SearchResult(
            tag="test",
            rank=1,
            frequency=100,
            score=0.5
        )

        json_str = result.model_dump_json()
        assert "test" in json_str
        assert "0.5" in json_str


# pytest実行時のエントリーポイント
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
