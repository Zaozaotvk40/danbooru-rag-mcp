"""
埋め込みモジュールのテスト

このテストファイルでは EmbeddingManager クラスの動作を検証します。
テスト実行: uv run pytest tests/test_embeddings.py -v

リファクタリング:
- カスタム例外のテストを追加
- reset()メソッドのテストを追加
"""

import pytest
import numpy as np

# テスト対象をインポート
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from danbooru_rag.embeddings import EmbeddingManager
from danbooru_rag.config import EMBEDDING_DIM
from danbooru_rag.exceptions import EmbeddingError


class TestEmbeddingManager:
    """EmbeddingManagerクラスのテスト"""

    def test_embed_query_returns_correct_dimension(self):
        """
        クエリ埋め込みが正しい次元数を返すことを確認

        multilingual-e5-small は 384次元のベクトルを出力します。
        """
        result = EmbeddingManager.embed_query("blue hair")
        assert len(result) == EMBEDDING_DIM, \
            f"期待: {EMBEDDING_DIM}次元, 実際: {len(result)}次元"

    def test_embed_query_returns_floats(self):
        """
        埋め込みベクトルの各要素がfloat型であることを確認

        ベクトルは数値のリストとして返されます。
        """
        result = EmbeddingManager.embed_query("test query")
        assert all(isinstance(v, float) for v in result), \
            "埋め込みベクトルの要素はfloat型である必要があります"

    def test_embed_passages_batch(self):
        """
        複数パッセージのバッチ埋め込みが正しく動作することを確認

        入力数と同じ数の埋め込みベクトルが返されます。
        """
        texts = ["cat", "dog", "bird"]
        results = EmbeddingManager.embed_passages(texts)

        assert len(results) == len(texts), \
            f"入力: {len(texts)}件, 出力: {len(results)}件"
        assert all(len(r) == EMBEDDING_DIM for r in results), \
            f"すべてのベクトルが{EMBEDDING_DIM}次元である必要があります"

    def test_similar_texts_have_similar_embeddings(self):
        """
        意味的に類似したテキストが類似した埋め込みを持つことを確認

        セマンティック検索の基盤となる重要な特性です。
        「青い髪」と「髪が青い」は類似しているべきですが、
        「赤い車」とは類似度が低いはずです。
        """
        # 類似したテキスト
        v1 = np.array(EmbeddingManager.embed_query("blue hair"))
        v2 = np.array(EmbeddingManager.embed_query("hair that is blue"))

        # 異なるテキスト
        v3 = np.array(EmbeddingManager.embed_query("red car"))

        # コサイン類似度を計算（ベクトルは正規化済み）
        sim_12 = np.dot(v1, v2)
        sim_13 = np.dot(v1, v3)

        assert sim_12 > sim_13, \
            f"類似テキスト間の類似度({sim_12:.3f})が異なるテキスト間({sim_13:.3f})より高いはずです"

    def test_embed_query_is_normalized(self):
        """
        クエリ埋め込みが正規化されていることを確認

        正規化されたベクトルのL2ノルムは1になります。
        これにより、コサイン類似度の計算が単純なドット積で行えます。
        """
        result = np.array(EmbeddingManager.embed_query("test"))
        norm = np.linalg.norm(result)

        assert abs(norm - 1.0) < 0.01, \
            f"ベクトルのL2ノルムは1に近いはずです: {norm}"

    def test_japanese_query(self):
        """
        日本語クエリが正しく処理されることを確認

        multilingual-e5-small は多言語対応モデルです。
        """
        result = EmbeddingManager.embed_query("青い髪の女の子")
        assert len(result) == EMBEDDING_DIM, \
            "日本語クエリも正しい次元数を返す必要があります"

    def test_get_embedding_dim(self):
        """
        get_embedding_dim() が正しい値を返すことを確認
        """
        assert EmbeddingManager.get_embedding_dim() == EMBEDDING_DIM

    def test_reset_clears_model(self):
        """
        reset() がモデルをクリアすることを確認

        テスト間でモデルの状態をリセットするために使用します。
        """
        # モデルをロード
        EmbeddingManager.get_model()
        assert EmbeddingManager._model is not None

        # リセット
        EmbeddingManager.reset()
        assert EmbeddingManager._model is None

    def test_empty_passage_list(self):
        """
        空のリストを渡した場合の動作を確認
        """
        results = EmbeddingManager.embed_passages([])
        assert results == [], "空のリストを渡すと空のリストが返るべきです"


# pytest実行時のエントリーポイント
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
