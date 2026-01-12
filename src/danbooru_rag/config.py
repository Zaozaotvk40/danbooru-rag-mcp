"""
設定モジュール

MCPサーバーの動作を制御する設定定数を定義します。
"""

from pathlib import Path
import importlib.resources
from platformdirs import user_data_dir

# パス設定
PROJECT_ROOT = Path(__file__).parent.parent.parent

# ユーザーデータディレクトリ（クロスプラットフォーム対応）
# Windows: C:\Users\<user>\AppData\Local\danbooru-rag
# macOS: ~/Library/Application Support/danbooru-rag
# Linux: ~/.local/share/danbooru-rag
USER_DATA_DIR = Path(user_data_dir("danbooru-rag", appauthor=False, ensure_exists=True))


def get_tags_file_path() -> Path:
    """
    タグファイルのパスを取得

    優先順位:
    1. プロジェクトルートのファイル（開発時）
    2. パッケージ内のファイル（uvx実行時）

    Returns:
        タグファイルのパス
    """
    dev_path = PROJECT_ROOT / "danbooru-tags.txt"
    if dev_path.exists():
        return dev_path

    package_file = importlib.resources.files("danbooru_rag").joinpath("danbooru-tags.txt")
    return Path(str(package_file))


# 後方互換性のため維持
TAGS_FILE = PROJECT_ROOT / "danbooru-tags.txt"

# LanceDB設定
DATA_DIR = USER_DATA_DIR
LANCEDB_PATH = USER_DATA_DIR / "lancedb"
TABLE_NAME = "danbooru_tags"

# 埋め込みモデル設定
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
MAX_SEQ_LENGTH = 512

# E5モデル用プレフィックス
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "

# 検索設定
DEFAULT_TOP_K = 10
MAX_TOP_K = 100

# フィルタリング設定（出現頻度がこれ以下のタグは除外）
MIN_FREQUENCY = 100

# バッチ処理設定
BATCH_SIZE = 1000
