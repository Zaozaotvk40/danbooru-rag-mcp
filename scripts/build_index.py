"""
インデックス構築スクリプト - Build Index Script

このスクリプトは手動でインデックスを再構築するためのラッパーです。
実際のビルドロジックは danbooru_rag.builder モジュールに実装されています。

使用方法:
    python scripts/build_index.py

Note:
    通常はMCPサーバー起動時に自動でビルドされるため、
    このスクリプトを手動で実行する必要はありません。
    インデックスを再構築したい場合にのみ使用してください。
"""

import sys
from pathlib import Path

# プロジェクトルートをPythonパスに追加
# これにより、src/danbooru_rag をインポート可能にする
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from danbooru_rag.builder import build_index


if __name__ == "__main__":
    build_index()
