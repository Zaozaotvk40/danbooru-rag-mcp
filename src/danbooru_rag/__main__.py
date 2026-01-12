"""
モジュール実行エントリーポイント

python -m danbooru_rag で実行された場合に呼び出されます。
"""

from .server import main

if __name__ == "__main__":
    main()
