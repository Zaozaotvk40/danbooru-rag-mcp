"""
ビルダーモジュール

データベースインデックスの構築機能を提供します。
初回起動時の自動ビルドと、手動でのインデックス再構築に使用されます。
"""

import sys
import logging

from tqdm import tqdm

from .config import (
    get_tags_file_path,
    LANCEDB_PATH,
    DATA_DIR,
    MIN_FREQUENCY,
    BATCH_SIZE,
)
from .embeddings import EmbeddingManager
from .database import TagDatabase, DanbooruTag

logger = logging.getLogger(__name__)


def parse_tag_line(line: str, line_number: int) -> tuple[int, str, int] | None:
    """
    danbooru-tags.txtの1行をパース

    ファイルフォーマット: "{tag},{frequency}"
    タグ名にはカンマが含まれる可能性があるため、最後のカンマで分割します。

    Args:
        line: ファイルの1行
        line_number: 行番号（ランクとして使用、1から開始）

    Returns:
        (rank, tag, frequency) のタプル、パース失敗時はNone
    """
    try:
        line = line.strip()
        if not line:
            return None

        last_comma = line.rfind(",")
        if last_comma == -1:
            logger.warning(f"カンマが見つかりません: {line}")
            return None

        tag = line[:last_comma]
        frequency = int(line[last_comma + 1:])

        return line_number, tag, frequency

    except (ValueError, IndexError) as e:
        logger.warning(f"パースエラー: {line} - {e}")
        return None


def load_and_filter_tags() -> list[tuple[int, str, int]]:
    """
    タグファイルを読み込み、出現頻度でフィルタリング

    Returns:
        (rank, tag, frequency) のリスト
    """
    tags_file = get_tags_file_path()
    logger.info(f"タグファイルを読み込み中: {tags_file}")

    tags = []
    filtered_count = 0

    with open(tags_file, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            parsed = parse_tag_line(line, line_number)
            if parsed is None:
                continue

            rank, tag, frequency = parsed

            if frequency <= MIN_FREQUENCY:
                filtered_count += 1
                continue

            tags.append((rank, tag, frequency))

    logger.info(f"読み込み完了: {len(tags)} 件")
    logger.info(f"フィルタリング: {filtered_count} 件除外（出現頻度 <= {MIN_FREQUENCY}）")

    return tags


def build_index() -> None:
    """
    インデックスを構築

    処理手順:
    1. データディレクトリを作成
    2. タグを読み込み・フィルタリング
    3. バッチ処理で埋め込みを生成
    4. LanceDBに保存
    """
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )

    logger.info("=" * 60)
    logger.info("Danbooru Tag インデックス構築を開始")
    logger.info("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tags = load_and_filter_tags()

    if not tags:
        logger.error("タグが見つかりませんでした")
        raise RuntimeError("タグファイルの読み込みに失敗しました")

    logger.info("埋め込みベクトルを生成中...")
    all_entries: list[DanbooruTag] = []

    total_batches = (len(tags) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in tqdm(range(0, len(tags), BATCH_SIZE), desc="バッチ処理", total=total_batches):
        batch = tags[i:i + BATCH_SIZE]
        tag_names = [t[1] for t in batch]
        embeddings = EmbeddingManager.embed_passages(tag_names)

        for (rank, tag, frequency), vector in zip(batch, embeddings):
            entry = DanbooruTag(
                tag=tag,
                rank=rank,
                frequency=frequency,
                vector=vector
            )
            all_entries.append(entry)

    logger.info(f"LanceDBに保存中: {LANCEDB_PATH}")
    db = TagDatabase(str(LANCEDB_PATH))
    db.create_table(all_entries)

    TagDatabase.reset_instance()

    logger.info("=" * 60)
    logger.info("インデックス構築完了!")
    logger.info(f"  保存先: {LANCEDB_PATH}")
    logger.info(f"  タグ数: {len(all_entries)} 件")
    logger.info("=" * 60)


if __name__ == "__main__":
    build_index()
