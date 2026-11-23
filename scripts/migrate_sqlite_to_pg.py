#!/usr/bin/env python3
"""Import the SQLite web tables into app_web using DATABASE_URL.

Install shared/ledger/schema.sql first. Repeated imports from the same source
preserve the UUIDs and current PostgreSQL state of previously imported rows.
"""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

from psycopg.rows import tuple_row

# Also support direct execution by path from outside the repository.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from migrate_db import integer, parse_time
from shared.ledger.db import connect
from shared.paths import DATABASE_PATH

WEB_COLUMNS = {
    "users": ("email", "password_hash", "created_at"),
    "support_tickets": ("user_email", "subject", "category", "message", "created_at", "status"),
    "saved_picks": ("user_id", "game_id", "league", "market", "selection", "odds_american",
                    "stake_cents", "notes", "created_at"),
}


def read_source(path: Path) -> dict[str, list[dict]]:
    """Read all three tables from one read-only SQLite snapshot."""
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        return {
            table: [dict(row) for row in conn.execute(
                f"SELECT id, {', '.join(columns)} FROM {table} ORDER BY id"
            )]
            for table, columns in WEB_COLUMNS.items()
        }


def migrate(conn, path: Path, *, batch_size: int = 1000, dry_run: bool = False) -> dict[str, int]:
    """Insert parents first and resolve children against persisted UUIDs on every run."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    source = read_source(path)
    source_user_ids = {row["id"] for row in source["users"]}
    for row in source["saved_picks"]:
        if row["user_id"] not in source_user_ids:
            raise ValueError(f"saved_picks[{row['id']}]: orphan user_id")
    for table, rows in source.items():
        for row in rows:
            # The legacy Flask writers stored datetime.utcnow().isoformat().
            row["created_at"] = parse_time(row["created_at"], f"{table}[{row['id']}].created_at", True)
            if table == "saved_picks":
                row["game_id"] = integer(row["game_id"], "saved_picks.game_id", nullable=True)
                row["odds_american"] = integer(row["odds_american"], "saved_picks.odds_american",
                                               nullable=True, bits=32)
                row["stake_cents"] = integer(row["stake_cents"], "saved_picks.stake_cents", nullable=True)

    inserted = {}
    user_map = {}
    with conn.transaction(force_rollback=dry_run), conn.cursor(row_factory=tuple_row) as cursor:
        for table, columns in WEB_COLUMNS.items():
            target_columns = ("id", "legacy_sqlite_id", *columns)
            placeholders = ", ".join(["%s"] * len(target_columns))
            statement = (
                f"INSERT INTO app_web.{table} ({', '.join(target_columns)}) VALUES ({placeholders}) "
                "ON CONFLICT (legacy_sqlite_id) DO NOTHING"
            )
            inserted[table] = 0
            rows = source[table]
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset:offset + batch_size]
                values = [
                    (uuid4(), row["id"], *(user_map[row[key]] if key == "user_id" else row[key]
                                            for key in columns))
                    for row in chunk
                ]
                cursor.executemany(statement, values)
                inserted[table] += cursor.rowcount
                if table == "users":
                    cursor.execute(
                        "SELECT legacy_sqlite_id, id FROM app_web.users WHERE legacy_sqlite_id = ANY(%s)",
                        ([row["id"] for row in chunk],),
                    )
                    user_map.update(cursor.fetchall())
    return inserted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, default=DATABASE_PATH)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true", help="Validate inserts, then roll back")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        with connect() as conn:
            inserted = migrate(conn, args.sqlite, batch_size=args.batch_size, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Migration failed: {exc}\n")
    except Exception as exc:
        # Driver diagnostics can contain connection details or row values.
        parser.exit(1, f"Migration failed ({type(exc).__name__}).\n")
    print("Validated and rolled back" if args.dry_run else "Migration committed")
    for table, count in inserted.items():
        print(f"{table}: {count} new rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
