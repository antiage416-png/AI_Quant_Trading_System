# 출처: lumina-invest app/lib/financial_tools.py @ 3459717 (화이트리스트 조건 + limit 상한 패턴)
# 변경: SQLite·값 바인딩, 만기별 금리, 수집 시각, 본문은 JSON 행(LLM 이 읽을 글로 합치지 않음).
"""상품 조회. 펀드는 data/products.db, 예·적금은 메모리 DB(":memory:")에만 담는다."""

from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_LIMIT = 20
KINDS = {"deposit": "정기예금", "saving": "적금"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    kind TEXT NOT NULL, group_no TEXT NOT NULL, company_no TEXT NOT NULL, code TEXT NOT NULL, company TEXT NOT NULL,
    name TEXT NOT NULL, join_way TEXT NOT NULL, special TEXT NOT NULL, member TEXT NOT NULL, max_limit INTEGER,
    month TEXT NOT NULL, collected_at TEXT NOT NULL, PRIMARY KEY (kind, company_no, code)
);
CREATE TABLE IF NOT EXISTS rates (
    kind TEXT NOT NULL, company_no TEXT NOT NULL, code TEXT NOT NULL, rate_type TEXT NOT NULL, save_type TEXT NOT NULL,
    months INTEGER NOT NULL, rate REAL, rate_max REAL, PRIMARY KEY (kind, company_no, code, rate_type, save_type, months),
    FOREIGN KEY (kind, company_no, code) REFERENCES products (kind, company_no, code) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS funds (
    code TEXT PRIMARY KEY, name TEXT NOT NULL, company TEXT NOT NULL, type TEXT NOT NULL, risk_grade INTEGER,
    return_1y REAL, fee REAL, asof TEXT NOT NULL, collected_at TEXT NOT NULL
);
"""


class ProductStore:
    def __init__(self, path: Path | str, *, readonly: bool = False):
        path = Path(path)
        if str(path) == ":memory:":
            self.conn = sqlite3.connect(":memory:")
            self.conn.executescript(SCHEMA)
        elif readonly:
            self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(path)
            self.conn.executescript(SCHEMA)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        self.conn.close()

    def replace_products(self, kind: str, group: str, products: list[dict], rates: list[dict], at: str) -> int:
        """한 종류·권역을 통째로 바꾼다. 파일 DB 에는 쓰지 않는다(약관이 저장을 금지)."""
        if self.conn.execute("PRAGMA database_list").fetchone()["file"]:
            raise ValueError("예·적금 자료는 파일에 저장하지 않습니다")
        with self.conn:
            self.conn.execute("DELETE FROM products WHERE kind = ? AND group_no = ?", (kind, group))
            self.conn.executemany(
                "INSERT OR REPLACE INTO products VALUES (:kind, :group_no, :company_no, :code, :company, :name, :join_way,"
                " :special, :member, :max_limit, :month, :collected_at)",
                [p | {"kind": kind, "group_no": group, "collected_at": at} for p in products],
            )
            self.conn.executemany(
                "INSERT OR REPLACE INTO rates VALUES (:kind, :company_no, :code, :rate_type, :save_type, :months, :rate, :rate_max)",
                [r | {"kind": kind} for r in rates],
            )
        return len(products)

    def replace_funds(self, rows: list[dict], at: str) -> int:
        with self.conn:
            self.conn.execute("DELETE FROM funds")
            self.conn.executemany(
                "INSERT OR REPLACE INTO funds VALUES (:code, :name, :company, :type, :risk_grade, :return_1y, :fee, :asof, :collected_at)",
                [r | {"collected_at": at} for r in rows],
            )
        return len(rows)

    def _search(self, sql: str, where: dict[str, object], order: str, limit: int) -> tuple[int, list[dict]]:
        """where = {조건식: 값}. 조건식은 코드에 적힌 것뿐이고 값은 모두 바인딩한다."""
        used = {k: v for k, v in where.items() if v is not None}
        sql += " WHERE " + (" AND ".join(used) or "1")
        args = list(used.values())
        total = self.conn.execute(f"SELECT COUNT(*) FROM ({sql})", args).fetchone()[0]
        rows = self.conn.execute(f"{sql} ORDER BY {order} LIMIT ?", (*args, min(limit, MAX_LIMIT)))
        return total, [dict(r) for r in rows]

    def search_products(self, kind, months=None, min_rate=None, company=None, keyword=None, sort="base", limit=5):
        order = {"base": "r.rate DESC, r.rate_max DESC", "max": "r.rate_max DESC, r.rate DESC"}[sort]
        return self._search(
            "SELECT p.company, p.name, r.months, r.rate, r.rate_max, r.rate_type, r.save_type, p.join_way, p.special,"
            " p.member, p.max_limit, p.month, p.collected_at FROM products p JOIN rates r USING (kind, company_no, code)",
            {
                "p.kind = ?": kind,
                "r.months = ?": months,
                "r.rate >= ?": min_rate,
                "instr(p.company, ?) > 0": company,
                "instr(p.name || ' ' || p.special, ?) > 0": keyword,
            },
            f"{order}, p.company, p.name, r.months",
            limit,
        )

    def search_funds(self, type=None, max_risk_grade=None, min_return_1y=None, keyword=None, limit=5):
        """위험등급은 1이 가장 위험하고 6이 가장 안전하다 → '이 등급보다 위험하지 않은 것' = 등급 숫자가 같거나 큰 것."""
        return self._search(
            "SELECT * FROM funds",
            {
                "instr(type, ?) > 0": type,
                "risk_grade >= ?": max_risk_grade,
                "return_1y >= ?": min_return_1y,
                "instr(name || ' ' || company, ?) > 0": keyword,
            },
            "return_1y DESC, name",
            limit,
        )
