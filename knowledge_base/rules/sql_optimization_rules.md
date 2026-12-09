# SQL & JPA Query Optimization Rules Catalog

## Rule R-01: N+1 Query Detection (JPA / ORM)
- **Pattern:** Fetching a parent list (e.g., `SELECT o FROM OrderEntity o` or `findAll()`) and iterating over lazy `@OneToMany`/`@ManyToOne` associations (`o.getPayments()`, `p.getOrder()`, `c.getOrders()`), OR configuring `FetchType.EAGER` on collections.
- **Impact:** 1 parent query + N child queries = massive round-trip amplification and connection pool exhaustion under load.
- **Fix:** Use `JOIN FETCH` for non-paginated queries, `@EntityGraph(value = "...")` for Spring Data methods, or `@BatchSize(size = 50)` / two-step ID pagination (`SELECT o.id ...` + `WHERE o.id IN :ids`).

## Rule R-02: Missing Composite Index & Column Order
- **Pattern:** Filtering on equality + range/sort columns where no composite index matches the leftmost prefix (e.g., `WHERE status = 'FAILED' AND merchant_id = ? ORDER BY created_at DESC` when only `(merchant_id, created_at)` exists, or filtering `payments` by `provider_ref` which has no index, or `orders` by `(status, currency)` without `(status, currency, created_at)`).
- **Impact:** Index-only or fast B-tree seek degrades to bitmap heap scan or full sequential scan on multi-million-row tables.
- **Fix:** Align `WHERE` and `ORDER BY` predicates with existing composite indexes (Equality -> Sort -> Range, ESR rule), or add the missing composite index `CREATE INDEX CONCURRENTLY ...`.

## Rule R-03: Full Table Scan Triggers
- **Patterns:**
  1. `SELECT *` on wide transactional tables (`orders`, `payments`, `audit_events`) forcing heap fetches and preventing index-only scans.
  2. Leading-wildcard `LIKE '%term%'` or `ILIKE '%term%'` defeating standard B-tree indexes.
  3. Non-sargable predicates wrapping indexed columns in functions (`DATE(created_at) = '2026-01-01'`, `EXTRACT(YEAR FROM created_at) = 2026`, `LOWER(email) = ...`, `amount_minor + 100 > 5000`).
- **Fix:** Project explicit columns, replace `DATE(created_at) = '2026-01-01'` with half-open range `created_at >= '2026-01-01' AND created_at < '2026-01-02'`, and use prefix `LIKE 'term%'` or trigram GIN (`pg_trgm`) for substring search.

## Rule R-04: Unsafe Joins & Cartesian Products
- **Patterns:**
  1. `CROSS JOIN` or comma-separated `FROM orders, payments` without a join predicate (`ON o.order_id = p.order_id`).
  2. `JOIN ... ON 1=1` or missing join key causing $M \times N$ row explosion.
  3. Joining unindexed foreign keys or mismatched types (e.g. `CAST(a.entity_id AS UUID) = b.order_id`) preventing index nested-loop joins.
- **Fix:** Use explicit `INNER JOIN` / `LEFT JOIN` with equality predicates on indexed foreign keys and matching column types.

## Rule R-05: Deep OFFSET Pagination Bottleneck
- **Pattern:** `ORDER BY created_at DESC LIMIT 50 OFFSET 10000` (or high page numbers in Spring Data `Pageable`) on `orders`, `payments`, or `ledger_entries`.
- **Impact:** PostgreSQL must scan and discard all `OFFSET + LIMIT` rows ($O(N)$ degradation as page depth grows).
- **Fix:** Use keyset (cursor/seek) pagination: `WHERE (created_at, order_id) < (:last_created_at, :last_order_id) ORDER BY created_at DESC, order_id DESC LIMIT 50`.

## Rule R-06: SQL Anti-Patterns (`NOT IN`, Lock Escalation, Correlated Subqueries)
- **Patterns:**
  1. `WHERE id NOT IN (SELECT order_id FROM payments)` — returns **zero rows** if any `order_id` in the subquery is `NULL`, and often optimizes poorly. Replace with `NOT EXISTS`.
  2. `SELECT ... FOR UPDATE` without a selective indexed `WHERE` clause or `SKIP LOCKED` in worker queues, causing broad row/page lock contention.
  3. Correlated scalar subqueries inside `SELECT` list running once per outer row (`SELECT o.order_id, (SELECT COUNT(*) FROM payments p WHERE p.order_id = o.order_id) ...`). Replace with `LEFT JOIN` + `GROUP BY` or lateral/CTE aggregation.
  4. `SELECT COUNT(*) FROM ...` merely to check existence instead of `SELECT EXISTS(SELECT 1 FROM ...)` (or `LIMIT 1`).
