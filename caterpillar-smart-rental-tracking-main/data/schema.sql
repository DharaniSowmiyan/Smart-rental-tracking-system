PRAGMA foreign_keys = ON;

DROP VIEW  IF EXISTS v_flyer_table;
DROP TABLE IF EXISTS usage_log;
DROP TABLE IF EXISTS rental;
DROP TABLE IF EXISTS equipment;
DROP TABLE IF EXISTS site;

CREATE TABLE site (
    site_id     TEXT PRIMARY KEY,
    site_name   TEXT NOT NULL
);

CREATE TABLE equipment (
    equipment_id  TEXT PRIMARY KEY,
    type          TEXT NOT NULL
                  CHECK (type IN ('Excavator','Crane','Bulldozer','Grader')),
    rate_per_day  REAL NOT NULL CHECK (rate_per_day > 0)
);

CREATE TABLE rental (
    rental_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    equipment_id          TEXT NOT NULL REFERENCES equipment(equipment_id),
    site_id               TEXT     NULL REFERENCES site(site_id),
    check_in_date         TEXT NOT NULL,
    expected_return_date  TEXT NOT NULL,
    check_out_date        TEXT     NULL,
    planted_label         TEXT     NULL,

    CHECK (date(check_in_date)        IS NOT NULL),
    CHECK (date(expected_return_date) IS NOT NULL),
    CHECK (check_out_date IS NULL OR date(check_out_date) IS NOT NULL),
    CHECK (expected_return_date >= check_in_date),
    CHECK (check_out_date IS NULL OR check_out_date >= check_in_date)
);

CREATE UNIQUE INDEX ux_rental_one_active
    ON rental(equipment_id)
    WHERE check_out_date IS NULL;

CREATE INDEX ix_rental_equipment ON rental(equipment_id);
CREATE INDEX ix_rental_checkin   ON rental(check_in_date);

CREATE TABLE usage_log (
    rental_id      INTEGER NOT NULL REFERENCES rental(rental_id),
    log_date       TEXT    NOT NULL,
    engine_hours   REAL    NOT NULL CHECK (engine_hours >= 0),
    idle_hours     REAL    NOT NULL CHECK (idle_hours   >= 0),
    fuel_used      REAL    NOT NULL CHECK (fuel_used    >= 0),
    operator_id    TEXT        NULL,
    planted_label  TEXT        NULL,

    PRIMARY KEY (rental_id, log_date),
    CHECK (date(log_date) IS NOT NULL)
);

CREATE INDEX ix_usage_date ON usage_log(log_date);

CREATE TABLE notification_outbox (
    notification_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_key        TEXT NOT NULL,
    as_of            TEXT NOT NULL,
    equipment_id     TEXT,
    site_id          TEXT,
    reason           TEXT NOT NULL,
    detail           TEXT,
    channel          TEXT NOT NULL DEFAULT 'email',
    recipient        TEXT NOT NULL,
    message          TEXT,
    sent_at          TEXT NOT NULL,
    UNIQUE(alert_key, as_of)
);

CREATE INDEX ix_outbox_as_of ON notification_outbox(as_of);

CREATE VIEW v_flyer_table AS
SELECT
    e.equipment_id                                   AS "Equipment ID",
    e.type                                           AS "Type",
    r.site_id                                        AS "Site ID",
    r.check_in_date                                  AS "Check-In Date",
    r.check_out_date                                 AS "Check-Out Date",
    ROUND(AVG(u.engine_hours), 1)                    AS "Engine Hours/Day",
    ROUND(AVG(u.idle_hours), 1)                      AS "Idle Hours/Day",
    CAST(julianday(r.check_out_date)
       - julianday(r.check_in_date) AS INTEGER)      AS "Rental Days",
    (SELECT u2.operator_id
       FROM usage_log u2
      WHERE u2.rental_id = r.rental_id
        AND u2.operator_id IS NOT NULL
      ORDER BY u2.log_date DESC
      LIMIT 1)                                       AS "Last Operator ID"
FROM rental r
JOIN equipment e ON e.equipment_id = r.equipment_id
LEFT JOIN usage_log u ON u.rental_id = r.rental_id
GROUP BY r.rental_id;