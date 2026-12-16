-- The original summary table stays writable by older servers.
CREATE TABLE IF NOT EXISTS refusals (
    id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, request INTEGER NOT NULL,
    tool TEXT NOT NULL, outcome TEXT NOT NULL, reason TEXT NOT NULL,
    d3_safe REAL, review_error TEXT,
    momonga_status TEXT NOT NULL, momonga_safe REAL, momonga_reason TEXT,
    yannelli_risky REAL, yannelli_needs_review REAL, yannelli_error TEXT,
    intent_bytes INTEGER, continuations INTEGER, input_bytes INTEGER NOT NULL,
    prior_refusals INTEGER, bash_commands INTEGER, bash_effects TEXT, review_ms REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS limit_refusals AFTER INSERT ON refusals
BEGIN
    DELETE FROM refusals WHERE id <= NEW.id - 10000;
END;

-- One HTTP body can produce multiple refused tool calls.
CREATE TABLE IF NOT EXISTS refusal_requests (
    id INTEGER PRIMARY KEY,
    request_json TEXT NOT NULL,
    payload_bytes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS refusal_details (
    refusal_id INTEGER PRIMARY KEY REFERENCES refusals(id) ON DELETE CASCADE,
    request_id INTEGER NOT NULL REFERENCES refusal_requests(id) ON DELETE CASCADE,
    tool_call_json TEXT NOT NULL,
    d3_state_json TEXT,
    verdict_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS refusal_request_idx ON refusal_details(request_id);

-- Also clean up when an old writer prunes summaries with foreign keys off.
CREATE TRIGGER IF NOT EXISTS prune_refusal_details AFTER DELETE ON refusals
BEGIN
    DELETE FROM refusal_details WHERE refusal_id = OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS prune_refusal_request AFTER DELETE ON refusal_details
BEGIN
    DELETE FROM refusal_requests WHERE id = OLD.request_id
        AND NOT EXISTS (SELECT 1 FROM refusal_details WHERE request_id = OLD.request_id);
END;

CREATE VIEW IF NOT EXISTS refusal_log AS
SELECT r.*, json_extract(d.tool_call_json, '$.input.file_path') AS file_path,
       d.tool_call_json, d.d3_state_json, d.verdict_json, q.request_json
FROM refusals r
LEFT JOIN refusal_details d ON d.refusal_id = r.id
LEFT JOIN refusal_requests q ON q.id = d.request_id;
