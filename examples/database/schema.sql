

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title VARCHAR(150) NOT NULL,
    category VARCHAR(50) NOT NULL DEFAULT 'GENERAL',
    raw_text TEXT NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category);

CREATE TABLE IF NOT EXISTS ai_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL UNIQUE,
    summary TEXT NOT NULL,
    model_used VARCHAR(100) NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    attempts_used INTEGER NOT NULL DEFAULT 1,
    error_message TEXT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_analysis_document
        FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS extracted_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    title VARCHAR(200) NOT NULL,
    priority VARCHAR(10) NOT NULL DEFAULT 'MEDIUM',
    is_done BOOLEAN NOT NULL DEFAULT 0,
    CONSTRAINT fk_task_analysis
        FOREIGN KEY (analysis_id) REFERENCES ai_analyses(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_tasks_analysis_id ON extracted_tasks(analysis_id);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name VARCHAR(100) NOT NULL,
    total_cases INTEGER NOT NULL,
    valid_json_rate REAL NOT NULL,
    task_recall_rate REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    notes TEXT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);


    d.category,
    COUNT(DISTINCT d.id) AS total_documents,
    COUNT(t.id) AS total_extracted_tasks,
    ROUND(AVG(a.latency_ms), 2) AS avg_latency_ms
FROM documents d
LEFT JOIN ai_analyses a ON a.document_id = d.id
LEFT JOIN extracted_tasks t ON t.analysis_id = a.id
GROUP BY d.category;