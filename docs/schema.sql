-- =====================================================================
-- 智慧医院 · 数据库结构（第 45 节）
-- =====================================================================
--
-- 这个文件是**自动生成的**，不要手工编辑：内容来自 `backend/app/db/models.py`
-- 的 SQLAlchemy 表定义（真源在代码里，SQL 只是它的一个快照）。
-- 改了模型之后用下面这条命令重新导出，否则它与实际建出来的表会悄悄分叉：
--
--     cd backend
--     ../.venv/Scripts/python.exe -c "from app.db.engine import render_schema_sql as r; print(r())" > ../docs/schema.sql
--
-- 什么时候需要它
-- --------------
-- 服务启动时会走 `app.db.engine.init_database()` 自动建库建表（`MYSQL_AUTO_CREATE=true`），
-- **日常开发根本不用执行这个文件**。它存在的意义有三个：
--   1. DBA 想先审一遍建表语句再放行；
--   2. 生产环境把 `MYSQL_AUTO_CREATE` 关掉，由运维执行这份脚本；
--   3. 排查问题时能一眼看到「这一版到底有哪些列」。
--
-- 与启动自动建表的两点区别
-- ------------------------
--   * 这里是裸 `CREATE TABLE`，**重复执行会因为表已存在而报错**；
--     启动时用的 `create_all(checkfirst=True)` 可以重复跑。
--     因此本脚本只适合**全新初始化**，升级已有库请用 migration。
--   * `CREATE TABLE` 不会改已存在的表。加了新列之后，老库需要手工 `ALTER TABLE`
--     （或者删库重建——开发期数据不重要时这是最省事的做法）。
--
-- 八张表：users / sessions / messages / files / symptom_records /
--         analyses / analysis_results / traces
-- 全部带 session_id 与 trace_id 便于串联（第 55、56 节）。


CREATE DATABASE IF NOT EXISTS `smart_hospital` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE `smart_hospital`;

CREATE TABLE traces (
	id VARCHAR(32) NOT NULL, 
	trace_id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32) NOT NULL, 
	seq INTEGER NOT NULL, 
	stage VARCHAR(64) NOT NULL, 
	node VARCHAR(64) NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	payload_in JSON NOT NULL, 
	payload_out JSON NOT NULL, 
	model VARCHAR(128) NOT NULL, 
	prompt_id VARCHAR(128) NOT NULL, 
	prompt_version VARCHAR(32) NOT NULL, 
	latency_ms INTEGER NOT NULL, 
	error TEXT, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);
CREATE INDEX ix_traces_trace_id ON traces (trace_id);
CREATE INDEX ix_traces_trace_seq ON traces (trace_id, seq);
CREATE INDEX ix_traces_stage ON traces (stage);
CREATE INDEX ix_traces_session_id ON traces (session_id);

CREATE TABLE users (
	id VARCHAR(32) NOT NULL, 
	token VARCHAR(64) NOT NULL, 
	nickname VARCHAR(64) NOT NULL, 
	`role` VARCHAR(32) NOT NULL, 
	created_at DATETIME NOT NULL, 
	last_seen_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);
CREATE UNIQUE INDEX ix_users_token ON users (token);

CREATE TABLE files (
	id VARCHAR(32) NOT NULL, 
	user_id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32), 
	kind VARCHAR(16) NOT NULL, 
	original_name VARCHAR(255) NOT NULL, 
	stored_path VARCHAR(512) NOT NULL, 
	mime VARCHAR(128) NOT NULL, 
	size_bytes INTEGER NOT NULL, 
	width INTEGER, 
	height INTEGER, 
	sha256 VARCHAR(64) NOT NULL, 
	parsed_text TEXT, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_files_session_id ON files (session_id);
CREATE INDEX ix_files_user_id ON files (user_id);
CREATE INDEX ix_files_sha256 ON files (sha256);

CREATE TABLE sessions (
	id VARCHAR(32) NOT NULL, 
	user_id VARCHAR(32) NOT NULL, 
	title VARCHAR(200) NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	current_stage VARCHAR(64), 
	risk_level INTEGER, 
	specialty_keys JSON NOT NULL, 
	medical_context JSON NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	ended_at DATETIME, 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_sessions_user_updated ON sessions (user_id, updated_at);
CREATE INDEX ix_sessions_user_id ON sessions (user_id);

CREATE TABLE analyses (
	id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32) NOT NULL, 
	trace_id VARCHAR(32) NOT NULL, 
	specialty VARCHAR(32) NOT NULL, 
	payload JSON NOT NULL, 
	risk_level INTEGER NOT NULL, 
	model VARCHAR(128) NOT NULL, 
	prompt_id VARCHAR(128) NOT NULL, 
	prompt_version VARCHAR(32) NOT NULL, 
	latency_ms INTEGER NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	error TEXT, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(session_id) REFERENCES sessions (id) ON DELETE CASCADE
);
CREATE INDEX ix_analyses_session_id ON analyses (session_id);
CREATE INDEX ix_analyses_specialty ON analyses (specialty);
CREATE INDEX ix_analyses_trace_id ON analyses (trace_id);

CREATE TABLE analysis_results (
	id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32) NOT NULL, 
	trace_id VARCHAR(32) NOT NULL, 
	risk_level INTEGER NOT NULL, 
	answer TEXT NOT NULL, 
	sections JSON NOT NULL, 
	fused JSON NOT NULL, 
	safety_flags JSON NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(session_id) REFERENCES sessions (id) ON DELETE CASCADE
);
CREATE INDEX ix_analysis_results_session_id ON analysis_results (session_id);
CREATE INDEX ix_analysis_results_trace_id ON analysis_results (trace_id);

CREATE TABLE messages (
	id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32) NOT NULL, 
	`role` VARCHAR(16) NOT NULL, 
	content TEXT NOT NULL, 
	attachment_ids JSON NOT NULL, 
	meta JSON NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(session_id) REFERENCES sessions (id) ON DELETE CASCADE
);
CREATE INDEX ix_messages_session_id ON messages (session_id);
CREATE INDEX ix_messages_session_created ON messages (session_id, created_at);

CREATE TABLE symptom_records (
	id VARCHAR(32) NOT NULL, 
	session_id VARCHAR(32) NOT NULL, 
	body_part VARCHAR(128) NOT NULL, 
	symptoms JSON NOT NULL, 
	duration VARCHAR(128) NOT NULL, 
	severity VARCHAR(64) NOT NULL, 
	trend VARCHAR(128) NOT NULL, 
	triggers JSON NOT NULL, 
	relievers JSON NOT NULL, 
	accompanying JSON NOT NULL, 
	raw_text TEXT NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(session_id) REFERENCES sessions (id) ON DELETE CASCADE
);
CREATE INDEX ix_symptom_records_session_id ON symptom_records (session_id);
