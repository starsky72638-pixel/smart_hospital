"""MySQL 异步引擎与建库建表（对应完善程序文档第 45、49 节）。

职责边界：只管「连接怎么建、库表怎么初始化」，不含任何业务查询。

为什么启动时自动建库
------------------
文档第 49 节要求「数据库配置」集中可配。本机 MySQL 已有实例但尚无
`smart_hospital` 库，若要求人工先执行 DDL，换一台机器就多一步手工操作。
这里在应用启动时自动 `CREATE DATABASE IF NOT EXISTS` + `metadata.create_all`，
同时把生成的 DDL 导出到 `docs/schema.sql` 供审阅与手工部署。

注意 `create_all` 只建**不存在的表**，不会修改已存在的表结构。
生产环境的结构变更应走迁移工具（Alembic），这是各阶段的已知边界。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings
from app.db.models import Base
from app.logging_config import get_logger

logger = get_logger(__name__)

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """返回全局异步引擎（延迟创建，进程内单例）。"""
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.sqlalchemy_database_url,
            echo=settings.mysql_echo,
            pool_size=settings.mysql_pool_size,
            max_overflow=settings.mysql_max_overflow,
            # MySQL 默认 8 小时断开空闲连接；预检 + 回收避免拿到失效连接
            pool_pre_ping=True,
            pool_recycle=settings.mysql_pool_recycle,
        )
        logger.info(
            "MySQL 引擎已创建 | %s:%s/%s | 连接池=%d(+%d)",
            settings.mysql_host,
            settings.mysql_port,
            settings.mysql_database,
            settings.mysql_pool_size,
            settings.mysql_max_overflow,
        )
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """返回全局 session 工厂。"""
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(
            bind=get_engine(),
            expire_on_commit=False,  # 提交后仍可读取 ORM 对象属性，避免异步下的隐式 IO
            autoflush=False,
        )
    return _sessionmaker


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """事务边界：正常退出提交，异常回滚。

    用法::

        async with session_scope() as session:
            session.add(obj)
    """
    factory = get_sessionmaker()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def _create_database_if_missing() -> None:
    """连到 MySQL 实例（不指定库）并建库。"""
    engine = create_async_engine(
        settings.sqlalchemy_url,
        echo=False,
        # DDL 会隐式提交，必须用 AUTOCOMMIT，否则 aiomysql 下建库不生效
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with engine.connect() as conn:
            await conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{settings.mysql_database}` "
                    f"CHARACTER SET {settings.mysql_charset} "
                    f"COLLATE {settings.mysql_charset}_0900_ai_ci"
                )
            )
        logger.info("数据库就绪 | %s", settings.mysql_database)
    finally:
        await engine.dispose()


async def init_database() -> None:
    """初始化数据库：建库（可选）+ 建表。应用启动时调用一次。"""
    if settings.mysql_auto_create:
        await _create_database_if_missing()

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info(
        "数据表就绪 | 表数=%d | %s",
        len(Base.metadata.tables),
        ", ".join(sorted(Base.metadata.tables)),
    )


async def dispose_engine() -> None:
    """应用关闭时释放连接池。"""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
        logger.info("MySQL 连接池已释放")
    _engine = None
    _sessionmaker = None


def render_schema_sql() -> str:
    """把 metadata 渲染成 CREATE TABLE 语句，供导出 docs/schema.sql。"""
    from sqlalchemy.schema import CreateIndex, CreateTable
    from sqlalchemy.dialects import mysql

    dialect = mysql.dialect()
    lines = [
        "-- 智慧医院数据库结构（由 app.db.models 自动生成，请勿手工编辑）",
        f"-- 生成来源：完善程序文档第 45 节数据层",
        "",
        f"CREATE DATABASE IF NOT EXISTS `{settings.mysql_database}` "
        f"CHARACTER SET {settings.mysql_charset} "
        f"COLLATE {settings.mysql_charset}_0900_ai_ci;",
        f"USE `{settings.mysql_database}`;",
        "",
    ]
    for table in Base.metadata.sorted_tables:
        lines.append(str(CreateTable(table).compile(dialect=dialect)).strip() + ";")
        for index in table.indexes:
            lines.append(str(CreateIndex(index).compile(dialect=dialect)).strip() + ";")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "dispose_engine",
    "get_engine",
    "get_sessionmaker",
    "init_database",
    "render_schema_sql",
    "session_scope",
]
