from sqlalchemy import BigInteger, Column, Integer, MetaData, REAL, SmallInteger, String, Table, Text, Uuid

metadata = MetaData(schema="gopan_core")


chat_session = Table(
    "chat_session",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", String),
    Column("title", String),
    Column("status", SmallInteger),
    Column("created_at", BigInteger),
    Column("updated_at", BigInteger),
)

chat_message = Table(
    "chat_message",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", String),
    Column("session_id", Uuid),
    Column("role_type", String),
    Column("content", Text),
    Column("summary_id", Uuid),
    Column("token_count", Integer),
    Column("model", String),
    Column("created_at", BigInteger),
)

chat_summary = Table(
    "chat_summary",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", String),
    Column("session_id", Uuid),
    Column("content", Text),
    Column("status", SmallInteger),
    Column("original_tokens", Integer),
    Column("summary_tokens", Integer),
    Column("created_at", BigInteger),
    Column("updated_at", BigInteger),
)

user_memory = Table(
    "user_memory",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", String),
    Column("content", Text),
    Column("category", String),
    Column("confidence", REAL),
    Column("importance", REAL),
    Column("status", SmallInteger),
    Column("vector_status", SmallInteger),
    Column("created_at", BigInteger),
    Column("updated_at", BigInteger),
    Column("last_confirmed_at", BigInteger),
)
