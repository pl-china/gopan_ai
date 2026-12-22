from pydantic import UUID7, BaseModel


class ChatSession(BaseModel):
    id: UUID7
    user_id: str
    title: str | None = None  # None 表示尚未生成会话标题
    status: int = 0  # 会话状态：0 正常，1 已归档，2 已逻辑删除
    created_at: int
    updated_at: int


class ChatMessage(BaseModel):
    id: UUID7
    user_id: str
    session_id: UUID7
    role: str  # user 用户，assistant 助手，system 系统，tool 工具调用结果
    content: str
    summary_id: UUID7 | None = None  # None 表示未压缩，非空值为压缩后的摘要 ID
    token_count: int = 0  # 消息正文的 Token 数，0 表示尚未统计或无内容
    model: str | None = None  # 生成消息的模型名称，非模型生成的消息填 None
    created_at: int


class ChatSummary(BaseModel):
    id: UUID7
    user_id: str
    session_id: UUID7
    content: str
    status: int = 0  # 向量写入状态：0 待写入或写入失败，1 已成功写入 Milvus
    original_tokens: int = 0  # 压缩前原始消息的 Token 总数，0 表示尚未统计或无内容
    summary_tokens: int = 0  # 压缩后摘要正文的 Token 数，0 表示尚未统计或无内容
    created_at: int
    updated_at: int
