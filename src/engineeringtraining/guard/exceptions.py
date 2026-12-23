"""全链路异常分层。

分层的目的不是把 traceback 打印得更漂亮，而是让调用方能区分
"该重试"（限流、超时）、"该降级"（向量库不可用）、"该直接拒答"（检索为空）
和"该报错停止"（配置缺失）四类处置方式。
"""


class AgentError(Exception):
    """所有业务异常的基类。"""

    user_message = "系统暂时不可用，请稍后重试。"
    retryable = False


class ConfigError(AgentError):
    """缺密钥、缺环境变量——重试没有意义，必须改配置。"""

    user_message = "服务配置不完整，请检查 .env。"


class DataError(AgentError):
    """文档不存在、格式不支持、编码失败、扫描件提取不到文本。"""

    user_message = "资料读取失败，请确认文件存在且为支持的格式（md/txt/pdf/docx）。"


class RetrievalError(AgentError):
    """Milvus 连不上、集合不存在、集合未 load。可降级为拒答。"""

    user_message = "知识库暂不可用，无法检索教材。"


class EmptyRetrieval(AgentError):
    """检索命中 0 条。这是**正常的**业务分支，不是故障：正确动作是拒答而不是硬编。"""

    user_message = "教材中未涉及该内容。"


class ModelError(AgentError):
    """API 限流、超时、余额不足。可重试（退避）。"""

    user_message = "大模型服务繁忙，正在重试。"
    retryable = True


class ParseError(AgentError):
    """JSON 不合法、Markdown 结构缺段。可重试（追加约束）。"""

    user_message = "生成内容格式不符合要求。"
    retryable = True


class ExportError(AgentError):
    """Word 导出失败。不应丢弃已生成的 Markdown。"""

    user_message = "文档导出失败，Markdown 原文仍已保存。"


# 面向运维的映射：日志级别 + 是否计入缺陷
SEVERITY = {
    ConfigError: ("CRITICAL", True),
    DataError: ("ERROR", True),
    RetrievalError: ("ERROR", True),
    EmptyRetrieval: ("INFO", False),
    ModelError: ("WARNING", False),
    ParseError: ("WARNING", True),
    ExportError: ("ERROR", True),
}


def describe(exc: BaseException) -> dict:
    level, counts = SEVERITY.get(type(exc), ("ERROR", True))
    msg = getattr(exc, "user_message", None) or "系统内部错误。"
    return {"level": level, "counts_as_defect": counts, "user_message": msg, "type": type(exc).__name__}
