"""重试、退避与全链路兜底。

要点：**异常分层处置，而不是一律 except Exception 然后返回空串**。
限流要退避重试，格式错要带提示重试，向量库挂了要降级并明确标注，配置缺了要直接失败。
"""

import functools
import inspect
import logging
import time

from openai import APIConnectionError, APITimeoutError, RateLimitError

from engineeringtraining.config import LOG_DIR
from engineeringtraining.guard.exceptions import (
    AgentError,
    DataError,
    ModelError,
    ParseError,
    describe,
)

log = logging.getLogger("agent")


def setup_logging(filename: str = "agent.log") -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / filename, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)


def resilient(func=None, *, retries: int = 3, base_delay: float = 2.0, max_delay: float = 30.0):
    """限流/超时按指数退避重试；解析失败时若目标函数接受 `retry_hint` 参数则追加提示后重试。

    其他异常直接上抛——不该重试的（配置错、数据错）重试只会拖慢失败。
    """

    def deco(f):
        sig = inspect.signature(f)
        accepts_hint = "retry_hint" in sig.parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            last: Exception | None = None
            for attempt in range(1, retries + 1):
                try:
                    return f(*args, **kwargs)
                except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                    last = ModelError(f"{type(e).__name__}: {e}")
                    log.warning("模型限流/超时 %s 第 %d 次：%s", f.__name__, attempt, e)
                except ParseError as e:
                    last = e
                    log.warning("解析失败 %s 第 %d 次：%s", f.__name__, attempt, e)
                    if accepts_hint:
                        kwargs["retry_hint"] = f"上次输出不符合要求（{e}），请严格按要求的结构重新输出。"
                if attempt < retries:
                    time.sleep(min(base_delay * (2 ** (attempt - 1)), max_delay))
            raise last if last else RuntimeError("unreachable")

        return wrapper

    return deco(func) if func else deco


def guard(func):
    """把异常转成结构化结果，供接口层直接返回给教师。

    返回 (ok: bool, value, info: dict)。info 含 level / user_message / type / defect。
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return True, func(*args, **kwargs), {"level": "INFO", "user_message": ""}
        except AgentError as e:
            info = describe(e)
            log.log(logging.getLevelName(info["level"]), "%s 业务异常：%s", func.__name__, e)
            return False, None, info
        except FileNotFoundError as e:
            info = describe(DataError(str(e)))
            log.error("%s 文件缺失：%s", func.__name__, e)
            return False, None, info
        except Exception as e:  # 兜底：未知异常必须留痕，但不能把 traceback 抛给用户
            info = {"level": "CRITICAL", "user_message": "系统内部错误，请联系管理员。",
                    "type": type(e).__name__, "counts_as_defect": True}
            log.exception("%s 未捕获异常", func.__name__)
            return False, None, info

    return wrapper


def check_milvus(uri: str, collection: str) -> tuple[bool, str]:
    """连接体检。失败时给出可执行的处置建议，供部署手册和 /health 复用。"""
    try:
        from pymilvus import MilvusClient

        c = MilvusClient(uri=uri)
        names = c.list_collections()
        if collection not in names:
            return False, f"集合 {collection} 不存在，请先运行 python -m engineeringtraining.rag.ingest"
        n = c.query(collection_name=collection, filter="", output_fields=["count(*)"])[0]["count(*)"]
        return True, f"Milvus 正常，集合 {collection} 共 {n} 条向量"
    except Exception as e:
        return False, (
            f"Milvus 连接失败（{type(e).__name__}: {e}）。"
            "请在虚拟机执行 docker compose ps 确认三个容器均为 healthy，"
            "并检查 .env 的 MILVUS_URI 与防火墙端口 19530。"
        )
