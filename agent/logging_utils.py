"""
agent/logging_utils.py — 统一日志与进度条辅助。

- 简洁专业的日志格式（无 emoji，无花哨边框）
- 进度条与日志并存
- 分级日志格式优化
- 外部库噪音静默
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional

# ============================================================
# 彩色输出支持（跨平台）
# ============================================================

class Colors:
    """ANSI 颜色代码，自动检测终端支持"""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"

    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"

    @classmethod
    def supports_color(cls) -> bool:
        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.GetStdHandle(-11)
                mode = ctypes.c_ulong()
                kernel32.GetConsoleMode(handle, ctypes.byref(mode))
                return True
            except Exception:
                return False
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    @classmethod
    def enabled(cls) -> bool:
        if not hasattr(cls, "_enabled"):
            cls._enabled = cls.supports_color() and os.getenv("NO_COLOR", "").lower() != "true"
        return cls._enabled

    @classmethod
    def colorize(cls, text: str, color: str, bold: bool = False) -> str:
        if not cls.enabled():
            return text
        prefix = cls.BOLD if bold else ""
        return f"{prefix}{color}{text}{cls.RESET}"


# ============================================================
# 自定义日志格式化器
# ============================================================

class ColoredFormatter(logging.Formatter):
    """简洁彩色日志格式化器"""

    LEVEL_COLORS = {
        logging.DEBUG: Colors.BRIGHT_BLACK,
        logging.INFO: Colors.WHITE,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.CRITICAL: Colors.BG_RED + Colors.BRIGHT_WHITE,
    }

    LEVEL_SHORTHAND = {
        logging.DEBUG: "DBG",
        logging.INFO: "INF",
        logging.WARNING: "WRN",
        logging.ERROR: "ERR",
        logging.CRITICAL: "CRT",
    }

    def __init__(self, verbose: bool = False):
        super().__init__()
        self.verbose = verbose
        self.time_format = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created).strftime(self.time_format)
        level_shorthand = self.LEVEL_SHORTHAND.get(record.levelno, "???")
        name = record.name
        message = record.getMessage()

        # 缩短模块名
        if name.startswith("agent."):
            name = name[6:]
        if len(name) > 28:
            name = name[:25] + ".."

        level_color = self.LEVEL_COLORS.get(record.levelno, Colors.WHITE)

        if Colors.enabled():
            time_str = Colors.colorize(timestamp, Colors.BRIGHT_BLACK)
            level_str = Colors.colorize(f"{level_shorthand}", level_color, bold=True)
            name_str = Colors.colorize(f"{name:>28}", Colors.BRIGHT_BLUE)

            # 错误/警告消息加色
            if record.levelno >= logging.ERROR:
                msg_color = Colors.RED
            elif record.levelno >= logging.WARNING:
                msg_color = Colors.YELLOW
            else:
                msg_color = Colors.WHITE
            msg_str = Colors.colorize(message, msg_color)

            return f"{time_str} {level_str} {name_str}  {msg_str}"
        else:
            return f"{timestamp} {level_shorthand} [{name}] {message}"


# ============================================================
# 日志配置
# ============================================================

SILENCED_LIBS = [
    "openai",
    "openai._base_client",
    "httpcore",
    "httpx",
    "httpx2",
    "httpx3",
    "urllib3",
    "urllib3.connectionpool",
    "requests",
    "asyncio",
    "neo4j",
    "neo4j.bolt",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_community",
    "faiss",
    "tavily",
    "bio",
    "eutils",
    "pubmed",
    "urllib3.util",
    "urllib3.retry",
]

MODULE_LEVELS = {
    "agent.orchestrator": logging.INFO,
    "agent.base_agent": logging.INFO,
    "agent.core": logging.INFO,
    "agent.core.normalization": logging.INFO,
    "agent.core.chunking": logging.INFO,
    "agent.core.extraction": logging.INFO,
    "agent.core.relations": logging.INFO,
    "agent.core.schema": logging.INFO,
    "agent.core.evaluation": logging.INFO,
    "agent.core.dedup": logging.INFO,
    "agent.core.resolution": logging.INFO,
    "Pipeline": logging.INFO,
}


def silence_noisy_libs() -> None:
    for lib in SILENCED_LIBS:
        logging.getLogger(lib).setLevel(logging.WARNING)


def enable_utf8_console() -> None:
    """让控制台输出容忍任意 Unicode，并且**逐行刷新**。

    Windows 默认代码页是 GBK，打印 ``⚠``/``✓``/``→`` 这类字符会抛
    ``UnicodeEncodeError`` 直接中断脚本（Linux 集群上不会，本地会）。
    统一改成 UTF-8 + ``errors="replace"``，宁可显示成 ``?`` 也不要崩。

    ``line_buffering=True`` 同样重要：消融是 ``nohup ... > P3.log 2>&1`` 跑的，
    stdout 重定向到文件后 Python 默认**块缓冲**（8KB 才落盘），于是日志严重滞后。
    实测过一次：``P3.log`` 的 mtime 是 09:16，里面最后一行却盖着 09:43 的时间戳 ——
    ``~/check.sh`` 读到的是十几分钟前的旧内容，看起来像卡住了。改成立即刷新，
    日志文件永远跟得上。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass


def setup_logging(verbose: bool = False, log_file: Optional[str] = None) -> None:
    """
    统一日志初始化

    Args:
        verbose: 是否开启 DEBUG 级别
        log_file: 日志文件路径（可选）
    """
    enable_utf8_console()

    base_level = logging.DEBUG if verbose else logging.INFO

    root_logger = logging.getLogger()
    root_logger.setLevel(base_level)
    root_logger.handlers.clear()

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(base_level)
    console_handler.setFormatter(ColoredFormatter(verbose))
    root_logger.addHandler(console_handler)

    # 文件输出（无颜色）
    if log_file:
        from pathlib import Path
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        root_logger.addHandler(file_handler)

    silence_noisy_libs()

    for module, level in MODULE_LEVELS.items():
        logging.getLogger(module).setLevel(level)

    if verbose:
        for module in ["agent", "agent.core", "agent.reasoning"]:
            logging.getLogger(module).setLevel(logging.DEBUG)

    logging.getLogger("tqdm").setLevel(logging.WARNING)


# ============================================================
# 进度条
# ============================================================

def progress_enabled() -> bool:
    force = os.getenv("FORCE_PROGRESS", "").strip().lower()
    if force in ("1", "true", "yes", "on"):
        return True
    if force in ("0", "false", "no", "off"):
        return False
    return bool(sys.stderr and sys.stderr.isatty())


def make_progress(desc: str, total: int, unit: str = "项", leave: bool = False):
    if not progress_enabled() or total <= 0:
        return None

    try:
        from tqdm import tqdm
        return tqdm(
            total=total,
            desc=desc,
            unit=unit,
            leave=leave,
            ncols=80,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    except ImportError:
        return None


# ============================================================
# 简洁打印函数（无 emoji，无花哨边框）
# ============================================================

def print_separator(char: str = "─", length: int = 70, logger: Optional[logging.Logger] = None) -> None:
    """打印分隔线"""
    line = char * length
    if logger:
        logger.info(line)
    else:
        print(line)


def print_header(title: str, logger: Optional[logging.Logger] = None) -> None:
    """打印标题头"""
    line = "─" * 70
    if Colors.enabled():
        title_line = Colors.colorize(f"[ {title} ]", Colors.BRIGHT_CYAN, bold=True)
        line_colored = Colors.colorize(line, Colors.BRIGHT_BLACK)
        output = f"\n{line_colored}\n{title_line}\n{line_colored}"
    else:
        output = f"\n{line}\n[ {title} ]\n{line}"
    if logger:
        logger.info(output)
    else:
        print(output)


def print_subheader(title: str, logger: Optional[logging.Logger] = None) -> None:
    """打印子标题"""
    if Colors.enabled():
        output = Colors.colorize(f"  {title}", Colors.BRIGHT_BLUE, bold=True)
    else:
        output = f"  {title}"
    if logger:
        logger.info(output)
    else:
        print(output)


def print_success(message: str, logger: Optional[logging.Logger] = None) -> None:
    """打印成功消息"""
    if Colors.enabled():
        msg = Colors.colorize(f"[OK] {message}", Colors.BRIGHT_GREEN)
    else:
        msg = f"[OK] {message}"
    if logger:
        logger.info(msg)
    else:
        print(msg)


def print_error(message: str, logger: Optional[logging.Logger] = None) -> None:
    """打印错误消息"""
    if Colors.enabled():
        msg = Colors.colorize(f"[ERR] {message}", Colors.BRIGHT_RED)
    else:
        msg = f"[ERR] {message}"
    if logger:
        logger.error(msg)
    else:
        print(msg)


def print_warning(message: str, logger: Optional[logging.Logger] = None) -> None:
    """打印警告消息"""
    if Colors.enabled():
        msg = Colors.colorize(f"[WARN] {message}", Colors.BRIGHT_YELLOW)
    else:
        msg = f"[WARN] {message}"
    if logger:
        logger.warning(msg)
    else:
        print(msg)


def print_info(message: str, logger: Optional[logging.Logger] = None) -> None:
    """打印信息消息"""
    if Colors.enabled():
        msg = Colors.colorize(f"[INFO] {message}", Colors.CYAN)
    else:
        msg = f"[INFO] {message}"
    if logger:
        logger.info(msg)
    else:
        print(msg)


def print_metric(label: str, value: Any, width: int = 20, logger: Optional[logging.Logger] = None) -> None:
    """打印键值对"""
    if Colors.enabled():
        label_colored = Colors.colorize(f"{label:>{width}}", Colors.BRIGHT_WHITE)
        value_colored = Colors.colorize(str(value), Colors.GREEN if isinstance(value, (int, float)) and value > 0 else Colors.WHITE)
        output = f"  {label_colored} : {value_colored}"
    else:
        output = f"  {label:>{width}} : {value}"
    if logger:
        logger.info(output)
    else:
        print(output)


def print_stats(stats: Dict[str, Any], title: str = "Statistics", logger: Optional[logging.Logger] = None) -> None:
    """打印统计信息块"""
    print_subheader(title, logger)
    for key, value in stats.items():
        print_metric(key, value, width=20, logger=logger)


def print_table(
    rows: List[Dict[str, Any]],
    headers: Dict[str, str],
    title: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    打印简洁表格（无边框）

    Example:
        headers = {"name": "Entity", "count": "Count", "score": "Avg Score"}
        rows = [{"name": "Protein", "count": 45, "score": 0.82}]
    """
    if not rows:
        return

    fields = list(headers.keys())
    display_names = [headers[f] for f in fields]

    # 计算列宽
    col_widths = []
    for i, field in enumerate(fields):
        max_len = len(display_names[i])
        for row in rows:
            val = str(row.get(field, ""))
            if len(val) > max_len:
                max_len = len(val)
        col_widths.append(min(max_len + 2, 40))

    lines = []

    if title:
        if Colors.enabled():
            lines.append(Colors.colorize(f"  {title}", Colors.BRIGHT_CYAN, bold=True))
        else:
            lines.append(f"  {title}")
        lines.append("")

    # 表头
    header_line = ""
    for i, field in enumerate(fields):
        header_line += f"{display_names[i]:<{col_widths[i]}} "
    if Colors.enabled():
        lines.append(Colors.colorize(header_line, Colors.BRIGHT_WHITE, bold=True))
    else:
        lines.append(header_line)

    # 分隔线
    sep_line = "─" * len(header_line.rstrip())
    if Colors.enabled():
        lines.append(Colors.colorize(sep_line, Colors.BRIGHT_BLACK))
    else:
        lines.append(sep_line)

    # 数据行
    for row in rows:
        line = ""
        for i, field in enumerate(fields):
            val = str(row.get(field, ""))
            if isinstance(row.get(field), (int, float)):
                line += f"{val:>{col_widths[i]}} "
            else:
                line += f"{val:<{col_widths[i]}} "
        lines.append(line.rstrip())

    output = "\n".join(lines)
    if logger:
        logger.info(output)
    else:
        print(output)


# ============================================================
# 导出
# ============================================================

__all__ = [
    "Colors",
    "ColoredFormatter",
    "setup_logging",
    "progress_enabled",
    "make_progress",
    "silence_noisy_libs",
    "print_separator",
    "print_header",
    "print_subheader",
    "print_success",
    "print_error",
    "print_warning",
    "print_info",
    "print_metric",
    "print_stats",
    "print_table",
]