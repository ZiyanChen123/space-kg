"""
web — FastAPI 后端与单页前端

启动方式（在项目根目录）::

    python run_web.py                    # 仅本机访问 127.0.0.1:8000
    python run_web.py --host 0.0.0.0     # 允许局域网 / 远程访问
"""

from .kg_service import KGService, get_kg_service
from .jobs import JobManager, get_job_manager

__all__ = ["KGService", "get_kg_service", "JobManager", "get_job_manager"]
