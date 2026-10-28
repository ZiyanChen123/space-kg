"""在集群节点上执行多行 shell 脚本（避免命令行引号嵌套）。

用法（Python）::

    from cluster import sh
    print(sh("nvidia-smi", node="gpu01"))

也支持命令行::

    python paper_revision/cluster.py gpu01 "nvidia-smi"
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import remote  # noqa: E402


def sh(script: str, node: str = "mu01", timeout: int = 300, quiet_stderr: bool = True):
    """在 node 上执行脚本；node='mu01' 直接执行，其余经 ssh 跳转。"""
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8",
                                    newline="\n") as f:
        f.write(script.replace("\r\n", "\n"))
        local = f.name
    target = f"_qoder_{Path(local).stem}.sh"
    try:
        remote.put(local, target)
        cmd = f"bash ~/{target}" if node == "mu01" else f"ssh {node} 'bash ~/{target}'"
        try:
            out, err = remote.run(cmd, timeout=timeout)
        finally:
            # 上传上去的临时脚本用完就删，否则集群家目录会堆出一堆 _qoder_*.sh
            try:
                remote.run(f"rm -f ~/{target}", timeout=60)
            except Exception:
                pass
        if err.strip() and not quiet_stderr:
            out += "\n[stderr] " + err
        return out
    finally:
        Path(local).unlink(missing_ok=True)


def sh_file(local_path: str, node: str = "mu01", timeout: int = 600, quiet_stderr: bool = True):
    """上传并执行本地脚本文件（推荐：避免任何引号/变量展开问题）。"""
    text = Path(local_path).read_text(encoding="utf-8")
    return sh(text, node=node, timeout=timeout, quiet_stderr=quiet_stderr)


if __name__ == "__main__":
    node = sys.argv[1] if len(sys.argv) > 1 else "mu01"
    target = sys.argv[2] if len(sys.argv) > 2 else "hostname"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if Path(target).is_file():
        print(sh_file(target, node=node, quiet_stderr=False))
    else:
        print(sh(target, node=node, quiet_stderr=False))
