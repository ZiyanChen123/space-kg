"""Small SSH/SFTP helper for the lab cluster."""
import sys
import paramiko

HOST, PORT, USER, PWD = "223.3.50.9", 22, "czy", "czy2026!"


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)
    return c


def run(cmd, timeout=120):
    c = client()
    try:
        _, o, e = c.exec_command(cmd, timeout=timeout)
        out = o.read().decode("utf-8", "replace")
        err = e.read().decode("utf-8", "replace")
        return out, err
    finally:
        c.close()


def get(remote, local):
    c = client()
    try:
        s = c.open_sftp()
        s.get(remote, local)
        s.close()
    finally:
        c.close()


def put(local, remote):
    c = client()
    try:
        s = c.open_sftp()
        s.put(local, remote)
        s.close()
    finally:
        c.close()


if __name__ == "__main__":
    cmd = sys.argv[1]
    out, err = run(cmd)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(out)
    if err.strip():
        print("[stderr]", err, file=sys.stderr)
