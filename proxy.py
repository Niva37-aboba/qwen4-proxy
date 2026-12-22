import os, sys, subprocess, http.client, signal, threading, collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.getenv("MODEL", "/runpod-volume/qwen4-gguf/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf")
SERVER = os.getenv("LLAMA_SERVER", "/app/llama-server")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "18080"))
PORT = int(os.getenv("PORT", "8080"))

DIAG = []
LOG = collections.deque(maxlen=500)
LOG_LOCK = threading.Lock()

def add_log(line):
    line = line.rstrip("\n")
    with LOG_LOCK:
        LOG.append(line)
    print("llama:", line, flush=True)

args = [
    SERVER, "--model", MODEL,
    "--alias", "qwen4-35b-a3b-abliterated",
    "--host", "127.0.0.1", "--port", str(BACKEND_PORT),
    "-ngl", "999", "--fit", "off",
    "-ot", "per_layer_token_embd=CPU",
    "-fa", "on", "--jinja", "-c", "131072", "-np", "1",
    "-ub", "2048", "-b", "2048", "-t", "32",
    "--lazy-mode", "off",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    "-lv", "4",
]
print("starting llama-server", flush=True)
print("args:", " ".join(args), flush=True)
DIAG.append("CUDA_VISIBLE_DEVICES=" + str(os.getenv("CUDA_VISIBLE_DEVICES")))
for label, cmd in (("list-devices", [SERVER, "--list-devices"]), ("nvidia-smi", ["nvidia-smi", "-L"])):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        line = "%s rc=%s out=%s err=%s" % (label, res.returncode, (res.stdout or "").strip(), (res.stderr or "").strip()[:1500])
    except Exception as e:
        line = "%s failed: %r" % (label, e)
    DIAG.append(line)
    print(line, flush=True)

proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
def _reader():
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            add_log(line)
    except Exception as e:
        add_log("reader error: %r" % (e,))
threading.Thread(target=_reader, daemon=True).start()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, fmt, *a):
        print("proxy:", fmt % a, flush=True)
    def _health(self):
        try:
            c = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=3)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            ok = (r.status == 200)
            c.close()
        except Exception:
            ok = False
        if ok:
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", "15"); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(503); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", "20"); self.end_headers(); self.wfile.write(b'{"status":"loading"}')
    def _debug(self):
        with LOG_LOCK:
            lines = DIAG + ["----- llama-server log -----"] + list(LOG)[-400:]
        body = ("\n".join(lines) + "\n").encode("utf-8", "replace")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def _proxy(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            c = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=3600)
            headers = {}
            for k, v in self.headers.items():
                if k.lower() in ("host", "connection", "transfer-encoding", "content-length"):
                    continue
                headers[k] = v
            if body is not None:
                headers["Content-Length"] = str(len(body))
            c.request(self.command, self.path, body=body, headers=headers)
            r = c.getresponse()
            cl = r.getheader("Content-Length")
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in ("connection", "transfer-encoding", "content-length"):
                    continue
                self.send_header(k, v)
            if cl is not None:
                self.send_header("Content-Length", cl)
                self.end_headers()
                while True:
                    b = r.read(65536)
                    if not b:
                        break
                    self.wfile.write(b); self.wfile.flush()
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    b = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                    if not b:
                        break
                    self.wfile.write(("%x\r\n" % len(b)).encode() + b + b"\r\n"); self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
            c.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self.send_response(502); self.send_header("Content-Type", "text/plain"); self.end_headers(); self.wfile.write(str(e).encode())
            except Exception:
                pass
        finally:
            self.close_connection = True
    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/ping", "/health", "/v1/health"):
            return self._health()
        if p in ("/debug", "/v1/debug"):
            return self._debug()
        return self._proxy()
    def do_POST(self): return self._proxy()
    def do_PUT(self): return self._proxy()
    def do_DELETE(self): return self._proxy()
    def do_OPTIONS(self): return self._proxy()

def stop(*_):
    try:
        proc.terminate()
    except Exception:
        pass
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
print("proxy listening on 0.0.0.0:%d" % PORT, flush=True)
ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
