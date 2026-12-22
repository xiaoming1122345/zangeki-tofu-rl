# 镜像静态服务器：禁缓存版（每次补丁后标签页普通刷新即拿新代码）
import http.server, functools, os

class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def log_message(self, *a):
        pass

os.chdir(os.path.dirname(os.path.abspath(__file__)))
http.server.ThreadingHTTPServer(('127.0.0.1', 8378), NoCacheHandler).serve_forever()
