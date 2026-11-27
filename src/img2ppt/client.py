"""调服务端 /v1/plan 的客户端：提交图片、取回场景与素材。

瘦客户端只做两件事：本地 OCR、本地把场景渲染成 PPTX；
"这页该切成哪些元素"的决策留在服务端，本模块只负责搬运。
"""
import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API = "https://img.coolla.cn"
CONF_DIR = ".img2ppt"


class ClientError(RuntimeError):
    """网络、鉴权或服务端返回的错误，消息可直接展示给用户。"""


class PlanClient:
    def __init__(self, base=None, token=None, timeout=300):
        self.base = (base or os.environ.get("IMG2PPT_API") or DEFAULT_API).rstrip("/")
        self.token = token or os.environ.get("IMG2PPT_TOKEN") or _token_from_file()
        self.timeout = timeout

    # ---------------------------------------------------------- 底层
    def request(self, method, path, data=None, ctype=None):
        if not self.token:
            raise ClientError("缺少访问令牌：请设置 IMG2PPT_TOKEN 或运行 "
                              "`img2ppt login`")
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                msg = json.loads(body).get("error") or ""
            except (ValueError, UnicodeDecodeError):
                msg = body.decode("utf-8", "ignore")[:200]
            if e.code == 401:
                raise ClientError("令牌无效或已过期，请重新获取") from None
            if e.code == 402:
                raise ClientError(
                    f"额度不足（{msg or '余额为 0'}）：请到 https://img.coolla.cn 充值，"
                    "或运行 `img2ppt quota` 查看余额") from None
            if e.code == 429:
                raise ClientError(f"服务器忙：{msg or '并发已满，请稍后再试'}") from None
            raise ClientError(f"服务端返回 {e.code}：{msg}") from None
        except urllib.error.URLError as e:
            raise ClientError(f"连不上服务端（{self.base}）：{e.reason}") from None

    def _json(self, method, path, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
        status, body, _ = self.request(method, path, data,
                                      "application/json" if data else None)
        if status not in (200, 201, 202):
            raise ClientError(f"服务端返回 {status}：{body.decode('utf-8', 'ignore')[:200]}")
        return json.loads(body or b"{}")

    # ---------------------------------------------------------- 账户
    def me(self):
        """当前账户与额度：{user, balance, used_total, usage}。"""
        return self._json("GET", "/v1/me")

    # ---------------------------------------------------------- 计划
    def plan(self, image_path, ocr=None, scale=2):
        """上传一张图并取得决策计划（scene + 素材清单）。"""
        name = os.path.basename(image_path)
        with open(image_path, "rb") as f:
            blob = f.read()
        q = urllib.parse.quote(name, safe="")
        status, body, _ = self.request("POST", f"/v1/uploads?name={q}", blob,
                                       "application/octet-stream")
        if status != 201:
            raise ClientError(f"上传失败（{status}）：{body.decode('utf-8', 'ignore')[:200]}")
        token = json.loads(body)["token"]
        payload = {"files": [{"token": token, "name": name}], "scale": int(scale)}
        if ocr is not None:
            payload["ocr"] = ocr
        return self._json("POST", "/v1/plan", payload)

    def fetch(self, plan_id):
        return self._json("GET", f"/v1/plans/{urllib.parse.quote(plan_id, safe='')}")

    def download(self, plan, dest, image_path=None):
        """把场景与素材落到本地目录，返回 scene.yaml 的路径。

        场景里的图片路径是相对 client 的 `input/<文件名>`，所以原图也一起放进去，
        渲染时不需要再回服务器取。
        """
        os.makedirs(dest, exist_ok=True)
        if image_path:
            name = os.path.basename(image_path)
            os.makedirs(os.path.join(dest, "input"), exist_ok=True)
            target = os.path.join(dest, "input", name)
            if os.path.abspath(target) != os.path.abspath(image_path):
                shutil.copy2(image_path, target)
        for a in plan.get("assets") or []:
            path = os.path.join(dest, a["name"].replace("\\", "/"))
            os.makedirs(os.path.dirname(path) or dest, exist_ok=True)
            with open(path, "wb") as f:
                f.write(self.request("GET", a["url"])[1])
        if plan.get("ocr_url"):
            with open(os.path.join(dest, "scene.ocr.json"), "wb") as f:
                f.write(self.request("GET", plan["ocr_url"])[1])
        scene = os.path.join(dest, "scene.yaml")
        with open(scene, "w", encoding="utf-8") as f:
            f.write(plan["scene"])
        return scene


def _token_from_file():
    path = os.path.join(os.path.expanduser("~"), CONF_DIR, "token")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def save_token(token):
    """把令牌写到 ~/.img2ppt/token（0600），返回路径。"""
    d = os.path.join(os.path.expanduser("~"), CONF_DIR)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "token")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token.strip() + "\n")
    return path
