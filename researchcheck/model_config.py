"""Public provider profiles; credentials are kept in session memory or env only."""
import json
import math
import os
import tempfile
import urllib.parse
from pathlib import Path

PRESETS = {
    "qwen": {"label": "Qwen · 阿里云百炼", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
             "model": "qwen-plus", "key_env": "DASHSCOPE_API_KEY"},
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com",
                 "model": "deepseek-flash", "key_env": "DEEPSEEK_API_KEY"},
    "kimi": {"label": "Kimi · 月之暗面", "base_url": "https://api.moonshot.cn/v1",
             "model": "kimi-k3.1-pro", "key_env": "MOONSHOT_API_KEY"},
    "custom": {"label": "自定义 OpenAI 兼容服务", "base_url": "", "model": "", "key_env": "RESEARCHCHECK_API_KEY"},
}
FIELDS = {"provider", "model", "base_url", "max_output_tokens", "max_context_chars", "timeout_seconds",
          "max_calls", "currency", "input_price", "output_price", "max_cost"}


def validate_profile(profile):
    if not isinstance(profile, dict) or set(profile) - FIELDS:
        raise ValueError("模型配置包含未知字段（密钥不能写入配置）")
    p = dict(profile)
    if p.get("provider") not in PRESETS:
        raise ValueError("未知服务商")
    if not isinstance(p.get("model"), str) or not p["model"].strip() or len(p["model"]) > 160:
        raise ValueError("模型名称不能为空或过长")
    url = urllib.parse.urlsplit(p.get("base_url", ""))
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or url.query or url.fragment or "{" in url.netloc or url.port not in (None, 443)):
        raise ValueError("服务地址必须为 HTTPS base URL，不能含凭证、查询参数或占位符")
    p["base_url"] = p["base_url"].rstrip("/")
    if url.path.endswith("/chat/completions"):
        raise ValueError("请填写 base URL，去掉 /chat/completions")
    defaults = {"max_output_tokens": 2048, "max_context_chars": 16000, "timeout_seconds": 90, "max_calls": 20}
    bounds = {"max_output_tokens": (128, 8192), "max_context_chars": (2000, 48000),
              "timeout_seconds": (5, 180), "max_calls": (1, 100)}
    for name, default in defaults.items():
        value = p.setdefault(name, default)
        low, high = bounds[name]
        if type(value) is not int or not low <= value <= high:
            raise ValueError("%s 超出允许范围 %s..%s" % (name, low, high))
    p.setdefault("currency", "CNY")
    if p["currency"] not in ("CNY", "USD"):
        raise ValueError("计价币种须为 CNY 或 USD")
    for name in ("input_price", "output_price", "max_cost"):
        value = p.setdefault(name, None)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 100000):
            raise ValueError("价格/预算必须为有限正数，未知请留空")
    if (p["input_price"] is None) != (p["output_price"] is None):
        raise ValueError("输入和输出单价必须同时填写或同时留空")
    if p["max_cost"] is not None and p["input_price"] is None:
        raise ValueError("使用金额预算需先填写单价；未知价格时仅执行调用次数和Token上限")
    return p


class ModelSession:
    def __init__(self, root):
        self.path = Path(root) / "model-settings.json"
        self.active = "offline"
        self.profiles = {}
        self.keys = {}
        self.calls = 0
        self.reservations = []
        self.usage = []
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != 1:
                raise ValueError("模型配置版本不支持")
            self.profiles = {name: validate_profile(p) for name, p in data.get("profiles", {}).items()}
            self.active = data.get("active", "offline")
            if self.active != "offline" and self.active not in self.profiles:
                raise ValueError("当前模型配置不存在")

    @property
    def profile(self):
        return self.profiles.get(self.active)

    def key(self):
        if self.active == "offline":
            return None
        return self.keys.get(self.active) or os.environ.get(PRESETS[self.active]["key_env"])

    def save(self):
        public = {name: validate_profile(p) for name, p in self.profiles.items()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("拒绝写入符号链接配置")
        fd, temporary = tempfile.mkstemp(prefix=".model-settings-", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "active": self.active, "profiles": public}, f, ensure_ascii=False, indent=2)
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def activate(self, profile, key=None):
        p = validate_profile(profile)
        self.profiles[p["provider"]] = p
        self.active = p["provider"]
        if key:
            self.keys[self.active] = key
        self.save()

    def reserve(self, messages):
        p = self.profile
        if not p or not self.key():
            raise ValueError("尚未配置模型密钥；输入 /model 设置，或 /offline 使用离线模式")
        if self.calls >= p["max_calls"]:
            raise ValueError("本会话已达到 API 调用次数上限（含失败调用）")
        upper = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 512
        reserve = None if p["input_price"] is None else (
            upper * p["input_price"] + p["max_output_tokens"] * p["output_price"]) / 1e6
        # Keep reservations across model switches; never silently convert currency.
        same = [r for r in self.reservations if r["currency"] == p["currency"]]
        if p["max_cost"] is not None and (any(r["amount"] is None for r in same) or
                sum(r["amount"] for r in same) + reserve > p["max_cost"]):
            raise ValueError("保守估算将超出会话金额预算（超时调用保留预留费用）")
        self.calls += 1
        self.reservations.append({"currency": p["currency"], "amount": reserve})
        return reserve
