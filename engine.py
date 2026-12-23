"""Realtime voice conversion: onnxruntime (DirectML = any DX12 GPU)."""
import json, os
import numpy as np
import onnxruntime as ort
import pyworld
import soxr

IO_SR = 48000
F0_MIN, F0_MAX = 50.0, 1100.0


def session(path, use_gpu=True):
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    have = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if use_gpu and "DmlExecutionProvider" in have:
        providers.insert(0, "DmlExecutionProvider")
    return ort.InferenceSession(path, opt, providers=providers)


class Engine:
    def __init__(self, pth, assets, block_ms=300, use_gpu=True, notify=print):
        import torch
        info = torch.load(pth, map_location="cpu", weights_only=True)
        ver = info.get("version", "v1")
        del info
        vec = "vec-768-layer-12.onnx" if ver == "v2" else "vec-256-layer-9.onnx"
        self.vec = session(os.path.join(assets, vec), use_gpu)
        self.block = IO_SR * block_ms // 1000
        self.fade = IO_SR * 40 // 1000
        self.search = IO_SR * 10 // 1000
        self.buf = np.zeros(IO_SR // 2 + self.block + self.fade + self.search, np.float32)
        self.prev = np.zeros(self.fade, np.float32)
        self.ramp = np.sin(np.linspace(0, np.pi / 2, self.fade)) ** 2
        self.pitch = 0
        self.gate = 0.01
        self.hold = 0
        self.runs = 0
        # the exported model has a fixed length, so there is one file per block size
        t = self._features(np.zeros(len(self.buf) // 3, np.float32)).shape[1]
        keep = -(-(self.block + self.fade + self.search) // 480) + 2  # 10 ms frames
        head = max(t - keep, 0)
        onnx = "%s.%d.%d.onnx" % (pth[:-4], t, head)
        if not os.path.exists(onnx + ".json") or os.path.getmtime(onnx) < os.path.getmtime(pth):
            notify("กำลังแปลงโมเดลครั้งแรก รอสักครู่...")
            from convert import convert
            convert(pth, onnx, t, head)
        with open(onnx + ".json") as fh:
            self.meta = json.load(fh)
        self.net = session(onnx, use_gpu)
        self.device = "GPU" if "Dml" in self.net.get_providers()[0] else "CPU"

    def _features(self, wav):
        feats = self.vec.run(None, {self.vec.get_inputs()[0].name: wav[None, None]})[0]
        if feats.shape[-1] not in (256, 768):
            feats = feats.transpose(0, 2, 1)
        return np.repeat(feats, 2, axis=1).astype(np.float32)

    def _convert(self):
        wav = soxr.resample(self.buf, IO_SR, 16000).astype(np.float32)
        feats = self._features(wav)
        t = feats.shape[1]
        feed = {"length": np.array([t], np.int64), "sid": np.array([0], np.int64)}
        if self.meta["f0"]:
            x = wav.astype(np.float64)
            f0, pos = pyworld.dio(x, 16000, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=10)
            f0 = pyworld.stonemask(x, f0, pos, 16000) * 2 ** (self.pitch / 12)
            f0 = np.pad(f0, (0, max(0, t - len(f0))))[:t].astype(np.float32)
            mel = 1127 * np.log1p(f0 / 700)
            lo, hi = 1127 * np.log1p(F0_MIN / 700), 1127 * np.log1p(F0_MAX / 700)
            coarse = np.clip((mel - lo) * 254 / (hi - lo) + 1, 1, 255)
            feed["pitch"] = np.rint(coarse).astype(np.int64)[None]
            feed["pitchf"] = f0[None]
        feed["phone"] = feats
        names = {i.name for i in self.net.get_inputs()}
        out = self.net.run(None, {k: v for k, v in feed.items() if k in names})[0][0, 0]
        return soxr.resample(out, self.meta["sr"], IO_SR).astype(np.float32)

    def process(self, chunk):
        """chunk: self.block samples at 48 kHz -> same length, converted."""
        self.buf = np.concatenate([self.buf[self.block:], chunk])
        # silent: skip the models completely (2 extra blocks so words are not cut off)
        if np.sqrt(np.mean(chunk ** 2)) >= self.gate:
            self.hold = 3
        if self.hold == 0:
            self.prev[:] = 0
            return np.zeros(self.block, np.float32)
        self.hold -= 1
        self.runs += 1
        out = self._convert()
        need = self.block + self.fade + self.search
        out = np.pad(out, (max(0, need - len(out)), 0))[-need:]
        # SOLA: find the offset that lines up best with the previous tail
        head = out[: self.fade + self.search]
        num = np.correlate(head, self.prev, "valid")
        den = np.sqrt(np.convolve(head ** 2, np.ones(self.fade), "valid") + 1e-8)
        k = int(np.argmax(num / den))
        seg = out[k: k + self.block + self.fade].copy()
        seg[: self.fade] = seg[: self.fade] * self.ramp + self.prev * (1 - self.ramp)
        self.prev = seg[self.block:].copy()
        return np.clip(seg[: self.block], -1, 1)
