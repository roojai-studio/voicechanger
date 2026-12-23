import json, os, sys, threading, queue
import tkinter as tk
from tkinter import ttk, messagebox

if sys.stdout is None:  # --windowed exe has no console
    sys.stdout = sys.stderr = open(os.devnull, "w")

import numpy as np
import sounddevice as sd
import keyboard
from engine import Engine, IO_SR

BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
ASSETS = os.path.join(BASE, "assets")
SETTINGS = os.path.join(BASE, "settings.json")


class App:
    def __init__(self, root):
        self.root = root
        self.engine = None
        self.running = False
        self.bypass = False
        self.pitch = 0
        self.gate = 0.01
        os.makedirs(MODELS, exist_ok=True)
        try:
            with open(SETTINGS, encoding="utf-8") as fh:
                saved = json.load(fh)
        except (OSError, ValueError):
            saved = {}
        root.title("Roojai Voice")
        root.resizable(False, False)
        f = ttk.Frame(root, padding=14)
        f.grid()

        # prefer WASAPI devices (low latency, full names)
        apis = sd.query_hostapis()
        wasapi = [i for i, a in enumerate(apis) if "WASAPI" in a["name"]]
        self.ins, self.outs = {}, {}
        for i, d in enumerate(sd.query_devices()):
            if wasapi and d["hostapi"] != wasapi[0]:
                continue
            if d["max_input_channels"]:
                self.ins[d["name"]] = i
            if d["max_output_channels"]:
                self.outs[d["name"]] = i

        def combo(row, label, key, values):
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=3)
            box = ttk.Combobox(f, values=values, state="readonly", width=42)
            box.grid(row=row, column=1, pady=3)
            if saved.get(key) in values:
                box.set(saved[key])
            elif values:
                box.current(0)
            return box

        self.model = combo(0, "โมเดลเสียง", "model", self.list_models())
        self.mic = combo(1, "ไมโครโฟน", "mic", list(self.ins))
        self.out = combo(2, "เอาต์พุต (CABLE Input)", "out", list(self.outs))
        cable = [n for n in self.outs if "CABLE Input" in n]
        if cable and "out" not in saved:
            self.out.set(cable[0])

        def scale(row, label, lo, hi, val):
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w")
            s = tk.Scale(f, from_=lo, to=hi, orient="horizontal", length=290)
            s.set(val)
            s.grid(row=row, column=1)
            return s

        self.pitch_s = scale(3, "ระดับเสียง (pitch)", -24, 24, saved.get("pitch", 0))
        self.block_s = scale(4, "ดีเลย์ต่อรอบ (ms)", 100, 1000, saved.get("block", 300))
        self.gate_s = scale(10, "ตัดเสียงรบกวน", 0, 60, saved.get("gate", 10))
        self.gpu = tk.BooleanVar(value=saved.get("gpu", True))
        ttk.Checkbutton(f, text="ใช้การ์ดจอ", variable=self.gpu).grid(row=5, column=1, sticky="w")
        self.btn = ttk.Button(f, text="เริ่ม", command=self.toggle)
        self.btn.grid(row=6, column=0, columnspan=2, sticky="ew", pady=8)
        self.status = ttk.Label(f, text="F8 = สลับเสียงจริง/เสียงแปลง   F9 = โมเดลถัดไป")
        self.status.grid(row=7, column=0, columnspan=2)
        # monitor: hear the converted voice in your own headphones
        heads = [n for n in self.outs if "CABLE" not in n]
        default = sd.query_devices(kind="output")["name"]
        self.mon_box = combo(8, "หูฟังสำหรับทดสอบ", "monitor", heads)
        if "monitor" not in saved:
            for n in heads:
                if n.startswith(default):
                    self.mon_box.set(n)
        self.mon_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="🎧 ฟังเสียงตัวเอง (ทดสอบ)", variable=self.mon_on,
                        style="Toolbutton").grid(row=9, column=0, columnspan=2, sticky="ew", pady=6)
        self.mon_device = None
        self.mon_queue = queue.Queue(maxsize=2)
        threading.Thread(target=self.monitor, daemon=True).start()
        self.events = queue.Queue()
        keyboard.add_hotkey("f8", lambda: self.events.put("bypass"))
        keyboard.add_hotkey("f9", lambda: self.events.put("next"))
        self.model.bind("<<ComboboxSelected>>", lambda e: self.restart())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    def list_models(self):
        return sorted(n for n in os.listdir(MODELS) if n.lower().endswith(".pth"))

    def poll(self):
        self.pitch = self.pitch_s.get()
        self.gate = self.gate_s.get() / 1000
        self.mon_device = self.outs.get(self.mon_box.get()) if self.mon_on.get() else None
        while not self.events.empty():
            ev = self.events.get()
            if ev == "bypass":
                self.bypass = not self.bypass
                self.status["text"] = "เสียงจริง" if self.bypass else "เสียงแปลง"
            elif ev == "next":
                names = self.list_models()
                if names:
                    self.model["values"] = names
                    cur = self.model.get()
                    i = names.index(cur) + 1 if cur in names else 0
                    self.model.set(names[i % len(names)])
                    self.restart()
            elif ev.startswith("monitor:"):
                self.mon_on.set(False)
                messagebox.showerror("เปิดหูฟังไม่ได้", ev[8:])
            elif ev.startswith("!"):
                self.stop()
                messagebox.showerror("ผิดพลาด", ev[1:])
            else:
                self.status["text"] = ev
        self.root.after(100, self.poll)

    def monitor(self):
        """Own thread, so a slow headphone device never stalls the mic output."""
        stream, device = None, None
        while True:
            try:
                block = self.mon_queue.get(timeout=0.5)
            except queue.Empty:
                block = None
            try:
                if stream and (block is None or device != self.mon_device):
                    stream.close()
                    stream = None
                device = self.mon_device
                if block is None or device is None:
                    continue
                if stream is None:
                    extra = None
                    if "WASAPI" in sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]:
                        extra = sd.WasapiSettings(auto_convert=True)
                    stream = sd.OutputStream(device=device, samplerate=IO_SR, channels=2,
                                             dtype="float32", extra_settings=extra)
                    stream.start()
                stream.write(block)
            except Exception as e:
                stream = None
                self.mon_device = None
                self.events.put("monitor:%s" % e)

    def toggle(self):
        self.stop() if self.running else self.start()

    def restart(self):
        if self.running:
            self.stop()
            self.start()

    def start(self):
        self.model["values"] = self.list_models()
        if not self.model.get():
            names = self.list_models()
            if not names:
                messagebox.showinfo("ไม่มีโมเดล", "วางไฟล์ .pth ในโฟลเดอร์ models ก่อน\n" + MODELS)
                return
            self.model.set(names[0])
        cfg = dict(model=self.model.get(), mic=self.mic.get(), out=self.out.get(),
                   pitch=self.pitch_s.get(), monitor=self.mon_box.get(), gate=self.gate_s.get(), block=self.block_s.get(), gpu=self.gpu.get())
        with open(SETTINGS, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False)
        self.running = True
        self.btn["text"] = "หยุด"
        self.stop_flag = threading.Event()
        self.worker = threading.Thread(target=self.run, args=(cfg, self.stop_flag), daemon=True)
        self.worker.start()

    def stop(self):
        if self.running:
            self.stop_flag.set()
            self.worker.join(timeout=10)
        self.running = False
        self.btn["text"] = "เริ่ม"
        self.status["text"] = "หยุดแล้ว"

    def run(self, cfg, stop):
        try:
            pth = os.path.join(MODELS, cfg["model"])
            self.events.put("กำลังโหลดโมเดล...")
            eng = Engine(pth, ASSETS, cfg["block"], cfg["gpu"], self.events.put)
            eng.gate = 0
            eng.process(np.zeros(eng.block, np.float32))  # warm up
            eng.hold = 0
            extra = None
            if "WASAPI" in sd.query_hostapis(sd.query_devices(self.ins[cfg["mic"]])["hostapi"])["name"]:
                extra = sd.WasapiSettings(auto_convert=True)
            common = dict(samplerate=IO_SR, dtype="float32", blocksize=eng.block, extra_settings=extra)
            with sd.InputStream(device=self.ins[cfg["mic"]], channels=1, **common) as mic, \
                 sd.OutputStream(device=self.outs[cfg["out"]], channels=2, **common) as out:
                self.events.put("ทำงานอยู่ (%s)" % eng.device)
                while not stop.is_set():
                    data = mic.read(eng.block)[0][:, 0].copy()
                    if mic.read_available > eng.block:  # too slow: drop backlog
                        mic.read(mic.read_available)
                        self.events.put("เครื่องประมวลผลไม่ทัน ลองเพิ่มค่าดีเลย์")
                    eng.pitch = self.pitch
                    eng.gate = self.gate
                    res = data if self.bypass else eng.process(data)
                    stereo = np.repeat(res[:, None], 2, axis=1).astype(np.float32)
                    out.write(stereo)
                    if self.mon_device is not None and not self.mon_queue.full():
                        self.mon_queue.put(stereo)
        except Exception as e:
            if not stop.is_set():
                self.events.put("!%s: %s" % (type(e).__name__, e))

    def close(self):
        self.stop()
        keyboard.unhook_all()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
