"""Small control window: find the game, choose who can connect, start and stop the server."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import webbrowser
from pathlib import Path

# Set before anything imports headmorph.paths. The packaged app is replaced on update, so photos
# and settings live beside it, not in it.
if sys.platform == "win32" and "HEADMORPH_HOME" not in os.environ:
    os.environ["HEADMORPH_HOME"] = str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "headmorph" / "data")

from headmorph import BUILD, paths  # noqa: E402

LOG = paths.HOME / "headmorph.log"
CONFIG = paths.HOME / "config.json"
# The colours of the game's own menus.
BG, SHEET, PANEL, EDGE, LINE = "#6c6f72", "#eaeaea", "#f5f5f5", "#7d7d7d", "#c4c4c4"
TEXT, DIM, BLUE, PICK, GREEN, BAD = "#333333", "#5c5c5c", "#0d76be", "#6dbef7", "#4d9a4d", "#b3261e"
DEFAULTS = {"port": 7860, "lan": False, "browser": True, "game": ""}


def load_config() -> dict:
    try:
        saved = json.loads(CONFIG.read_text("utf-8"))
        return DEFAULTS | {k: saved[k] for k in DEFAULTS if isinstance(saved.get(k), type(DEFAULTS[k]))}
    except (OSError, ValueError, AttributeError):
        return dict(DEFAULTS)


def save_config(c: dict):
    paths.HOME.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(c, indent=2), "utf-8")


def start_logging():
    paths.HOME.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(LOG, maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, handlers=[h], format="%(asctime)s %(name)s %(message)s")
    if sys.stdout is None or sys.stderr is None:  # pythonw has no console, and libraries assume one
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")


def open_outside(target: str | Path):
    """Open a link, file or folder in its usual app, without waiting.

    Never do this on the window's thread. Windows handles window messages while it opens things, and
    those reach Tk while Python isn't expecting them, which aborts the whole process.
    """
    def work():
        try:
            if sys.platform == "win32":
                import ctypes

                ctypes.windll.ole32.CoInitialize(None)  # some browsers' link handlers need it
                os.startfile(target)  # noqa: S606
            else:
                webbrowser.open(target.as_uri() if isinstance(target, Path) else target)
        except OSError:
            logging.getLogger("window").exception("could not open %s", str(target).split("?")[0])

    threading.Thread(target=work, daemon=True).start()


def _folder_of(window) -> str:
    """Where the program that owns a window lives."""
    import ctypes

    k, u = ctypes.WinDLL("kernel32"), ctypes.windll.user32
    k.OpenProcess.restype = ctypes.c_void_p
    pid = ctypes.c_ulong()
    u.GetWindowThreadProcessId(window, ctypes.byref(pid))
    p = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not p:
        return ""
    name, size = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
    ok = k.QueryFullProcessImageNameW(ctypes.c_void_p(p), 0, name, ctypes.byref(size))
    k.CloseHandle(ctypes.c_void_p(p))
    return os.path.normcase(os.path.dirname(name.value)) if ok else ""


def close_other_copy(window) -> bool:
    """Offer to close a headmorph running from another folder, usually an older version. True once it has gone."""
    import ctypes
    import time

    u = ctypes.windll.user32
    text = ("Another copy of headmorph is already open, probably an older version.\n\n"
            f"Close it and open this one (version {BUILD})? Your saved heads are kept.")
    if u.MessageBoxW(None, text, "headmorph " + BUILD, 0x4 | 0x20 | 0x10000) != 6:  # yes/no, question, in front; IDYES
        return False
    u.PostMessageW(window, 0x10, 0, 0)  # WM_CLOSE, the same as pressing its X
    for _ in range(150):
        if not u.IsWindow(window):
            return True
        time.sleep(0.1)
    return False


def show_existing_window() -> bool:
    """Windows only. True if headmorph is already open and staying open, after bringing it to the front."""
    import ctypes
    import time

    k, u = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.windll.user32
    u.FindWindowW.restype = ctypes.c_void_p
    k.CreateMutexW.restype = ctypes.c_void_p
    show_existing_window.mutex = k.CreateMutexW(None, False, "headmorph-window")  # held until we exit
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        return False
    for _ in range(50):  # the first one may still be opening
        if h := u.FindWindowW("TkTopLevel", "headmorph"):
            h = ctypes.c_void_p(h)
            if _folder_of(h) != os.path.normcase(os.path.dirname(sys.executable)) and close_other_copy(h):
                return False
            u.ShowWindow(h, 9)  # SW_RESTORE
            u.SetForegroundWindow(h)
            return True
        time.sleep(0.1)
    return False


class Window:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.cfg = load_config()
        self.events: queue.Queue = queue.Queue()
        self.runner = None
        self.busy = False
        self.closing = False
        r = self.root = tk.Tk()
        r.title("headmorph")
        r.configure(bg=BG)
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self.close)
        r.report_callback_exception = lambda *e: logging.getLogger("window").error("window error", exc_info=e)
        self.icon = None
        try:
            self.icon = tk.PhotoImage(file=str(paths.ASSETS / "icon.png"))
            r.iconphoto(True, self.icon)
        except tk.TclError:
            pass
        font = ("Tahoma", 10) if sys.platform == "win32" else ("Verdana", 12)
        small = (font[0], font[1] - 1)
        bold = (*font, "bold")
        r.option_add("*Font", font)
        st = ttk.Style(r)
        st.theme_use("clam")
        st.configure(".", background=PANEL, foreground=TEXT, font=font, bordercolor=EDGE, lightcolor="#ffffff", darkcolor=LINE,
                     troughcolor="#d0d0d0", focuscolor=BLUE)
        st.configure("Sheet.TFrame", background=SHEET)
        st.configure("Sheet.TLabel", background=SHEET)
        st.configure("Dim.TLabel", foreground=DIM, font=small)
        st.configure("TButton", background="#e6e6e6", padding=(10, 4))
        st.map("TButton", background=[("disabled", "#dcdcdc"), ("pressed", PICK), ("active", "#f8f8f8")],
               foreground=[("disabled", "#888888")])
        st.configure("Go.TButton", background=PICK, foreground="#062a45", font=bold, padding=(10, 9), lightcolor="#9ad3fa")
        st.map("Go.TButton", background=[("disabled", "#c4c9cd"), ("pressed", "#50aff1"), ("active", "#8bcdfb")])
        for w in ("TRadiobutton", "TCheckbutton"):
            st.configure(w, indicatorbackground="#ffffff", indicatorforeground=GREEN, padding=(0, 3))
            st.map(w, background=[("active", PANEL)], indicatorbackground=[("disabled", "#e4e4e4"), ("selected", "#ffffff")],
                   foreground=[("disabled", "#888888")])
        st.configure("TEntry", fieldbackground="#ffffff", foreground=TEXT, insertcolor=TEXT, padding=5)
        st.map("TEntry", fieldbackground=[("disabled", "#e4e4e4"), ("readonly", "#ffffff")], foreground=[("disabled", "#888888")])
        st.configure("TProgressbar", background=GREEN)

        # A game window: grey frame with its name on it, a pale sheet inside, and a flat blue bar over each group.
        title = tk.Frame(r, bg=BG)
        title.pack(fill="x", padx=10, pady=(7, 5))
        if self.icon:
            self.badge = tk.PhotoImage(file=str(paths.ASSETS / "badge.png"))
            tk.Label(title, bg=BG, image=self.badge).pack(side="left")
        tk.Label(title, text="headmorph", bg=BG, fg="#ffffff", font=bold).pack(side="left", padx=(4, 0))
        tk.Label(title, text=f"version {BUILD}", bg=BG, fg="#ffffff", font=small).pack(side="right")
        f = ttk.Frame(r, padding=10, style="Sheet.TFrame")
        f.pack(padx=7, pady=(0, 7))
        f.columnconfigure(0, weight=1, minsize=450)
        row = iter(range(40))
        put = lambda w, **k: w.grid(row=next(row), column=0, sticky="ew", **k) or w

        def group(name):
            box = put(tk.Frame(f, bg=PANEL, highlightthickness=1, highlightbackground="#c9c9c9"), pady=(0, 8))
            tk.Label(box, text=name, bg=BLUE, fg="#ffffff", font=bold, anchor="w", padx=7, pady=2).pack(fill="x")
            inner = ttk.Frame(box, padding=(10, 8))
            inner.pack(fill="x")
            inner.columnconfigure(0, weight=1)
            return inner

        g = group("Garry's Mod")
        self.game = ttk.Label(g, style="Dim.TLabel", wraplength=310, justify="left")
        self.game.grid(row=0, column=0, sticky="w")
        self.change = ttk.Button(g, text="Change folder", command=self.pick_folder)
        self.change.grid(row=0, column=1, sticky="e", padx=(10, 0))

        g = group("Who can connect")
        self.lan = tk.BooleanVar(value=self.cfg["lan"])
        self.inputs = [ttk.Radiobutton(g, text="Only this computer", variable=self.lan, value=False),
                       ttk.Radiobutton(g, text="Phones and other computers on my network", variable=self.lan, value=True)]
        for w in self.inputs:
            w.grid(sticky="w")
        ttk.Label(g, text="Needed for phone scanning. Others need your private link. If Windows asks about the "
                          "firewall, allow private networks.", style="Dim.TLabel", wraplength=420, justify="left").grid(sticky="w", pady=(2, 0))

        g = group("Options")
        self.browser = tk.BooleanVar(value=self.cfg["browser"])
        c = ttk.Checkbutton(g, text="Open in browser on start", variable=self.browser)
        c.grid(row=0, column=0, sticky="w")
        ttk.Label(g, text="Port").grid(row=0, column=1, padx=(0, 8))
        self.port = tk.StringVar(value=str(self.cfg["port"]))
        e = ttk.Entry(g, textvariable=self.port, width=7)
        e.grid(row=0, column=2)
        self.inputs += [e, c]

        self.go = put(ttk.Button(f, text="Start", style="Go.TButton", command=self.toggle))
        self.bar = put(ttk.Progressbar(f, mode="determinate"), pady=(8, 0))
        self.status = put(ttk.Label(f, text="", wraplength=440, justify="left", style="Sheet.TLabel"), pady=(8, 0))

        self.links = put(ttk.Frame(f, style="Sheet.TFrame"), pady=(8, 0))
        self.links.columnconfigure(0, weight=1)
        ttk.Button(self.links, text="Open headmorph", command=self.open).grid(row=0, column=0, columnspan=2, sticky="ew")
        self.net_label = ttk.Label(self.links, text="Private link for other devices", style="Sheet.TLabel")
        self.net_label.grid(row=1, column=0, sticky="w", pady=(10, 4))
        self.net = tk.StringVar()
        self.net_entry = ttk.Entry(self.links, textvariable=self.net, state="readonly", font=small)
        self.net_entry.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.copy = ttk.Button(self.links, text="Copy", command=self.copy_link)
        self.copy.grid(row=1, column=1, sticky="e", pady=(10, 4))
        self.qr = ttk.Label(self.links, style="Sheet.TLabel")
        self.qr.grid(row=3, column=0, columnspan=2, pady=(10, 0))

        foot = put(ttk.Frame(f, style="Sheet.TFrame"), pady=(10, 0))
        self.folder = ttk.Button(foot, text="Open data folder", command=lambda: self.reveal(paths.HOME))
        self.folder.grid(row=0, column=0)
        self.log = ttk.Button(foot, text="View log", command=lambda: self.reveal(LOG))
        self.log.grid(row=0, column=1, padx=8)

        self.links.grid_remove()
        self.bar.grid_remove()
        self.check_game()
        r.after(60, self.pump)

    # -- helpers
    def say(self, text, bad=False):
        self.status.configure(text=text, foreground=BAD if bad else TEXT)

    def pump(self):
        """Run callbacks queued by worker threads; tkinter must only be touched from here."""
        while True:
            try:
                fn = self.events.get_nowait()
            except queue.Empty:
                break
            fn()
        if self.runner and not self.busy and not self.runner.running:
            self.stopped("The server stopped unexpectedly. See the log for details.", True)
        if not self.closing:
            self.root.after(60, self.pump)

    def reveal(self, p: Path):
        paths.HOME.mkdir(parents=True, exist_ok=True)
        if p == LOG and not p.exists():
            p.touch()
        open_outside(p)

    def check_game(self) -> bool:
        from headmorph.source import vpk

        try:
            vpk.set_game_folder(self.cfg["game"])
        except FileNotFoundError:
            self.cfg["game"] = ""  # moved or uninstalled since last time; look in Steam again
        try:
            c = vpk.find_content()
            where = next(v.path for v in c.vpks if v.path.name == "garrysmod_dir.vpk").parents[1]
            self.game.configure(text=str(where), foreground=DIM)
            self.go.state(["!disabled"])
            self.dress(c)
            return True
        except (FileNotFoundError, ValueError, OSError):
            self.game.configure(text="Not found. Install Garry's Mod through Steam, or choose its folder.", foreground=BAD)
            self.go.state(["disabled"])
            return False

    def dress(self, content):
        """Put the game's own small icons on the buttons, where they can be read."""
        self.icons = {}
        for w, name in ((self.change, "folder"), (self.folder, "folder_user"), (self.log, "page_white_text")):
            try:
                self.icons[name] = self.tk.PhotoImage(data=content.read(f"materials/icon16/{name}.png"))
                w.configure(image=self.icons[name], compound="left")
            except (FileNotFoundError, self.tk.TclError):
                pass

    def pick_folder(self):
        from tkinter import filedialog

        from headmorph.source import vpk

        d = filedialog.askdirectory(title="Choose your GarrysMod folder", mustexist=True)
        if not d:
            return
        try:
            vpk.set_game_folder(d)
        except FileNotFoundError as e:
            self.say(str(e), True)
            self.check_game()
            return
        self.cfg["game"] = d
        if self.check_game():
            save_config(self.cfg)
            self.say("")

    # -- start and stop
    def lock(self, on: bool):
        for w in [*self.inputs, self.change]:
            w.state(["disabled" if on else "!disabled"])

    def toggle(self):
        if self.busy:
            return
        if self.runner:
            self.busy = True
            self.go.state(["disabled"])
            self.say("Stopping")
            threading.Thread(target=self._stop, daemon=True).start()
            return
        try:
            port = int(self.port.get())
            if not 1024 <= port <= 65535:
                raise ValueError
        except ValueError:
            self.say("The port must be a number from 1024 to 65535.", True)
            return
        self.cfg |= {"port": port, "lan": self.lan.get(), "browser": self.browser.get()}
        save_config(self.cfg)
        self.busy = True
        self.lock(True)
        self.go.state(["disabled"])
        self.say("Starting")
        threading.Thread(target=self._start, args=(port, self.cfg["lan"]), daemon=True).start()

    def _start(self, port, lan):
        post = self.events.put
        try:
            from headmorph import server  # slow import, so not on the window's thread

            def progress(i, n):
                def show():
                    self.bar.configure(maximum=n, value=i)
                    self.bar.grid()
                    self.say(f"Drawing base heads, {i} of {n}. This only happens once.")
                post(show)

            server.prepare(progress)
            server.access.window = True
            run = server.Runner()
            run.start(port, lan)
            post(lambda: self.started(run))
        except OSError as e:
            logging.getLogger("window").exception("start failed")
            taken = getattr(e, "errno", None) in (48, 98, 10048, 10013)
            msg = f"Port {port} is already in use. Try {port + 1}." if taken else str(e)
            post(lambda: self.stopped(msg, True))
        except Exception:
            logging.getLogger("window").exception("start failed")
            post(lambda: self.stopped("headmorph could not start. See the log for details.", True))

    def _stop(self):
        self.runner.stop()
        self.events.put(lambda: self.stopped("Stopped"))

    def started(self, run):
        self.runner, self.busy = run, False
        self.here, network = run.urls()
        self.bar.grid_remove()
        self.go.configure(text="Stop")
        self.go.state(["!disabled"])
        self.say("Running" if network or not self.cfg["lan"] else "Running, but this computer isn't on a network.",
                 bool(self.cfg["lan"] and not network))
        for w in (self.net_label, self.net_entry, self.copy, self.qr):
            w.grid() if network else w.grid_remove()
        if network:
            import segno

            self.net.set(network)
            self.qr_img = self.tk.PhotoImage(data=segno.make(network, error="m").png_data_uri(
                scale=4, border=3, dark="#222222", light="#ffffff").split(",", 1)[1])
            self.qr.configure(image=self.qr_img)
        self.links.grid()
        if self.cfg["browser"]:
            self.open()

    def stopped(self, message, bad=False):
        self.runner, self.busy = None, False
        self.bar.grid_remove()
        self.links.grid_remove()
        self.go.configure(text="Start")
        self.lock(False)
        self.go.state(["!disabled"])
        self.say(message, bad)

    def open(self):
        open_outside(self.here)

    def copy_link(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.net.get())
        self.copy.configure(text="Copied")
        self.root.after(1500, lambda: self.copy.configure(text="Copy"))

    def close(self):
        self.closing = True
        self.root.title("Closing")  # so a new start doesn't bring this one back
        self.root.withdraw()
        if self.runner:
            self.runner.stop()
        self.root.destroy()


def main():
    start_logging()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("headmorph")
        if show_existing_window():
            return
    window = Window()
    window.root.mainloop()
    # Leave at once, or a thread that is still working would keep running with no window.
    logging.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
