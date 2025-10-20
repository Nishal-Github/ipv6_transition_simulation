# main.py
from gui_app_dashboard import IPv6DashboardApp
import tkinter as tk
from src.utils import ensure_dir

def main():
    ensure_dir("data"); ensure_dir("plots"); ensure_dir("topology")
    root = tk.Tk()
    app = IPv6DashboardApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
