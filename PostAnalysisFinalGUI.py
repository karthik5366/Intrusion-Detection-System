import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from datetime import datetime
import os
import joblib  # for loading the .pkl model


class IntrusionDataVisualizer:
    def __init__(self, root):
        self.model = joblib.load("C:/Users/karth/isolation_model.pkl") # Load the model

        self.root = root
        self.root.title("Intrusion Detection Data Visualizer")
        self.root.geometry("1300x850")

        self.file_path = None
        self.refresh_interval = tk.IntVar(value=5)  # seconds

        # Layout setup
        top_frame = tk.Frame(root)
        top_frame.pack(pady=10, fill=tk.X)

        self.upload_btn = tk.Button(top_frame, text="\U0001F4C2 Load Excel File", font=("Arial", 12), command=self.load_excel)
        self.upload_btn.pack(side=tk.LEFT, padx=5)

        self.save_btn = tk.Button(top_frame, text="\U0001F4BE Save Graphs", font=("Arial", 12), command=self.save_graphs, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=5)

        self.start_refresh_btn = tk.Button(top_frame, text="\U0001F501 Start Auto-Refresh", font=("Arial", 12), command=self.start_auto_refresh, state=tk.DISABLED)
        self.start_refresh_btn.pack(side=tk.LEFT, padx=5)

        self.stop_refresh_btn = tk.Button(top_frame, text="\u23F9\ufe0f Stop Auto-Refresh", font=("Arial", 12), command=self.stop_auto_refresh, state=tk.DISABLED)
        self.stop_refresh_btn.pack(side=tk.LEFT, padx=5)

        self.time_filter_label = tk.Label(top_frame, text="\u23F3 Last N minutes:", font=("Arial", 12))
        self.time_filter_label.pack(side=tk.LEFT, padx=5)
        self.time_filter_entry = tk.Entry(top_frame, width=5)
        self.time_filter_entry.pack(side=tk.LEFT)

        self.refresh_label = tk.Label(top_frame, text="\U0001F501 Refresh every (s):", font=("Arial", 12))
        self.refresh_label.pack(side=tk.LEFT, padx=5)
        self.refresh_entry = tk.Entry(top_frame, textvariable=self.refresh_interval, width=5)
        self.refresh_entry.pack(side=tk.LEFT)

        # === Real-Time Clock ===
        self.clock_label = tk.Label(self.root, font=("Arial", 10))
        self.clock_label.pack(anchor="ne", padx=10, pady=2)
        self.update_clock()

        # === Scrollable Metric Checkboxes ===
        checkbox_container = tk.Frame(root)
        checkbox_container.pack(pady=5, fill=tk.X)

        canvas = tk.Canvas(checkbox_container, height=35)
        scrollbar = tk.Scrollbar(checkbox_container, orient="horizontal", command=canvas.xview)
        scrollable_frame = tk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(xscrollcommand=scrollbar.set)

        canvas.pack(side="top", fill="x", expand=True)
        scrollbar.pack(side="bottom", fill="x")

        self.plot_columns = {
            "cpu_usage": tk.IntVar(value=1),
            "ram_usage": tk.IntVar(value=1),
            "disk_usage": tk.IntVar(value=1),
            "network_traffic_bytes": tk.IntVar(value=1),
            "mouse_distance": tk.IntVar(value=1),
            "keystrokes": tk.IntVar(value=1),
            "mouse_idle_time": tk.IntVar(value=1),
            "mouse_clicks": tk.IntVar(value=1),
            "modifier_keys_used": tk.IntVar(value=1),
            "typing_speed_wpm": tk.IntVar(value=1),
            "bytes_per_sec": tk.IntVar(value=1),
            "packet_rate": tk.IntVar(value=1),
            "typing_active_time": tk.IntVar(value=1),
            "backspace_count": tk.IntVar(value=1),
            "key_interval_var": tk.IntVar(value=1),
            "mouse_jitter_avg": tk.IntVar(value=1)
        }
        for col, var in self.plot_columns.items():
            cb = tk.Checkbutton(scrollable_frame, text=col, variable=var)
            cb.pack(side=tk.LEFT, padx=5)

        main_frame = tk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.plot_frame = tk.Frame(main_frame)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.stats_frame = tk.Frame(main_frame, width=300, bg="#f2f2f2")
        self.stats_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.stats_label = tk.Label(self.stats_frame, text="\U0001F4CA Anomaly Stats", bg="#f2f2f2", font=("Arial", 14, "bold"))
        self.stats_label.pack(pady=10)

        self.stats_box = tk.Text(self.stats_frame, wrap=tk.WORD, font=("Arial", 11))
        self.stats_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.fig = None
        self.auto_refresh_job = None

    def load_excel(self):
        self.file_path = filedialog.askopenfilename(title="Select Excel File", filetypes=[("Excel files", "*.xlsx")])
        if not self.file_path:
            return

        self.plot_and_update()
        self.save_btn.config(state=tk.NORMAL)
        self.start_refresh_btn.config(state=tk.NORMAL)

    def plot_and_update(self):
        if not self.file_path or not os.path.exists(self.file_path):
            messagebox.showerror("Error", "No valid Excel file selected.")
            return

        try:
            # Load the Excel file into a DataFrame
            df = pd.read_excel(self.file_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            # Assuming your model expects a subset of columns
            feature_cols = ["cpu_usage", "ram_usage", "disk_usage", "network_traffic_bytes",
                            "mouse_distance", "keystrokes", "mouse_idle_time", "mouse_clicks",
                            "modifier_keys_used", "typing_speed_wpm", "bytes_per_sec",
                            "packet_rate", "typing_active_time", "backspace_count",
                            "key_interval_var", "mouse_jitter_avg"]

            # Ensure the required columns exist in the DataFrame
            missing_cols = [col for col in feature_cols if col not in df.columns]
            if missing_cols:
                messagebox.showerror("Error", f"Missing required columns in the Excel file: {', '.join(missing_cols)}")
                return

            # Predict anomalies using the model
            df["ml_pred"] = self.model.predict(df[feature_cols])
            df["anomaly"] = ((df["anomaly"] == 1) | (df["ml_pred"] == 1)).astype(int)
            df["reason"] = df.apply(lambda r: r["reason"] if r["anomaly"] else "ML predicted anomaly", axis=1)

            # Apply time filtering if specified
            try:
                minutes = int(self.time_filter_entry.get())
                cutoff = datetime.now() - pd.Timedelta(minutes=minutes)
                df = df[df["timestamp"] >= cutoff]
            except ValueError:
                pass  # Ignore invalid time filter input

            # Plot the data and update stats
            self.plot_data(df)
            self.update_stats(df)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to read or process the Excel file:\n{e}")

    def plot_data(self, df):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

        selected_columns = [col for col, var in self.plot_columns.items() if var.get() == 1]
        if not selected_columns:
            return

        self.fig, axs = plt.subplots(len(selected_columns), 1, figsize=(9, len(selected_columns) * 2.2), tight_layout=True)

        if len(selected_columns) == 1:
            axs = [axs]  # Make sure axs is iterable

        for i, col in enumerate(selected_columns):
            ax = axs[i]
            if pd.api.types.is_numeric_dtype(df[col]):
                smoothed = df[col].rolling(window=3, min_periods=1).mean()
                ax.plot(df["timestamp"], smoothed, label=f"{col} (smoothed)", color='steelblue')
            else:
                ax.plot(df["timestamp"], df[col], label=col, color='steelblue')

            if "anomaly" in df.columns:
                anomalies = df[df["anomaly"] == 1]
                ax.scatter(anomalies["timestamp"], anomalies[col], color='red', label='Anomaly', zorder=5)

            ax.set_title(col.upper())
            ax.set_xlabel("Time")
            ax.set_ylabel(col)
            ax.grid(True)
            ax.legend()

        canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_stats(self, df):
        self.stats_box.delete(1.0, tk.END)
        if "anomaly" not in df.columns:
            self.stats_box.insert(tk.END, "No anomaly column found.")
            return

        total = len(df)
        anomalies = df[df["anomaly"] == 1]
        count = len(anomalies)
        percent = (count / total * 100) if total > 0 else 0

        self.stats_box.insert(tk.END, f"Total records: {total}\n")
        self.stats_box.insert(tk.END, f"Anomalies detected: {count}\n")
        self.stats_box.insert(tk.END, f"Anomaly rate: {percent:.2f}%\n\n")

        if count > 0:
            self.stats_box.insert(tk.END, "Anomaly Details:\n")
            for _, row in anomalies.iterrows():
                time_str = row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
                self.stats_box.insert(tk.END, f"- {time_str}: {row['reason']}\n")

    def save_graphs(self):
        if self.fig:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG Image", "*.png"), ("PDF File", "*.pdf")],
                title="Save Graph As"
            )
            if file_path:
                try:
                    self.fig.savefig(file_path)
                    messagebox.showinfo("Success", f"Graphs saved to:\n{file_path}")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to save graph:\n{e}")

    def start_auto_refresh(self):
        self.auto_refresh()
        self.stop_refresh_btn.config(state=tk.NORMAL)
        self.start_refresh_btn.config(state=tk.DISABLED)

    def auto_refresh(self):
        try:
            interval = self.refresh_interval.get()
            if interval < 1:
                interval = 1
        except:
            interval = 5
        self.plot_and_update()
        self.auto_refresh_job = self.root.after(interval * 1000, self.auto_refresh)

    def stop_auto_refresh(self):
        if self.auto_refresh_job:
            self.root.after_cancel(self.auto_refresh_job)
            self.auto_refresh_job = None
        self.start_refresh_btn.config(state=tk.NORMAL)
        self.stop_refresh_btn.config(state=tk.DISABLED)

    def update_clock(self):
        now = datetime.now().strftime("%H:%M:%S")
        self.clock_label.config(text=f"\U0001F552 {now}")
        self.root.after(1000, self.update_clock)

if __name__ == "__main__":
    root = tk.Tk()
    app = IntrusionDataVisualizer(root)
    root.mainloop()
# This code is a GUI application for visualizing intrusion detection data from an Excel file.