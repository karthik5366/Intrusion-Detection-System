import pandas as pd
import numpy as np
import time
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, ttk
import threading
import logging
from pandas.api.types import is_numeric_dtype

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='bot_detector_log.txt'
)
logger = logging.getLogger()

# Configuration
EXCEL_PATH = "client_monitoring_data.xlsx"  # Path to your Excel file
REFRESH_INTERVAL = 1  # How often to check for new data (seconds)
INITIAL_TRAINING_ROWS = 50  # Minimum rows before starting anomaly detection
RETRAINING_INTERVAL = 300  # Retrain model every 300 seconds
ANOMALY_THRESHOLD = -0.7  # Isolation Forest anomaly threshold (-1 to 0)

# Store timestamps of anomalies to prevent duplicate alerts
recent_anomalies = {}

class BotDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.last_row_count = 0
        self.last_training_time = 0
        self.feature_importances = {}
        self.normal_ranges = {}
        self.last_anomaly_time = {}  # Track when last anomaly of each type was detected
        self.anomaly_cooldown = 10  # Seconds between repeated anomalies of same type
        self.historical_patterns = {}  # Track patterns over time
        self.context_data = {}  # Store contextual information
        
        # Create initial model
        self.model = IsolationForest(
            n_estimators=100,
            max_samples='auto',
            contamination=0.1,
            n_jobs=-1,
            random_state=42
        )

    def load_data(self):
        """Load data from Excel file if it exists"""
        try:
            if os.path.exists(EXCEL_PATH):
                df = pd.read_excel(EXCEL_PATH)
                # Convert timestamp to datetime if it's not already
                if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
            else:
                logger.warning(f"Excel file {EXCEL_PATH} not found.")
                return None
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return None

    def preprocess_data(self, df):
        """Preprocess data for model training and prediction"""
        if df is None or df.empty:
            return None

        # Create a copy to avoid modifying the original
        processed_df = df.copy()
        
        # Add timestamp-based features if available
        if 'timestamp' in processed_df.columns:
            processed_df['hour_of_day'] = processed_df['timestamp'].dt.hour
            processed_df['day_of_week'] = processed_df['timestamp'].dt.dayofweek
            processed_df['is_weekend'] = processed_df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
            processed_df['is_night'] = processed_df['hour_of_day'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
        
        # Handle click intervals (list to statistical features)
        if 'mouse_click_intervals' in processed_df.columns:
            processed_df['avg_click_interval'] = processed_df['mouse_click_intervals'].apply(
                lambda x: np.mean(eval(x)) if isinstance(x, str) and len(eval(x)) > 0 else 0
            )
            # Add variance of click intervals - humans have more variable timing
            processed_df['var_click_interval'] = processed_df['mouse_click_intervals'].apply(
                lambda x: np.var(eval(x)) if isinstance(x, str) and len(eval(x)) > 1 else 0
            )
            # Add entropy of click intervals - bots have lower entropy
            processed_df['entropy_click_interval'] = processed_df['mouse_click_intervals'].apply(
                lambda x: self._calculate_entropy(eval(x)) if isinstance(x, str) and len(eval(x)) > 1 else 0
            )
            processed_df.drop('mouse_click_intervals', axis=1, inplace=True)
        
        # Calculate mouse path straightness (if mouse coordinates are available)
        if all(col in processed_df.columns for col in ['mouse_x_positions', 'mouse_y_positions']):
            processed_df['mouse_straightness'] = processed_df.apply(
                lambda row: self._calculate_path_straightness(row['mouse_x_positions'], row['mouse_y_positions']),
                axis=1
            )
        
        # Convert modifier keys used to count
        if 'modifier_keys_used' in processed_df.columns:
            processed_df['modifier_keys_count'] = processed_df['modifier_keys_used'].apply(
                lambda x: len(eval(x)) if isinstance(x, str) else 0
            )
            # Also track unique modifier keys - bots often use same patterns
            processed_df['unique_modifier_keys'] = processed_df['modifier_keys_used'].apply(
                lambda x: len(set(eval(x))) if isinstance(x, str) else 0
            )
            processed_df.drop('modifier_keys_used', axis=1, inplace=True)
        
        # Calculate backspace ratio (backspace / total keystrokes)
        if 'backspace_count' in processed_df.columns and 'keystrokes' in processed_df.columns:
            processed_df['backspace_ratio'] = processed_df.apply(
                lambda row: row['backspace_count'] / row['keystrokes'] if row['keystrokes'] > 0 else 0, 
                axis=1
            )
        
        # Calculate keyboard rhythm metrics (if available)
        if 'key_press_durations' in processed_df.columns:
            processed_df['key_duration_variance'] = processed_df['key_press_durations'].apply(
                lambda x: np.var(eval(x)) if isinstance(x, str) and len(eval(x)) > 1 else 0
            )
            processed_df.drop('key_press_durations', axis=1, inplace=True)
        
        # Calculate mouse acceleration consistency (if available)
        if 'mouse_acceleration_samples' in processed_df.columns:
            processed_df['acceleration_consistency'] = processed_df['mouse_acceleration_samples'].apply(
                lambda x: np.std(eval(x)) if isinstance(x, str) and len(eval(x)) > 1 else 0
            )
            processed_df.drop('mouse_acceleration_samples', axis=1, inplace=True)
        
        # Network traffic pattern analysis
        if all(col in processed_df.columns for col in ['outbound_bytes', 'inbound_bytes']):
            processed_df['outbound_to_inbound_ratio'] = processed_df.apply(
                lambda row: row['outbound_bytes'] / row['inbound_bytes'] 
                if row['inbound_bytes'] > 0 else row['outbound_bytes'], 
                axis=1
            )
        
        # Drop non-numeric columns
        columns_to_drop = ['timestamp', 'src_ip', 'dst_ip', 'protocol']
        for col in columns_to_drop:
            if col in processed_df.columns:
                processed_df.drop(col, axis=1, inplace=True)
        
        # Convert port info to numeric if needed
        for col in ['src_port', 'dst_port']:
            if col in processed_df.columns and not is_numeric_dtype(processed_df[col]):
                processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
        
        # Drop rows with NaN values
        processed_df = processed_df.replace([np.inf, -np.inf], np.nan)
        processed_df = processed_df.dropna()
        
        return processed_df

    def _calculate_entropy(self, values):
        """Calculate entropy of a sequence (higher entropy = more randomness = more human-like)"""
        if not values or len(values) <= 1:
            return 0
        
        # Discretize continuous values into bins
        hist, _ = np.histogram(values, bins=min(10, len(values)))
        p = hist / len(values)
        p = p[p > 0]  # Remove zero probabilities
        
        return -np.sum(p * np.log2(p))
    
    def _calculate_path_straightness(self, x_positions, y_positions):
        """Calculate how straight a mouse path is (1 = perfectly straight, 0 = very curved)"""
        try:
            x_pos = eval(x_positions) if isinstance(x_positions, str) else []
            y_pos = eval(y_positions) if isinstance(y_positions, str) else []
            
            if len(x_pos) < 3 or len(y_pos) < 3:
                return 0
            
            # Direct distance between start and end points
            direct_distance = np.sqrt((x_pos[-1] - x_pos[0])**2 + (y_pos[-1] - y_pos[0])**2)
            
            # Total path length
            path_length = 0
            for i in range(1, len(x_pos)):
                segment_length = np.sqrt((x_pos[i] - x_pos[i-1])**2 + (y_pos[i] - y_pos[i-1])**2)
                path_length += segment_length
            
            # Straightness ratio (1 = perfectly straight)
            if path_length > 0:
                return direct_distance / path_length
            return 0
        except Exception as e:
            logger.error(f"Error calculating path straightness: {e}")
            return 0

    def train_model(self, df):
        """Train the Isolation Forest model"""
        try:
            processed_df = self.preprocess_data(df)
            if processed_df is None or processed_df.empty or len(processed_df) < INITIAL_TRAINING_ROWS:
                logger.info(f"Not enough data to train model. Need {INITIAL_TRAINING_ROWS} rows.")
                return False
            
            # Scale the data
            X = self.scaler.fit_transform(processed_df)
            
            # Train the model
            self.model.fit(X)
            self.last_training_time = time.time()
            
            # Calculate normal ranges for each feature
            self.normal_ranges = {}
            for column in processed_df.columns:
                values = processed_df[column].values
                q1, q3 = np.percentile(values, [25, 75])
                iqr = q3 - q1
                lower_bound = max(0, q1 - 1.5 * iqr) if np.min(values) >= 0 else q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                self.normal_ranges[column] = (lower_bound, upper_bound)
            
            # Store historical patterns
            self._update_historical_patterns(processed_df)
            
            logger.info(f"Model trained on {len(processed_df)} rows")
            return True
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False

    def _update_historical_patterns(self, df):
        """Update historical patterns for behavior analysis"""
        # Store averages by hour of day (if timestamp available)
        if 'hour_of_day' in df.columns:
            for hour in range(24):
                hour_data = df[df['hour_of_day'] == hour]
                if not hour_data.empty:
                    for column in df.columns:
                        if column != 'hour_of_day' and is_numeric_dtype(df[column]):
                            key = f"{column}_hour_{hour}"
                            self.historical_patterns[key] = hour_data[column].mean()
        
        # Store typical activity patterns by day of week
        if 'day_of_week' in df.columns:
            for day in range(7):
                day_data = df[df['day_of_week'] == day]
                if not day_data.empty:
                    key = f"activity_level_day_{day}"
                    # Use number of records as a proxy for activity level
                    self.historical_patterns[key] = len(day_data)

    def detect_anomalies(self, df):
        """Detect anomalies in the data"""
        if self.model is None:
            return None, None
        
        try:
            processed_df = self.preprocess_data(df)
            if processed_df is None or processed_df.empty:
                return None, None
            
            # Scale the data
            X = self.scaler.transform(processed_df)
            
            # Predict anomalies
            scores = self.model.decision_function(X)
            predictions = self.model.predict(X)
            
            # Add scores and predictions to the dataframe
            processed_df['anomaly_score'] = scores
            processed_df['is_anomaly'] = predictions == -1
            
            # Refine predictions using logical reasoning
            self._apply_reasoning_rules(processed_df)
            
            # Identify reasons for anomalies using combined approach
            anomaly_reasons = self.identify_anomaly_reasons(processed_df)
            
            return processed_df[processed_df['is_anomaly']], anomaly_reasons
        except Exception as e:
            logger.error(f"Error detecting anomalies: {e}")
            return None, None

    def _apply_reasoning_rules(self, df):
        """Apply logical reasoning rules to refine anomaly detection"""
        for idx, row in df.iterrows():
            # Initialize anomaly flags based on different detection methods
            statistical_anomaly = row['is_anomaly']  # From Isolation Forest
            suspicious_behavior = False
            logical_violation = False
            
            # 1. Mouse Bot Detection - Suspicious behavior detection
            if all(col in row.index for col in ['var_click_interval', 'mouse_straightness']):
                # Check for suspiciously straight mouse movements with very regular clicks
                if row['var_click_interval'] < self.normal_ranges.get('var_click_interval', (0, 1))[0] * 0.5 and \
                   row['mouse_straightness'] > 0.95:
                    suspicious_behavior = True
            
            # 2. Keyboard Bot Detection - Logical reasoning
            if all(col in row.index for col in ['backspace_ratio', 'typing_speed_wpm', 'key_duration_variance']):
                # Very fast typing with no corrections and perfect rhythm is unlikely for humans
                if row['typing_speed_wpm'] > 100 and row['backspace_ratio'] == 0 and \
                   row['key_duration_variance'] < 0.01:
                    logical_violation = True
            
            # 3. Network Traffic Bot - Behavioral context
            if all(col in row.index for col in ['outbound_to_inbound_ratio', 'is_night']):
                # High outbound traffic during night hours with low inbound is suspicious
                if row['outbound_to_inbound_ratio'] > 5 and row['is_night'] == 1:
                    suspicious_behavior = True
            
            # 4. Resource Consumption - Logical reasoning
            if all(col in row.index for col in ['cpu_usage', 'user_activity_level']):
                # High CPU with no user activity suggests background processes
                if row['cpu_usage'] > 80 and row['user_activity_level'] < 10:
                    logical_violation = True
            
            # 5. Time-based context (working hours vs. off hours)
            if 'hour_of_day' in row.index:
                hour_key = f"activity_level_hour_{int(row['hour_of_day'])}"
                if hour_key in self.historical_patterns:
                    typical_activity = self.historical_patterns[hour_key]
                    # Activity during atypical hours
                    if typical_activity < 5 and row['is_night'] == 1:
                        # Increase suspicion for activity during low-activity hours
                        suspicious_behavior = True
            
            # Combine multiple detection methods - any positive is an anomaly
            df.at[idx, 'is_anomaly'] = statistical_anomaly or suspicious_behavior or logical_violation
            
            # Store contextual info for reporting
            self.context_data[idx] = {
                'statistical': statistical_anomaly,
                'suspicious': suspicious_behavior, 
                'logical': logical_violation
            }

    def identify_anomaly_reasons(self, df):
        """Identify the reasons for anomalies using rules and statistical methods"""
        reasons = {}
        anomaly_rows = df[df['is_anomaly']]
        
        if anomaly_rows.empty:
            return reasons
        
        for idx, row in anomaly_rows.iterrows():
            reasons[idx] = []
            
            # Add detection method context
            if idx in self.context_data:
                context = self.context_data[idx]
                detection_methods = []
                if context['statistical']:
                    detection_methods.append("Statistical outlier")
                if context['suspicious']:
                    detection_methods.append("Suspicious behavior")
                if context['logical']:
                    detection_methods.append("Logical anomaly")
                
                if detection_methods:
                    reasons[idx].append(f"Detection methods: {', '.join(detection_methods)}")
            
            # Check if values are outside normal ranges
            for column in df.columns:
                if column in self.normal_ranges and column in row and column not in ['anomaly_score', 'is_anomaly']:
                    lower, upper = self.normal_ranges[column]
                    if row[column] < lower:
                        reasons[idx].append(f"{column} unusually low: {row[column]:.2f}")
                    elif row[column] > upper:
                        reasons[idx].append(f"{column} unusually high: {row[column]:.2f}")
            
            # Mouse-specific anomalies
            if 'mouse_straightness' in row and row['mouse_straightness'] > 0.95:
                reasons[idx].append("Suspiciously straight mouse movement")
            
            if 'var_click_interval' in row and row['var_click_interval'] < 0.01:
                reasons[idx].append("Unnaturally consistent click timing")
            
            # Keyboard-specific anomalies
            if 'backspace_ratio' in row and row['backspace_ratio'] == 0 and 'keystrokes' in row and row['keystrokes'] > 20:
                reasons[idx].append("No backspaces used despite substantial typing")
            
            if 'typing_speed_wpm' in row and 'key_duration_variance' in row:
                if row['typing_speed_wpm'] > 100 and row['key_duration_variance'] < 0.01:
                    reasons[idx].append("Unusually fast typing with perfect rhythm")
            
            # Network-specific anomalies
            if 'outbound_to_inbound_ratio' in row and row['outbound_to_inbound_ratio'] > 5:
                reasons[idx].append("High outbound traffic with minimal inbound (potential data exfiltration)")
            
            # Time-based context
            if 'is_night' in row and row['is_night'] == 1:
                reasons[idx].append("Activity during unusual hours")
            
            # Add anomaly score for reference
            if 'anomaly_score' in row:
                reasons[idx].append(f"Anomaly score: {row['anomaly_score']:.2f}")
        
        return reasons

    def run_detection_loop(self, gui_callback=None):
        """Main detection loop that runs continuously"""
        while True:
            try:
                # Load current data
                df = self.load_data()
                
                if df is not None and not df.empty:
                    # Check if we have enough data and need to train/retrain the model
                    if len(df) >= INITIAL_TRAINING_ROWS and (
                        self.model is None or 
                        time.time() - self.last_training_time > RETRAINING_INTERVAL or
                        len(df) >= self.last_row_count * 1.2  # 20% more data
                    ):
                        self.train_model(df)
                        self.last_row_count = len(df)
                    
                    # Check only new rows if we've seen this file before
                    if self.last_row_count > 0 and len(df) > self.last_row_count:
                        new_rows = df.iloc[self.last_row_count:]
                        anomalies, reasons = self.detect_anomalies(new_rows)
                        self.last_row_count = len(df)
                    else:
                        # First run or no new data
                        if self.model is not None:
                            anomalies, reasons = self.detect_anomalies(df)
                        else:
                            anomalies, reasons = None, None
                    
                    # Handle anomaly alerts
                    if anomalies is not None and not anomalies.empty:
                        for idx, row in anomalies.iterrows():
                            if idx in reasons and reasons[idx]:
                                # Check if we've already alerted for similar anomalies recently
                                anomaly_type = self.categorize_anomaly(reasons[idx])
                                current_time = time.time()
                                
                                if (anomaly_type not in self.last_anomaly_time or 
                                    current_time - self.last_anomaly_time[anomaly_type] > self.anomaly_cooldown):
                                    
                                    self.last_anomaly_time[anomaly_type] = current_time
                                    message = f"Anomaly detected: {anomaly_type}\n\nDetails:\n"
                                    message += "\n".join(reasons[idx][:5])  # Show top 5 reasons
                                    
                                    logger.warning(f"ANOMALY: {message}")
                                    
                                    if gui_callback:
                                        gui_callback(message, anomaly_type)
            except Exception as e:
                logger.error(f"Error in detection loop: {e}")
            
            time.sleep(REFRESH_INTERVAL)

    def categorize_anomaly(self, reasons):
        """Categorize the anomaly based on the most significant reason"""
        # Keywords to look for in reasons
        keywords = {
            "Mouse Bot": ["mouse_speed", "mouse_angle", "mouse_acceleration", "mouse_jitter", "mouse_click", "mouse_straightness"],
            "Keyboard Bot": ["typing_speed", "key_hold", "key_interval", "backspace", "repeated_keys"],
            "Network Anomaly": ["network_traffic", "src_port", "dst_port", "outbound_to_inbound"],
            "System Resource Anomaly": ["cpu_usage", "ram_usage", "disk_usage"]
        }
        
        # Count occurrences of each category
        category_counts = {cat: 0 for cat in keywords}
        
        for reason in reasons:
            for category, terms in keywords.items():
                if any(term in reason for term in terms):
                    category_counts[category] += 1
        
        # Get the category with the most matches
        if any(category_counts.values()):
            primary_category = max(category_counts.items(), key=lambda x: x[1])[0]
            return primary_category
        else:
            return "Unknown Anomaly"

class BotDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Bot Activity Detector")
        self.root.geometry("800x600")
        self.root.configure(bg="#f0f0f0")
        
        # Set up the detector
        self.detector = BotDetector()
        
        # Create GUI elements
        self.setup_gui()
        
        # Start detector in a separate thread
        self.detector_thread = threading.Thread(target=self.detector.run_detection_loop, 
                                              args=(self.show_anomaly_alert,), 
                                              daemon=True)
        self.detector_thread.start()
        
        # Update log periodically
        self.root.after(1000, self.update_log)
    
    def setup_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Status indicators
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding=10)
        status_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.status_label = ttk.Label(status_frame, text="Monitoring: Waiting for data...")
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        self.model_status = ttk.Label(status_frame, text="Model: Not trained")
        self.model_status.grid(row=0, column=1, sticky=tk.E, padx=(50, 0))
        
        # Anomaly statistics
        stats_frame = ttk.LabelFrame(main_frame, text="Detection Statistics", padding=10)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.total_rows_label = ttk.Label(stats_frame, text="Total Records: 0")
        self.total_rows_label.grid(row=0, column=0, sticky=tk.W, padx=5)
        
        self.anomaly_count_label = ttk.Label(stats_frame, text="Anomalies Detected: 0")
        self.anomaly_count_label.grid(row=0, column=1, sticky=tk.W, padx=5)
        
        self.last_anomaly_label = ttk.Label(stats_frame, text="Last Anomaly: None")
        self.last_anomaly_label.grid(row=1, column=0, columnspan=2, sticky=tk.W, padx=5, pady=(5, 0))
        
        # Log display
        log_frame = ttk.LabelFrame(main_frame, text="Detection Log", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.log_text = tk.Text(log_frame, wrap=tk.WORD, width=70, height=20)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)
        
        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, padx=5, pady=10)
        
        ttk.Button(button_frame, text="Force Retrain", command=self.force_retrain).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Show Statistics", command=self.show_statistics).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Clear Log", command=self.clear_log).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.root.quit).pack(side=tk.RIGHT, padx=5)
        
        # Counters for stats
        self.anomaly_count = 0
        self.anomaly_types = {}
    
    def update_log(self):
        """Update log display with new entries"""
        try:
            df = self.detector.load_data()
            if df is not None:
                self.total_rows_label.config(text=f"Total Records: {len(df)}")
                self.status_label.config(text="Monitoring: Active")
                
                if self.detector.model is not None:
                    last_train = datetime.fromtimestamp(self.detector.last_training_time).strftime('%H:%M:%S')
                    self.model_status.config(text=f"Model: Trained at {last_train}")
        except Exception as e:
            logger.error(f"Error updating log: {e}")
        
        # Schedule next update
        self.root.after(2000, self.update_log)
    
    def show_anomaly_alert(self, message, anomaly_type):
        """Show popup alert for detected anomaly"""
        self.anomaly_count += 1
        self.anomaly_count_label.config(text=f"Anomalies Detected: {self.anomaly_count}")
        self.last_anomaly_label.config(text=f"Last Anomaly: {anomaly_type} at {datetime.now().strftime('%H:%M:%S')}")
        
        # Update anomaly type counts
        if anomaly_type in self.anomaly_types:
            self.anomaly_types[anomaly_type] += 1
        else:
            self.anomaly_types[anomaly_type] = 1
        
        # Add to log
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"\n[{timestamp}] {anomaly_type} detected!\n"
        log_entry += message + "\n" + "-" * 40
        
        self.log_text.insert(tk.END, log_entry)
        self.log_text.see(tk.END)  # Scroll to see the latest entry
        
        # Show popup
        messagebox.showwarning("Bot Anomaly Detected", message)
    
    def force_retrain(self):
        """Force model retraining"""
        df = self.detector.load_data()
        if df is not None and len(df) >= INITIAL_TRAINING_ROWS:
            success = self.detector.train_model(df)
            if success:
                self.log_text.insert(tk.END, f"\n[{datetime.now().strftime('%H:%M:%S')}] Model retrained successfully with {len(df)} records.\n")
                self.log_text.see(tk.END)
                messagebox.showinfo("Model Retrained", f"Model successfully retrained with {len(df)} records.")
            else:
                messagebox.showerror("Training Error", "Failed to retrain model. Check logs for details.")
        else:
            messagebox.showwarning("Insufficient Data", f"Need at least {INITIAL_TRAINING_ROWS} records to train the model.")
    
    def show_statistics(self):
        """Show statistics window with charts"""
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Bot Detection Statistics")
        stats_window.geometry("600x500")
        
        # Create a notebook for tabs
        notebook = ttk.Notebook(stats_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Summary tab
        summary_frame = ttk.Frame(notebook)
        notebook.add(summary_frame, text="Summary")
        
        # Summary stats