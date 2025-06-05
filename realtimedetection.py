import tkinter as tk
from tkinter import messagebox, ttk
import cv2
from PIL import Image, ImageTk, ImageGrab
import time
import json
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tensorflow.keras.models import model_from_json # type: ignore # type: ignore
from keras.models import Sequential # type: ignore
from keras.saving import get_custom_objects # type: ignore
from datetime import datetime
import numpy as np
import webbrowser # Import the webbrowser module

# Load Model
get_custom_objects().update({'Sequential': Sequential})

try:
    with open("facialemotionmodel.json", "r") as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json, custom_objects={'Sequential': Sequential})
    model.load_weights("facialemotionmodel.h5")
    model_loaded = True
except Exception as e:
    print(f"Error loading model: {e}")
    model_loaded = False
    model = None

# Load Face Detection Cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file) # Corrected variable name
face_cascade_loaded = face_cascade is not None and not face_cascade.empty()
if not face_cascade_loaded:
    print("Error loading face cascade classifier.")

# Load Recommendations
try:
    with open("recommendations.json", "r") as file:
        recommendations = json.load(file)
except FileNotFoundError:
    print("recommendations.json not found. Using empty recommendations.")
    recommendations = {}
except json.JSONDecodeError:
    print("Error decoding recommendations.json. Using empty recommendations.")
    recommendations = {}

# Emojis for emotions
emotion_emojis = {
    'angry': '😡',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😄',
    'neutral': '😐',
    'sad': '😢',
    'surprise': '😲'
}

labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Detection Application")
        self.root.geometry("1250x700")
        self.root.configure(bg='#f0f0f0')

        self.video_capture = None
        self.running = False
        self.progress_value = 0
        self.emotion_counts = {label: 0 for label in labels.values()}
        self.captured_image = None
        self.current_frame = None
        self.dominant_emotion_during_detection = "Detecting..."
        self.current_recommendations = {} # Store current recommendations

        self.build_left_panel()
        self.build_right_panel() # This is where the right panel structure is built
        self.update_camera_feed()

    def build_left_panel(self):
        left_frame = tk.Frame(self.root, bg="#ffffff", bd=5, relief="ridge", width=450)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        left_frame.grid_propagate(False)

        self.photo_label = tk.Label(left_frame, bg="#e0f7fa", relief="solid", bd=3)
        self.photo_label.pack(side="top", pady=15)

        tk.Button(left_frame, text="Capture Photo", command=self.capture_user_photo, bg="#007acc", fg="white", font=("Arial", 10, "bold")).pack(pady=8)

        # Changed color of the User Information heading
        tk.Label(left_frame, text="User Information", font=("Arial", 16, "bold"), bg="#ffffff", fg="#e67e22").pack(pady=15) # Changed fg to orange

        self.name_var = tk.StringVar()
        self.age_var = tk.StringVar()
        self.email_var = tk.StringVar()
        self.gender_var = tk.StringVar(value="Male")

        for label, var in [("Name", self.name_var), ("Age", self.age_var), ("Email", self.email_var)]:
            tk.Label(left_frame, text=label, bg="#ffffff", fg="#555555").pack(anchor='w', padx=15)
            tk.Entry(left_frame, textvariable=var, bd=2, relief="groove").pack(fill='x', padx=15, pady=5)

        tk.Label(left_frame, text="Gender", bg="#ffffff", fg="#555555").pack(anchor='w', padx=15, pady=(10, 0))

        # Aesthetic Radio Buttons using ttk
        gender_style = ttk.Style()
        gender_style.theme_use("clam") # Use clam theme for more customization
        gender_style.configure("Gender.TRadiobutton",
                                background="#ffffff",
                                foreground="#555555",
                                font=("Arial", 10),
                                indicatorcolor="#cccccc", # Default indicator color
                                indicatorrelief="flat",
                                padding=(5, 2))

        gender_style.map("Gender.TRadiobutton",
                         background=[('active', '#e0e0e0'), ('selected', '#ffffff')],
                         foreground=[('active', '#333333')],
                         indicatorcolor=[('selected', '#007acc')]) # Color when selected

        for gender in ["Male", "Female", "Other"]:
            ttk.Radiobutton(left_frame, text=gender, variable=self.gender_var, value=gender, style="Gender.TRadiobutton").pack(anchor='w', padx=25)


        style = ttk.Style()
        style.theme_use("clam")
        style.configure("green.Horizontal.TProgressbar",
                        troughcolor='#dddddd',
                        bordercolor='#cccccc',
                        background='#28a745',
                        lightcolor='#34d35e',
                        darkcolor='#1e7e34')

        self.progress_label = tk.Label(left_frame, text="Progress: 0%", font=("Arial", 12), bg="#ffffff", fg="#333333")
        self.progress_label.pack(pady=10)

        self.progress = ttk.Progressbar(left_frame, orient='horizontal', length=200, mode='determinate', style="green.Horizontal.TProgressbar")
        self.progress.pack(pady=5)

        start_btn = tk.Button(left_frame, text="Start Detection", command=self.start_analysis, bg='#007bff', fg='white', font=("Arial", 12, "bold"), relief="raised")
        start_btn.pack(pady=15)
        self.add_hover_effect(start_btn, '#0056b3')

    def build_right_panel(self):
        # This frame holds the camera feed during detection OR the results panel
        self.right_content_frame = tk.Frame(self.root, bg='#f0f0f0')
        self.right_content_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.right_content_frame.grid_columnconfigure(0, weight=1)
        self.right_content_frame.grid_rowconfigure(0, weight=1)

        # Frame to hold the camera feed during detection
        self.camera_container = tk.Frame(self.right_content_frame, bg='#cccccc', bd=5, relief="sunken")
        self.camera_container.grid(row=0, column=0, sticky="nsew") # Initially show camera
        self.camera_container.grid_columnconfigure(0, weight=1)
        self.camera_container.grid_rowconfigure(0, weight=1)
        self.camera_container.grid_rowconfigure(1, weight=0)

        self.camera_label = tk.Label(self.camera_container, bg='#333333')
        self.camera_label.grid(row=0, column=0, sticky="nsew")

        self.current_emotion_display = tk.Label(self.camera_container, text="Detection Status: Idle", font=("Arial", 14, "bold"), bg="#e9ecef", fg="#333333", pady=5)
        self.current_emotion_display.grid(row=1, column=0, sticky="ew")

        # --- Results Panel (Initially hidden) ---
        self.results_panel = tk.Frame(self.right_content_frame, bg='#ffffff', bd=5, relief="ridge", padx=15, pady=15)
        # Note: We will grid this later in display_results

        # Configure the grid within the results_panel for two main sections
        self.results_panel.grid_columnconfigure(0, weight=1) # User Info/Recommendations column
        self.results_panel.grid_columnconfigure(1, weight=1) # Graph column
        self.results_panel.grid_rowconfigure(0, weight=1) # Row for the two main sections

        # --- User Info and Recommendations Section (Left part of results_panel) ---
        self.user_info_recommendations_frame = tk.Frame(self.results_panel, bg='#e9ecef', bd=3, relief="groove", padx=15, pady=15)
        self.user_info_recommendations_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10) # Placed in results_panel
        self.user_info_recommendations_frame.grid_columnconfigure(0, weight=1) # Make inner column expandable

        # Changed color of the User Details heading in the results panel
        tk.Label(self.user_info_recommendations_frame, text="👤 User Details", font=("Arial", 18, "bold"), bg="#e9ecef", fg="#e67e22").pack(pady=(0, 10)) # Changed fg to orange

        # Labels for User Info Details with Symbols (will be updated in display_results)
        self.user_name_label = tk.Label(self.user_info_recommendations_frame, text="👤 Name: ", font=("Arial", 14), bg='#e9ecef', fg="#333333", wraplength=400, justify="left")
        self.user_name_label.pack(pady=(0, 5), anchor='w')

        self.user_age_label = tk.Label(self.user_info_recommendations_frame, text="🎂 Age: ", font=("Arial", 14), bg='#e9ecef', fg="#333333", wraplength=400, justify="left")
        self.user_age_label.pack(pady=(0, 5), anchor='w')

        self.user_email_label = tk.Label(self.user_info_recommendations_frame, text="✉️ Email: ", font=("Arial", 14), bg='#e9ecef', fg="#333333", wraplength=400, justify="left")
        self.user_email_label.pack(pady=(0, 5), anchor='w')

        self.user_gender_label = tk.Label(self.user_info_recommendations_frame, text="🚻 Gender: ", font=("Arial", 14), bg='#e9ecef', fg="#333333", wraplength=400, justify="left")
        self.user_gender_label.pack(pady=(0, 15), anchor='w') # More space before emotion

        # --- Emotion and Recommendation Display Labels ---
        # Heading for detected emotion
        self.detected_emotion_heading_label = tk.Label(self.user_info_recommendations_frame, text="Overall Detected Emotion:", font=("Arial", 16, "bold"), bg='#e9ecef', fg="#28a745")
        self.detected_emotion_heading_label.pack(pady=(10, 5), anchor='w') # Add space below heading

        # Label for the emotion name (will be updated, now bold with emoji)
        self.dominant_emotion_label = tk.Label(self.user_info_recommendations_frame, text="", font=("Arial", 18, "bold italic"), bg='#e9ecef', fg="#0056b3")
        self.dominant_emotion_label.pack(pady=(0, 10), anchor='w') # Space before joke

        # Recommendation labels (moved out of the recommendation_panel frame)

        # Joke label (bold medium size with emoji)
        self.rec_joke_label = tk.Label(self.user_info_recommendations_frame, text="😂 Joke: Loading...", font=("Arial", 14, "bold"), bg="#e9ecef", fg="#555555", wraplength=350, justify="left")
        self.rec_joke_label.pack(pady=(5, 2), anchor='w', padx=5) # Added top padding

        # Song and Video labels (regular font with emojis, will be clickable)
        self.rec_song_label = tk.Label(self.user_info_recommendations_frame, text="🎵 Song: Loading...", bg="#e9ecef", fg="#007acc", wraplength=350, justify="left", font=("Arial", 12, "underline"), cursor="hand2") # Added underline and cursor
        self.rec_song_label.pack(pady=2, anchor='w', padx=5)
        self.rec_song_label.bind("<Button-1>", lambda e: self.open_link('song')) # Bind click event

        self.rec_video_label = tk.Label(self.user_info_recommendations_frame, text="📺 Video: Loading...", bg="#e9ecef", fg="#007acc", wraplength=350, justify="left", font=("Arial", 12, "underline"), cursor="hand2") # Added underline and cursor
        self.rec_video_label.pack(pady=2, anchor='w', padx=5)
        self.rec_video_label.bind("<Button-1>", lambda e: self.open_link('video')) # Bind click event


        # --- Graph Section (Right part of results_panel) ---
        self.graph_frame = tk.Frame(self.results_panel, bg='#ffffff', bd=3, relief="groove", padx=15, pady=15)
        self.graph_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10) # Placed in results_panel


        # --- Save Result Button (Below the two main sections in results_panel) ---
        self.save_result_btn = tk.Button(self.results_panel, text="Save Application Screenshot", command=self.save_result, bg='#28a745', fg='white', font=("Arial", 12, "bold"), relief="raised")
        self.add_hover_effect(self.save_result_btn, '#218838')
        self.save_result_btn.grid(row=1, column=0, columnspan=2, pady=10) # Span across both columns

    def add_hover_effect(self, button, hover_color):
        button.bind("<Enter>", lambda e: button.config(bg=hover_color))
        button.bind("<Leave>", lambda e: button.config(bg=button['bg']))

    def capture_user_photo(self):
        if self.current_frame is not None:
            self.captured_image = self.current_frame.copy()
            # Convert the captured frame (BGR) to RGB for PIL
            rgb_img = cv2.cvtColor(self.captured_image, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb_img).resize((100, 100))
            imgtk = ImageTk.PhotoImage(img_pil)
            self.photo_label.configure(image=imgtk)
            self.photo_label.image = imgtk # Keep a reference!

    def update_camera_feed(self):
        if self.video_capture is None or not self.video_capture.isOpened():
            self.video_capture = cv2.VideoCapture(0)
            if self.video_capture is None or not self.video_capture.isOpened():
                imgtk = ImageTk.PhotoImage(Image.new('RGB', (640, 480), color = 'red'))
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
                self.current_emotion_display.config(text="Camera not available", fg="red")
                self.root.after(1000, self.update_camera_feed)
                return

        ret, frame = self.video_capture.read()
        if ret:
            self.current_frame = frame.copy()

            if self.running and model_loaded and face_cascade_loaded:
                frame_with_detections = frame.copy()
                gray = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                current_frame_emotions = []

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame_with_detections, (x, y), (x+w, y+h), (255, 0, 0), 2)

                    roi = gray[y:y + h, x:x + w]
                    if roi.shape[0] > 0 and roi.shape[1] > 0:
                        try:
                            roi = cv2.resize(roi, (48, 48)).astype("float") / 255.0
                            roi = roi.reshape(1, 48, 48, 1)
                            prediction = model.predict(roi, verbose=0)
                            emotion = labels[prediction.argmax()]
                            self.emotion_counts[emotion] += 1
                            current_frame_emotions.append(emotion)

                            # Add emotion text to the frame for display
                            cv2.putText(frame_with_detections, emotion.capitalize(), (x, y-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
                        except Exception as e:
                            print(f"Error processing ROI: {e}")

                if current_frame_emotions:
                    dominant_in_frame = max(set(current_frame_emotions), key=current_frame_emotions.count)
                    self.dominant_emotion_during_detection = dominant_in_frame.capitalize()
                else:
                    self.dominant_emotion_during_detection = "No face detected"

                self.current_emotion_display.config(text=f"Current Emotion: {self.dominant_emotion_during_detection}", fg="#333333")

                frame_display = frame_with_detections
            else:
                frame_display = frame
                if not model_loaded or not face_cascade_loaded:
                     self.current_emotion_display.config(text="Detection Status: Model/Cascade not loaded", fg="orange")
                else:
                    self.current_emotion_display.config(text="Detection Status: Idle", fg="#333333")


            rgb_frame = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb_frame)

            frame_width = self.camera_label.winfo_width()
            frame_height = self.camera_label.winfo_height()

            if frame_width > 0 and frame_height > 0:
                imgtk = ImageTk.PhotoImage(image=img.resize((frame_width, frame_height)))
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
            else:
                 imgtk = ImageTk.PhotoImage(image=img.resize((640, 480)))
                 self.camera_label.configure(image=imgtk)
                 self.camera_label.image = imgtk


        self.root.after(10, self.update_camera_feed)

    def start_analysis(self):
        if not model_loaded:
            messagebox.showerror("Model Error", "Emotion detection model could not be loaded.")
            return
        if not face_cascade_loaded:
             messagebox.showerror("Cascade Error", "Face detection cascade could not be loaded.")
             return

        if self.video_capture is None or not self.video_capture.isOpened():
            self.video_capture = cv2.VideoCapture(0)
            if self.video_capture is None or not self.video_capture.isOpened():
                 messagebox.showerror("Camera Error", "Could not open camera.")
                 return

        # Hide the results panel and show the camera container
        self.results_panel.grid_forget()
        self.camera_container.grid(row=0, column=0, sticky="nsew")


        self.start_time = time.time()
        self.progress['value'] = 0
        self.progress_label.config(text="Progress: 0%")
        self.running = True
        self.emotion_counts = {label: 0 for label in labels.values()}
        self.dominant_emotion_during_detection = "Detecting..."
        self.update_progress()

    def update_progress(self):
        if self.running:
            elapsed = time.time() - self.start_time
            detection_duration = 60 # 60 seconds detection
            progress_value = min((elapsed / detection_duration) * 100, 100)
            self.progress['value'] = progress_value
            self.progress_label.config(text=f"Progress: {int(progress_value)}%")
            self.root.update_idletasks()

            if progress_value < 100:
                self.root.after(1000, self.update_progress)
            else:
                self.running = False
                self.display_results()

    def display_results(self):
        # Release camera only if it was opened by start_analysis
        if self.video_capture and self.video_capture.isOpened():
             # Check if the camera is actively being used for detection
             # This is a simplified check, you might need a more robust flag
             if not self.running: # If running is False, it means detection just finished
                 self.video_capture.release()
                 self.video_capture = None

        # Hide the camera container and show the results panel
        self.camera_container.grid_forget()
        self.results_panel.grid(row=0, column=0, sticky="nsew") # Show the results panel

        # The sub-frames within results_panel are already gridded in build_right_panel

        dominant_emotion = max(self.emotion_counts, key=self.emotion_counts.get) if self.emotion_counts and max(self.emotion_counts.values()) > 0 else "Neutral/Undetermined"

        name = self.name_var.get()
        gender = self.gender_var.get()
        age = self.age_var.get()
        email = self.email_var.get() # Get email

        # --- Update User Info Labels with Symbols ---
        self.user_name_label.config(text=f"👤 Name: {name}")
        self.user_age_label.config(text=f"🎂 Age: {age}")
        self.user_email_label.config(text=f"✉️ Email: {email}") # Update email label
        self.user_gender_label.config(text=f"🚻 Gender: {gender}")

        # --- Update Emotion and Recommendation Labels ---
        self.detected_emotion_heading_label.config(text="Overall Detected Emotion:") # Ensure heading is correct

        # Get the emoji for the dominant emotion, default to neutral emoji if not found
        emotion_emoji = emotion_emojis.get(dominant_emotion.lower(), emotion_emojis['neutral'])

        # Update emotion label with emoji and make it bold
        self.dominant_emotion_label.config(text=f"{dominant_emotion.capitalize()} {emotion_emoji}", font=("Arial", 18, "bold italic"))


        # Get recommendations for the dominant emotion and store them
        rec_key = dominant_emotion.lower() if dominant_emotion.lower() in recommendations else 'neutral'
        self.current_recommendations = recommendations.get(rec_key, {})

        # Update recommendation labels
        # Joke label (bold medium size with emoji)
        self.rec_joke_label.config(text="😂 Joke: " + self.current_recommendations.get('joke', 'N/A'))

        # Song and Video labels (regular font with emojis, now clickable)
        song_text = self.current_recommendations.get('song', 'N/A')
        video_text = self.current_recommendations.get('video', 'N/A')

        # Only make them clickable if there's an actual URL (not 'N/A')
        if song_text != 'N/A':
             self.rec_song_label.config(text="🎵 Song: " + song_text, fg="#007acc", cursor="hand2", font=("Arial", 12, "underline"))
             self.rec_song_label.bind("<Button-1>", lambda e: self.open_link('song'))
        else:
             self.rec_song_label.config(text="🎵 Song: N/A", fg="#555555", cursor="", font=("Arial", 12, "normal"))
             self.rec_song_label.unbind("<Button-1>") # Remove binding if no link

        if video_text != 'N/A':
            self.rec_video_label.config(text="📺 Video: " + video_text, fg="#007acc", cursor="hand2", font=("Arial", 12, "underline"))
            self.rec_video_label.bind("<Button-1>", lambda e: self.open_link('video'))
        else:
            self.rec_video_label.config(text="📺 Video: N/A", fg="#555555", cursor="", font=("Arial", 12, "normal"))
            self.rec_video_label.unbind("<Button-1>") # Remove binding if no link


        self.plot_emotion_graph()

    def open_link(self, link_type):
        """Opens the song or video link in the default web browser."""
        url = self.current_recommendations.get(link_type)
        if url and url != 'N/A':
            try:
                webbrowser.open_new_tab(url)
            except Exception as e:
                messagebox.showerror("Link Error", f"Could not open link: {e}")
        elif url == 'N/A':
             messagebox.showinfo("No Link", f"No {link_type} link available for this emotion.")


    def plot_emotion_graph(self):
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(6, 3), facecolor='#ffffff')
        fig.patch.set_facecolor('#ffffff')

        emotions = list(self.emotion_counts.keys())
        counts = list(self.emotion_counts.values())

        all_labels = list(labels.values())
        sorted_emotions = sorted(all_labels)
        sorted_counts = [self.emotion_counts.get(e, 0) for e in sorted_emotions]

        colors = ['#ff6347', '#4682b4', '#9acd32', '#ffd700', '#a9a9a9', '#6a5acd', '#ff7f50']
        color_map = {label: color for label, color in zip(labels.values(), colors)}
        sorted_colors = [color_map[e] for e in sorted_emotions]

        bars = ax.barh(sorted_emotions, sorted_counts, color=sorted_colors, edgecolor='#333333', height=0.6)

        for bar in bars:
            width = bar.get_width()
            ax.annotate(f'{width}', xy=(width, bar.get_y() + bar.get_height() / 2),
                        xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=10, color='#333333')

        ax.set_title("Emotion Frequency Over Time", fontsize=14, color="#333333", pad=15)
        ax.set_xlabel("Total Count During Detection", fontsize=12, color="#555555")
        ax.set_ylabel("Emotion", fontsize=12, color="#555555")
        ax.tick_params(axis='x', colors='#555555')
        ax.tick_params(axis='y', colors='#555555')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.grid(axis='x', linestyle='--', alpha=0.6, color='#dddddd')
        ax.set_xlim(left=0)

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
     
    def save_result(self):
        """Save a screenshot of the entire application window as PNG"""
        # Ensure all UI updates are processed
        self.root.update_idletasks()
        
        # Get the coordinates of the entire window
        x = self.root.winfo_rootx()
        y = self.root.winfo_rooty()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        
        # Generate filename with timestamp
        ts_name = self.name_var.get().replace(" ", "_") or "user"
        ts_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"emotion_detection_{ts_name}_{ts_time}.png"
        
        try:
            # Capture the entire window
            img = ImageGrab.grab(bbox=(x, y, x + width, y + height))
            img.save(filename)
            messagebox.showinfo("Saved", f"Full application screenshot saved as {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Could not save screenshot: {e}")


    def on_closing(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            if self.video_capture and self.video_capture.isOpened():
                self.video_capture.release()
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
