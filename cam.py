#!/usr/bin/env python3
"""
Multi-person face recognition system
Upload target person's photo, detects them among multiple people in camera
"""

import cv2
import torch
import numpy as np
from fix_inference import FixedFaceRecognizer
import time
import os
from collections import defaultdict

class MultiPersonFaceRecognition:
    """Detect specific person among multiple people"""
    
    def __init__(self, checkpoint_path='./checkpoints/best_model.pth', target_threshold=0.42):
        """
        Initialize multi-person recognition system
        
        Args:
            checkpoint_path: Path to trained model
            target_threshold: Similarity threshold for target person (0.40-0.50 recommended)
        """
        print("="*70)
        print("MULTI-PERSON FACE RECOGNITION SYSTEM")
        print("="*70)
        
        # Load model
        print("\n[1/3] Loading face recognition model...")
        self.recognizer = FixedFaceRecognizer(checkpoint_path)
        
        # Load face detector - using more robust detection
        print("[2/3] Loading face detector...")
        
        # Haar Cascade for speed
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_detector = cv2.CascadeClassifier(cascade_path)
        
        # Alternative: DNN face detector (more accurate but slower)
        try:
            modelFile = "res10_300x300_ssd_iter_140000.caffemodel"
            configFile = "deploy.prototxt.txt"
            if os.path.exists(modelFile) and os.path.exists(configFile):
                self.dnn_detector = cv2.dnn.readNetFromCaffe(configFile, modelFile)
                self.use_dnn = True
                print("    ✓ Using DNN detector (more accurate)")
            else:
                self.dnn_detector = None
                self.use_dnn = False
                print("    ✓ Using Haar Cascade detector")
        except:
            self.dnn_detector = None
            self.use_dnn = False
        
        self.target_threshold = target_threshold
        self.target_embeddings = []  # Multiple embeddings for same person
        self.target_name = "Target Person"
        
        # Tracking
        self.face_history = defaultdict(list)  # Track face positions over time
        self.recognition_buffer = defaultdict(list)  # Buffer recognition results
        
        print("[3/3] System ready!")
        print("="*70)
    
    def register_target_person(self, image_paths, name="Target Person"):
        """
        Register target person from one or multiple photos
        
        Args:
            image_paths: Single path or list of paths to target person's photos
            name: Name of target person
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        print(f"\n{'='*70}")
        print(f"REGISTERING TARGET PERSON: {name}")
        print(f"{'='*70}")
        
        self.target_embeddings = []
        successful = 0
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {image_path}")
            
            if not os.path.exists(image_path):
                print(f"  ❌ File not found")
                continue
            
            # Test if image can be read
            test_img = cv2.imread(image_path)
            if test_img is None:
                print(f"  ❌ Could not read image: {image_path}")
                print(f"     Try: Convert to JPG/PNG, check file permissions")
                continue
            
            try:
                # Get embedding
                embedding = self.recognizer.get_embedding(image_path)
                self.target_embeddings.append(embedding)
                successful += 1
                print(f"  ✓ Embedding extracted")
                
            except Exception as e:
                print(f"  ❌ Failed: {e}")
        
        if successful == 0:
            raise ValueError("Failed to register target person - no valid images")
        
        self.target_name = name
        
        print(f"\n{'='*70}")
        print(f"✓ TARGET REGISTERED: {name}")
        print(f"  - Successfully processed: {successful}/{len(image_paths)} images")
        print(f"  - Embeddings stored: {len(self.target_embeddings)}")
        print(f"  - Recognition threshold: {self.target_threshold}")
        print(f"{'='*70}")
    
    def detect_faces_haar(self, frame):
        """Detect faces using Haar Cascade (fast)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.05,  # More sensitive
            minNeighbors=4,    # Less strict
            minSize=(40, 40),  # Smaller minimum
            maxSize=(300, 300)
        )
        
        return faces
    
    def detect_faces_dnn(self, frame):
        """Detect faces using DNN (more accurate)"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        self.dnn_detector.setInput(blob)
        detections = self.dnn_detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > 0.5:  # Confidence threshold
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                
                # Convert to x, y, w, h format
                faces.append([x1, y1, x2-x1, y2-y1])
        
        return np.array(faces)
    
    def detect_faces(self, frame):
        """Detect all faces in frame"""
        if self.use_dnn:
            return self.detect_faces_dnn(frame)
        else:
            return self.detect_faces_haar(frame)
    
    def get_face_embedding(self, frame, bbox):
        """Extract face embedding from bounding box"""
        x, y, w, h = bbox
        
        # Add padding
        pad = 40
        y1 = max(0, y - pad)
        y2 = min(frame.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(frame.shape[1], x + w + pad)
        
        face_img = frame[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return None
        
        # Save temporarily
        temp_path = '/tmp/temp_face_detection.jpg'
        cv2.imwrite(temp_path, face_img)
        
        try:
            embedding = self.recognizer.get_embedding(temp_path)
            return embedding
        except Exception as e:
            return None
    
    def is_target_person(self, embedding):
        """
        Check if embedding matches target person
        Uses multiple target embeddings for robustness
        
        Returns:
            (is_target, max_similarity, avg_similarity)
        """
        if not self.target_embeddings:
            return False, 0.0, 0.0
        
        similarities = []
        
        for target_emb in self.target_embeddings:
            similarity = np.dot(
                embedding.flatten(),
                target_emb.flatten()
            )
            similarities.append(similarity)
        
        max_sim = max(similarities)
        avg_sim = np.mean(similarities)
        
        # Use average for decision (more robust)
        is_target = avg_sim >= self.target_threshold
        
        return is_target, max_sim, avg_sim
    
    def smooth_recognition(self, face_id, is_target):
        """
        Smooth recognition over time to reduce flickering
        
        Args:
            face_id: Identifier for this face position
            is_target: Current frame recognition result
        
        Returns:
            Smoothed is_target decision
        """
        # Add to buffer
        self.recognition_buffer[face_id].append(is_target)
        
        # Keep only last 5 frames
        if len(self.recognition_buffer[face_id]) > 5:
            self.recognition_buffer[face_id].pop(0)
        
        # Decision based on majority voting
        target_count = sum(self.recognition_buffer[face_id])
        total_count = len(self.recognition_buffer[face_id])
        
        return target_count / total_count >= 0.6  # 60% threshold
    
    def get_face_id(self, bbox):
        """Generate face ID based on position"""
        x, y, w, h = bbox
        cx = x + w//2
        cy = y + h//2
        return f"{cx//50}_{cy//50}"  # Grid-based ID
    
    def draw_detection(self, frame, bbox, is_target, similarity, label_text=None):
        """
        Draw bounding box and label for detected face
        
        Args:
            frame: Image frame
            bbox: Bounding box (x, y, w, h)
            is_target: Whether this is the target person
            similarity: Similarity score
            label_text: Optional custom label
        """
        x, y, w, h = bbox
        
        if is_target:
            # Green for target person
            color = (0, 255, 0)
            thickness = 4
            label = label_text or f"{self.target_name} ({similarity*100:.1f}%)"
        else:
            # Red for other people
            color = (0, 0, 255)
            thickness = 2
            label = f"Person ({similarity*100:.1f}%)"
        
        # Draw main rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)
        
        # Draw corner markers for target
        if is_target:
            corner_length = 20
            corner_thickness = 4
            
            # Top-left
            cv2.line(frame, (x, y), (x + corner_length, y), color, corner_thickness)
            cv2.line(frame, (x, y), (x, y + corner_length), color, corner_thickness)
            
            # Top-right
            cv2.line(frame, (x+w, y), (x+w - corner_length, y), color, corner_thickness)
            cv2.line(frame, (x+w, y), (x+w, y + corner_length), color, corner_thickness)
            
            # Bottom-left
            cv2.line(frame, (x, y+h), (x + corner_length, y+h), color, corner_thickness)
            cv2.line(frame, (x, y+h), (x, y+h - corner_length), color, corner_thickness)
            
            # Bottom-right
            cv2.line(frame, (x+w, y+h), (x+w - corner_length, y+h), color, corner_thickness)
            cv2.line(frame, (x+w, y+h), (x+w, y+h - corner_length), color, corner_thickness)
        
        # Draw label background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7 if is_target else 0.5
        font_thickness = 2
        
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        
        # Label position
        label_y = y - 10 if y > 40 else y + h + 25
        
        # Background rectangle
        cv2.rectangle(
            frame,
            (x, label_y - text_height - 10),
            (x + text_width + 10, label_y + 5),
            color,
            -1
        )
        
        # Text
        cv2.putText(
            frame,
            label,
            (x + 5, label_y - 5),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )
        
        # Draw crosshair on target
        if is_target:
            center_x = x + w//2
            center_y = y + h//2
            crosshair_size = 15
            
            cv2.line(
                frame,
                (center_x - crosshair_size, center_y),
                (center_x + crosshair_size, center_y),
                color,
                2
            )
            cv2.line(
                frame,
                (center_x, center_y - crosshair_size),
                (center_x, center_y + crosshair_size),
                color,
                2
            )
    
    def run_camera(self, camera_id=0, show_all_faces=True):
        """
        Run camera with multi-person face recognition
        
        Args:
            camera_id: Camera device ID
            show_all_faces: Whether to show bounding boxes for all faces or just target
        """
        if not self.target_embeddings:
            print("\n⚠️  WARNING: No target person registered!")
            print("   Please register a target person first.")
            return
        
        print("\n" + "="*70)
        print("STARTING MULTI-PERSON CAMERA RECOGNITION")
        print("="*70)
        print(f"\nTarget: {self.target_name}")
        print(f"Threshold: {self.target_threshold}")
        print(f"Show all faces: {show_all_faces}")
        
        # Open camera
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open camera {camera_id}")
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Higher resolution
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\n✓ Camera opened")
        print(f"  Resolution: {actual_width}x{actual_height}")
        
        print("\n" + "-"*70)
        print("CONTROLS:")
        print("  'q' or ESC - Quit")
        print("  's' - Save current frame")
        print("  't' - Toggle show all faces")
        print("  '+' / '-' - Adjust threshold")
        print("-"*70)
        
        fps_start = time.time()
        frame_count = 0
        fps = 0
        
        target_detected_frames = 0
        total_frames = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("\n[ERROR] Failed to read frame")
                    break
                
                # Mirror effect
                frame = cv2.flip(frame, 1)
                display_frame = frame.copy()
                
                total_frames += 1
                target_found = False
                
                # Detect all faces
                faces = self.detect_faces(frame)
                
                print(f"\r[INFO] Detected {len(faces)} face(s)", end="", flush=True)
                
                # Process each face
                for bbox in faces:
                    x, y, w, h = bbox
                    
                    # Get embedding
                    embedding = self.get_face_embedding(frame, bbox)
                    
                    if embedding is not None:
                        # Check if target person
                        is_target, max_sim, avg_sim = self.is_target_person(embedding)
                        
                        # Apply smoothing
                        face_id = self.get_face_id(bbox)
                        is_target_smooth = self.smooth_recognition(face_id, is_target)
                        
                        if is_target_smooth:
                            target_found = True
                            target_detected_frames += 1
                        
                        # Draw detection
                        if show_all_faces or is_target_smooth:
                            self.draw_detection(
                                display_frame,
                                bbox,
                                is_target_smooth,
                                avg_sim
                            )
                
                # Calculate FPS
                frame_count += 1
                if frame_count >= 30:
                    fps = 30 / (time.time() - fps_start)
                    fps_start = time.time()
                    frame_count = 0
                
                # Draw status overlay
                overlay = display_frame.copy()
                
                # Status box
                status_height = 120
                cv2.rectangle(overlay, (0, 0), (400, status_height), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
                
                # Status text
                status_color = (0, 255, 0) if target_found else (0, 0, 255)
                status_text = f"TARGET: {'DETECTED' if target_found else 'NOT FOUND'}"
                
                cv2.putText(display_frame, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                cv2.putText(display_frame, f"Faces: {len(faces)}", (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                cv2.putText(display_frame, f"Threshold: {self.target_threshold:.2f}", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Instructions
                cv2.putText(display_frame, "Press 'q' to quit | 's' to save | 't' to toggle",
                           (10, display_frame.shape[0] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Show frame
                cv2.imshow('Multi-Person Face Recognition', display_frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    break
                
                elif key == ord('s'):
                    filename = f"capture_{int(time.time())}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f"\n[INFO] Saved: {filename}")
                
                elif key == ord('t'):
                    show_all_faces = not show_all_faces
                    print(f"\n[INFO] Show all faces: {show_all_faces}")
                
                elif key == ord('+') or key == ord('='):
                    self.target_threshold = min(0.7, self.target_threshold + 0.05)
                    print(f"\n[INFO] Threshold increased to: {self.target_threshold:.2f}")
                
                elif key == ord('-') or key == ord('_'):
                    self.target_threshold = max(0.2, self.target_threshold - 0.05)
                    print(f"\n[INFO] Threshold decreased to: {self.target_threshold:.2f}")
        
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            # Statistics
            detection_rate = (target_detected_frames / total_frames * 100) if total_frames > 0 else 0
            
            print("\n\n" + "="*70)
            print("SESSION STATISTICS")
            print("="*70)
            print(f"Total frames processed: {total_frames}")
            print(f"Target detected in: {target_detected_frames} frames")
            print(f"Detection rate: {detection_rate:.1f}%")
            print("="*70)
            
            cap.release()
            cv2.destroyAllWindows()
            print("\n[INFO] Camera closed")


def main():
    """Main function"""
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║        MULTI-PERSON FACE RECOGNITION SYSTEM                    ║
    ║                                                                ║
    ║  Upload your photo → System detects YOU among multiple people  ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize system
    print("\n[INFO] Initializing system...")
    
    try:
        system = MultiPersonFaceRecognition(
            checkpoint_path='./checkpoints/best_model.pth',
            target_threshold=0.42  # Adjust this: 0.40-0.50
        )
    except Exception as e:
        print(f"\n❌ ERROR: Failed to initialize: {e}")
        print("\nMake sure:")
        print("  1. Model exists at ./checkpoints/best_model.pth")
        print("  2. All dependencies are installed")
        return
    
    # Register target person
    print("\n" + "="*70)
    print("REGISTER TARGET PERSON")
    print("="*70)
    print("\nYou can provide:")
    print("  - Single photo: path/to/your/photo.jpg")
    print("  - Multiple photos: photo1.jpg,photo2.jpg,photo3.jpg")
    print("  (Multiple photos = more accurate recognition)")
    
    while True:
        image_input = input("\nEnter image path(s): ").strip()
        
        if not image_input:
            print("❌ No image path provided")
            continue
        
        # Parse input
        if ',' in image_input:
            image_paths = [p.strip() for p in image_input.split(',')]
        else:
            image_paths = [image_input]
        
        # Check if files exist
        valid_paths = []
        for path in image_paths:
            if os.path.exists(path):
                valid_paths.append(path)
            else:
                print(f"⚠️  File not found: {path}")
        
        if not valid_paths:
            print("❌ No valid image files found")
            continue
        
        # Get name
        name = input("Enter your name: ").strip() or "Target Person"
        
        # Register
        try:
            system.register_target_person(valid_paths, name)
            break
        except Exception as e:
            print(f"❌ Registration failed: {e}")
            retry = input("Try again? (y/n): ").strip().lower()
            if retry != 'y':
                return
    
    # Start camera
    print("\n[INFO] Starting camera recognition...")
    print("[INFO] The system will detect YOU among multiple people")
    print("[INFO] Green box = YOU, Red box = Others")
    
    input("\nPress ENTER to start camera...")
    
    try:
        system.run_camera(
            camera_id=0,
            show_all_faces=True  # Show all detected faces
        )
    except Exception as e:
        print(f"\n❌ ERROR: {e}")


if __name__ == "__main__":
    main()