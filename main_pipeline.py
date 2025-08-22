from fc_extract import extract_keyframes

video = r"D:\DF\addknoverp.mp4"
frame_output_folder = r"D:\DF\trial"

predictor_path = r"D:\deepf filna\test_train\shape_predictor_68_face_landmarks.dat"
frame_paths = extract_keyframes(video, frame_output_folder)

if not frame_paths:
    print("❌ Frame extraction failed")
else:
    print(f"✅ Extracted {len(frame_paths)} frames")


# main_pipeline.py

from retinaface_crop import crop_faces_with_retinaface_single, initialize_retinaface

# Initialize once and reuse the model
app = initialize_retinaface()

# Path to the folder with frames of a single video
video_frames_path = r"D:\DF\trial"

# Crop faces
crop_faces_with_retinaface_single(video_frames_path, app)

import os
from blink_detector import BlinkDetector

blink_extractor = BlinkDetector(predictor_path)
try:
    blinks = blink_extractor.detect_blinks(video)
    label = blink_extractor.get_label_from_path(video)
    print(f"👁️  {os.path.basename(video)} | Blinks: {blinks} ")
except Exception as e:
    print(f"❌ Error processing video: {e}")

from skintone import compute_skin_tone_variation_single

variation_score = compute_skin_tone_variation_single(r"D:\DF\trial")
print(f"🎨 Skin tone variation score: {variation_score:.4f}")


from glcm_features import extract_glcm_std_features

video_frames_path = r"D:\DF\trial"

# Extract GLCM features
glcm_results = extract_glcm_std_features(video_frames_path)

print(f"🟠 Contrast_STD: {glcm_results['contrast_std']}")
print(f"🔵 Correlation_STD: {glcm_results['correlation_std']}")



from interpupil_feature import extract_interpupil_std

# Path to frames of a single video
video_frames_path = r"D:\DF\trial"

# Compute interpupil distance STD
std_dev = extract_interpupil_std(video_frames_path)


print(f"👁️ Interpupil Distance STD (MediaPipe): {std_dev}")


# main_pipeline.py

from facial_geometry_features import extract_facial_geometry_std

video_path = r"D:\DF\trial"
results = extract_facial_geometry_std(video_path)

print(f"🟤 Cheekbone_Height_STD: {results['cheekbone_std']}")
print(f"👃 Nose_Width_STD: {results['nose_width_std']}")
print(f"👃 Nose_Height_STD: {results['nose_height_std']}")
print(f"👄 Lip_Width_STD: {results['lip_width_std']}")
print(f"👄 Lip_Height_STD: {results['lip_height_std']}")


# main_pipeline.py

import os
from headpose_features import extract_headpose_dynamics


pose_results = extract_headpose_dynamics(video)

if not pose_results["valid"]:
    print(f"[!] Too few valid frames for headpose estimation in: {os.path.basename(video)}")
else:
   
    print(f"Yaw_STD_Vel: {pose_results['yaw_vel_std']}")
    print(f"Pitch_STD_Vel: {pose_results['pitch_vel_std']}")
    print(f"Roll_STD_Vel: {pose_results['roll_vel_std']}")
    print(f"Yaw_STD_Acc: {pose_results['yaw_acc_std']}")
    print(f"Pitch_STD_Acc: {pose_results['pitch_acc_std']}")
    print(f"Roll_STD_Acc: {pose_results['roll_acc_std']}")


from lipsync_score import LipSyncScoreExtractor


# Initialize lip sync module
lip_sync_extractor = LipSyncScoreExtractor(predictor_path)

score = lip_sync_extractor.process_video(video)
print(f"✅ LipSync_Score = {score}")


import pandas as pd

features = {}

# --- Store extracted features into dict ---
features["blinks"]=blinks 
features["skin_tone_var"] = variation_score
features["contrast_std"] = glcm_results['contrast_std']
features["correlation_std"] = glcm_results['correlation_std']
features["interpupil_std"] = std_dev

features["cheekbone_std"] = results['cheekbone_std']
features["nose_width_std"] = results['nose_width_std']
features["nose_height_std"] = results['nose_height_std']
features["lip_width_std"] = results['lip_width_std']
features["lip_height_std"] = results['lip_height_std']

if pose_results["valid"]:
    features["yaw_vel_std"] = pose_results["yaw_vel_std"]
    features["pitch_vel_std"] = pose_results["pitch_vel_std"]
    features["roll_vel_std"] = pose_results["roll_vel_std"]
    features["yaw_acc_std"] = pose_results["yaw_acc_std"]
    features["pitch_acc_std"] = pose_results["pitch_acc_std"]
    features["roll_acc_std"] = pose_results["roll_acc_std"]
else:
    # Default/fallback values if head pose is invalid
    features["yaw_vel_std"] = 0
    features["pitch_vel_std"] = 0
    features["roll_vel_std"] = 0
    features["yaw_acc_std"] = 0
    features["pitch_acc_std"] = 0
    features["roll_acc_std"] = 0

features["lipsync_score"] = score


# from sklearn.preprocessing import StandardScaler
# from sklearn.feature_selection import SelectKBest, f_classif

# # Convert dict to DataFrame for preprocessing
# temp_df = pd.DataFrame([features])
# X = temp_df.drop(columns=['Speaker_ID'], errors='ignore')  # In case you add this later
# prediction = model.predict(df)[0]
# y = [prediction]  # Use a dummy label, or your true label if available

# # Standardization
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Select all features
# selector = SelectKBest(score_func=f_classif, k='all')
# X_selected = selector.fit_transform(X_scaled, y)

# # Update features dict with selected standardized values
# selected_feature_names = X.columns[selector.get_support()]
# X_final = pd.DataFrame(X_selected, columns=selected_feature_names)

# # Overwrite `features` with processed values
# features = X_final.iloc[0].to_dict()


# # --- Convert to DataFrame ---
# df = pd.DataFrame([features])



import pandas as pd
import joblib

# Prepare feature DataFrame
df = pd.DataFrame([features])

# Load trained model
model = joblib.load(r"D:\DF\codesssssssssss\stacking_model_tuned.pkl")

# Predict class
prediction = model.predict(df)[0]
print(f"🎯 Predicted label: {'Real' if prediction == 0 else 'Fake'}")

# Predict probabilities
probabilities = model.predict_proba(df)[0]
real_prob = probabilities[0] * 100
fake_prob = probabilities[1] * 100

print(f"✅ Confidence: {real_prob:.2f}% Real | {fake_prob:.2f}% Fake")
