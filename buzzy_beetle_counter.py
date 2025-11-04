import cv2
import numpy as np
import pandas as pd
from pathlib import Path

data_folder = Path("video_data")

boundary_x_min = 550  

min_width = 20
max_width = 50
min_height = 20
max_height = 50

def count_blue_creatures(video_path, boundary_x_min):
    cap = cv2.VideoCapture(str(video_path))
    blue_lower = np.array([100, 150, 50])  
    blue_upper = np.array([140, 255, 255]) 
    
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
    
    count = 0
    
    tracked_objects = {}
    next_object_id = 0 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = back_sub.apply(frame)

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_frame, blue_lower, blue_upper)

        combined_mask = cv2.bitwise_and(mask, fg_mask)
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        current_frame_objects = {}  

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            center_x = x + w // 2
            center_y = y + h // 2

            if not (min_width <= w <= max_width and min_height <= h <= max_height):
                continue

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)  

            matched_id = None
            for object_id, (prev_center_x, prev_center_y) in tracked_objects.items():
                distance = np.sqrt((center_x - prev_center_x) ** 2 + (center_y - prev_center_y) ** 2)
                if distance < 50: 
                    matched_id = object_id
                    break

            if matched_id is None:
                matched_id = next_object_id
                next_object_id += 1

            current_frame_objects[matched_id] = (center_x, center_y)

            
            if matched_id in tracked_objects and tracked_objects[matched_id][0] > boundary_x_min and center_x <= boundary_x_min:
                count += 1
                print(f"Object {matched_id} crossed the boundary!")

                cv2.line(frame, (boundary_x_min, 0), (boundary_x_min, frame.shape[0]), (0, 255, 0), 2) 
                cv2.putText(frame, f"Crossing Detected!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow("Crossing Frame", frame)
                if cv2.waitKey(0) & 0xFF == ord('q'):  
                    cap.release()
                    cv2.destroyAllWindows()
                    return count

        tracked_objects = current_frame_objects

    cap.release()
    cv2.destroyAllWindows() 
    return count

video_counts = []
for i in range(1, 11):
    video_name = f"video_{i}.mp4"
    video_path = data_folder / video_name
    print(f"Processing {video_name}...")
    count = count_blue_creatures(video_path, boundary_x_min)
    video_counts.append({'video': video_name, 'count': count})

ground_truth = pd.read_csv(data_folder / "buzzy_beetle_count.csv")

results_df = pd.DataFrame(video_counts)
results_df = results_df.merge(ground_truth, on="video", suffixes=("_predicted", "_actual"))
results_df['error'] = abs(results_df['count_predicted'] - results_df['count_actual'])
mae = results_df['error'].mean()

results_df.to_csv(data_folder / "results.csv", index=False)

print(f"Results saved to 'results.csv'. MAE: {mae:.2f}")
