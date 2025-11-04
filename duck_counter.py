import sys
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

def load_image(path):
    image_bgr = cv2.imread(path)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

def crop_to_center(image, crop_factor=0.6, height_reduction=0.185):
    height, width = image.shape[:2]
    new_height = int(height * (0.7 - height_reduction))
    new_width = int(width * crop_factor)

    start_x = (width - new_width) // 2
    start_y = (height - new_height) // 2

    start_x = max(0, start_x - 22)
    start_y = max(0, start_x + 82)
    cropped_image = image[start_y:start_y + new_height, start_x:start_x + new_width]

    return cropped_image

def apply_strong_blur(image, kernel_size=(15, 15)):
    return cv2.GaussianBlur(image, kernel_size, 0)

def detect_edges(blurred_image, threshold1=30, threshold2=100):
    gray = cv2.cvtColor(blurred_image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1, threshold2)
    return edges

def process_edges_with_dilation(edges):
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated_edges = cv2.dilate(edges, kernel_dilate, iterations=3)

    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded_edges = cv2.erode(dilated_edges, kernel_erode, iterations=6)
    final_edges = cv2.dilate(eroded_edges, kernel_erode, iterations=1)
    return final_edges

def remove_edge_touching_contours(contours, image_shape):
    height, width = image_shape
    filtered_contours = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x > 0 and y > 0 and (x + w) < width and (y + h) < height:
            filtered_contours.append(contour)
    
    return filtered_contours

def count_ducks_via_adaptive_contours(processed_edges, cropped_image_shape):
    contours, _ = cv2.findContours(processed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    size_filtered_contours = remove_edge_touching_contours(contours, cropped_image_shape[:2])

    image_area = cropped_image_shape[0] * cropped_image_shape[1]
    min_area = 0.003 * image_area
    max_area = 0.05 * image_area

    size_filtered_contours = [contour for contour in size_filtered_contours if min_area <= cv2.contourArea(contour) <= max_area]

    if size_filtered_contours:
        avg_area = np.mean([cv2.contourArea(contour) for contour in size_filtered_contours])
        final_filtered_contours = [contour for contour in size_filtered_contours if 0.6 * avg_area <= cv2.contourArea(contour) <= 1.4 * avg_area]
    else:
        final_filtered_contours = []

    return len(final_filtered_contours)

def main(dataset_folder):
    true_counts = pd.read_csv(f'{dataset_folder}/duck_count.csv')
    true_counts.set_index('picture', inplace=True)

    detected_counts = []

    for i in range(1, 11):
        img_path = f'{dataset_folder}/picture_{i}.jpg'
        img = load_image(img_path)
        cropped_img = crop_to_center(img)
        blurred_image = apply_strong_blur(cropped_img)
        edges = detect_edges(blurred_image)
        dilated_edges = process_edges_with_dilation(edges)
        duck_count = count_ducks_via_adaptive_contours(dilated_edges, cropped_img.shape)
        detected_counts.append(duck_count)

    true_values = true_counts['ducks'].tolist()
    mae = mean_absolute_error(true_values, detected_counts)
    print(f"{mae}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python script.py <dataset_folder>")
    main(sys.argv[1])