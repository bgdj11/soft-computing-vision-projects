import sys
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def binarize_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.bitwise_not(binary) # invertovanje
    return binary

def count_ducks_with_hierarchy(binary_image, min_area=900, max_area=6000, adjust_area=False, retry_if_zero=True):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    processed_image = cv2.erode(binary_image, kernel, iterations=1)
    processed_image = cv2.dilate(processed_image, kernel_2, iterations=3)

    contours, hierarchy = cv2.findContours(processed_image, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    
    duck_count = 0
    detected_contours = []

    height, width = binary_image.shape
    roi_x_start, roi_y_start = width // 4, height // 4
    roi_x_end, roi_y_end = 3 * width // 4, 3 * height // 4

    if adjust_area:
        min_area = min_area // 2

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        
        if (min_area < area < max_area and
            roi_x_start < x < roi_x_end and
            roi_y_start < y < roi_y_end and
            hierarchy[0][i][3] == -1): #proverava da li je kontura na vrhi hijerarhije, tj da nije neka unutrasnja kontura u okviru vece ?
            duck_count += 1
            detected_contours.append(contour)

    if duck_count == 0 and retry_if_zero:
        kernel_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
        processed_image = cv2.dilate(processed_image, kernel_3, iterations=6)
        processed_image = cv2.erode(processed_image, kernel, iterations=23)
        duck_count, detected_contours, _ = count_ducks_with_hierarchy(
            processed_image, min_area, max_area * 2, adjust_area=True, retry_if_zero=False
        )
        
        if duck_count > 1:
            avg_area = np.mean([cv2.contourArea(cnt) for cnt in detected_contours])
            detected_contours = [cnt for cnt in detected_contours if 0.5 * avg_area < cv2.contourArea(cnt) < 1.5 * avg_area]
            duck_count = len(detected_contours)

    return duck_count, detected_contours, processed_image

def main(dataset_folder):
    true_counts = pd.read_csv(f'{dataset_folder}/duck_count.csv')
    true_counts.set_index('picture', inplace=True)

    detected_counts = []

    for i in range(1, 11):
        img_path = f'{dataset_folder}/picture_{i}.jpg'
        img = load_image(img_path)
        binary_image = binarize_image(img)
        duck_count, detected_contours, processed_image = count_ducks_with_hierarchy(binary_image)
        detected_counts.append(duck_count)

    true_values = true_counts['ducks'].tolist()
    mae = mean_absolute_error(true_values, detected_counts)
    print(f"{mae}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python script.py <dataset_folder>")
    main(sys.argv[1])
