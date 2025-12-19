import cv2
import numpy as np
import os
import math


class TrafficSignDetection:
    def __init__(self, input_path, output_path, traffic_sign_images_path):
        self.INPUT_VIDEO_PATH = input_path # Path to the input video
        self.OUTPUT_VIDEO_PATH = output_path # Path to the output video
        self.TRAFFIC_SIGN_IMAGES_PATH = traffic_sign_images_path # Path to the traffic sign images
        self.MIN_CENTER_DISTANCE = 50 # Minimum distance between two centers of detected traffic signs
        self.CONTOUR_COLOR_RANGES = {
            "red_lv1": [(0, 50, 50), (10, 255, 255)],
            "red_lv2": [(140, 20, 20), (180, 255, 255)],
            "blue_lv1": [(100, 120, 50), (130, 255, 255)],
            "blue_lv2": [(90, 100, 100), (120, 255, 255)],
            "blue_lv3": [(120, 100, 100), (140, 255, 255)],
            "blue_lv4": [(80, 100, 50), (100, 255, 255)],
        } # HSV ranges for different colors of traffic signs


    ## function to preprocess image
    def preprocess_image(self, image, target_size=(64, 64)):
        resized_image = cv2.resize(image, target_size)
        if len(resized_image.shape) == 2:  # Grayscale
            resized_image = cv2.cvtColor(resized_image, cv2.COLOR_GRAY2BGR)
        return resized_image
    
    ## function to create mask
    def create_mask(self, hsv, range, kernel):
        color, (lower, upper) = range
        lower_bound = np.array(lower, dtype=np.uint8)
        upper_bound = np.array(upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        if color == "blue_lv1":
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask
    
    ## function to get shape
    def get_shape(self, contour):
        ## Detect triangle
        epsilon = 0.04 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) == 3:
            edges = [
                np.linalg.norm(approx[i][0] - approx[(i + 1) % 3][0]) for i in range(3)
            ]
            edges = sorted(edges)
            if edges[0] / edges[2] < 0.8:
                return None
            return "triangle"

        ## Detect circle
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return None
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        return "circle" if circularity > 0.8 else None

    ## function to find the best match traffic sign
    def template_matching(self, template_image, folder_path):
        max_score = -1
        template_image = cv2.resize(template_image, (64, 64))
        best_match_filename = None
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if not os.path.isfile(file_path):
                continue

            candidate_image = cv2.imread(file_path)
            candidate_image = self.preprocess_image(candidate_image)
            result = cv2.matchTemplate(
                candidate_image, template_image, cv2.TM_CCOEFF_NORMED
            )
            _, max_val, _, _ = cv2.minMaxLoc(result)

            if max_val > max_score:
                max_score = max_val
                best_match_filename = os.path.splitext(filename)[0]

        return best_match_filename, max_score

    ## function to detect circle sign
    def detect_circle_sign(self, frame, center, radius, folder_path, detected_centers):
        center_x, center_y = center

        # Check if this center is too close to the detected centers
        if any(
            math.hypot(center_x - cx, center_y - cy) < self.MIN_CENTER_DISTANCE
            for cx, cy in detected_centers
        ):
            return

        # Add the new center to the detected centers
        detected_centers.append((center_x, center_y))

        side_length = int(2 * radius)
        padding = 2
        top_left = (
            max(0, center_x - side_length // 2 - padding),
            max(0, center_y - side_length // 2 - padding),
        )
        bottom_right = (
            min(frame.shape[1], center_x + side_length // 2 + padding),
            min(frame.shape[0], center_y + side_length // 2 + padding),
        )

        x1, y1 = top_left
        x2, y2 = bottom_right
        cropped_contour = frame[y1:y2, x1:x2]

        # Compare with the traffic sign library
        if cropped_contour.size > 0:
            processed_image = self.preprocess_image(cropped_contour)
            best_match_filename, max_score = self.template_matching(
                processed_image, folder_path
            )

            # Draw bounding box and label
            label = (
                f"{best_match_filename} ({max_score:.2f})"
                if best_match_filename
                else "Unknown"
            )
            self.draw_label(frame, label, top_left, bottom_right)


    ## function to detect triangle sign
    def detect_triangle_sign(self, cropped_frame, contour, folder_path, detected_centers):
        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        x, y, w, h = cv2.boundingRect(approx)
        center_x, center_y = int(x + w / 2), int(y + h / 2)

        # Check if this center is too close to the detected centers
        if any(
            math.hypot(center_x - cx, center_y - cy) < self.MIN_CENTER_DISTANCE
            for cx, cy in detected_centers
        ):
            return

        detected_centers.append((center_x, center_y))
        padding = 0
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(cropped_frame.shape[1], x + w + padding)
        y2 = min(cropped_frame.shape[0], y + h + padding)

        cropped_rectangle = cropped_frame[y1:y2, x1:x2]

        # Compare with the traffic sign library
        if cropped_rectangle.size > 0:
            processed_image = self.preprocess_image(cropped_rectangle)
            best_match_filename, max_score = self.template_matching(
                processed_image, folder_path
            )

            # Draw bounding box and label
            label = (
                f"{best_match_filename} ({max_score:.2f})"
                if best_match_filename
                else "Unknown"
            )
            self.draw_label(cropped_frame, label, (x1, y1), (x2, y2))

    ## function to put student info into the frame
    def put_student_info(self, frame):
        cv2.putText(
            frame,
            "52200198_52200167", ## student info
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            1,
        )

    ## function to draw label
    def draw_label(self, frame, label, top_left, bottom_right):
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (top_left[0], top_left[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    ## function to process frame
    def process_frame(self, frame, folder_path):
        detected_centers = []
        ellip_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        kernel = np.ones((3, 3), np.uint8)

        frame = cv2.resize(frame, (1280, 720))
        height, width, _ = frame.shape
        cropped_frame = frame[: 2 * height // 3, :]  # Just use the top 2/3 of the frame

        hsv = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2HSV)
        hsv_smoothed = cv2.morphologyEx(hsv, cv2.MORPH_OPEN, kernel, iterations=2)

        for range in self.CONTOUR_COLOR_RANGES.items():
            mask = self.create_mask(hsv_smoothed, range, ellip_kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 1000:  # Ignore small contours
                    continue

                shape = self.get_shape(contour)

                if shape == "circle":
                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    center_x, center_y = int(x), int(y)


                    if 10 <= radius <= 50:  # Ignore small or large circles
                        self.detect_circle_sign(
                            cropped_frame, (center_x, center_y), radius, folder_path, detected_centers
                        )

                elif shape == "triangle":
                    self.detect_triangle_sign(
                        cropped_frame, contour, folder_path, detected_centers
                    )

        # put the processed frame back to the original frame
        frame[: 2 * height // 3, :] = cropped_frame
        self.put_student_info(frame)
        return frame

    ## function to process video
    def process_video(self):
        cap = cv2.VideoCapture(self.INPUT_VIDEO_PATH)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = self.process_frame(frame, self.TRAFFIC_SIGN_IMAGES_PATH)

            # out.write(cv2.resize(frame, (width, height)))

            cv2.imshow("Processed Video", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        out.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    input_path = "video2.mp4"
    output_path = "processed_" + input_path
    traffic_sign_images_path = "traffic-sign-images"

    traffic_sign_detect = TrafficSignDetection(
        input_path, output_path, traffic_sign_images_path
    )
    traffic_sign_detect.process_video()
