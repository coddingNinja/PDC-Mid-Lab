import os
import cv2
import time

input_dir = "pictures_dataset"
output_dir = "output_seq"

os.makedirs(output_dir, exist_ok=True)

def add_watermark(image, text="Mid Lab"):
    """Add watermark text to the image using OpenCV."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    color = (255, 255, 255)  

    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x = image.shape[1] - text_width - 10
    y = image.shape[0] - 10

    overlay = image.copy()
    cv2.putText(overlay, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    return image

def process_images_sequentially():
    start_time = time.time()

    for folder in os.listdir(input_dir):
        input_subdir = os.path.join(input_dir, folder)
        output_subdir = os.path.join(output_dir, folder)
        os.makedirs(output_subdir, exist_ok=True)

        if os.path.isdir(input_subdir):
            for filename in os.listdir(input_subdir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(input_subdir, filename)
                    out_path = os.path.join(output_subdir, filename)

                    try:
                        img = cv2.imread(img_path)
                        if img is None:
                            print(f"Error: Unable to read {img_path}")
                            continue
                        img_resized = cv2.resize(img, (128, 128))

                        img_watermarked = add_watermark(img_resized, text="My Dataset")

                        cv2.imwrite(out_path, img_watermarked)

                    except Exception as e:
                        print(f"Error processing {filename}: {e}")

    end_time = time.time()
    print(f"Sequential Processing Time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    process_images_sequentially()
