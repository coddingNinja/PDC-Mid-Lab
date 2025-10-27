import os
import cv2
import time
from concurrent.futures import ProcessPoolExecutor, as_completed



input_dir = "pictures_dataset"
output_dir = "output_parallel"



def add_watermark(image, text):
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

def process_single_img(path):
    imput_path,output_path=path

    img=cv2.imread(imput_path)
    if img is None:
        print("error processing img")
        return
    resized=cv2.resize(img,(128,128)) 
    watermark=add_watermark(resized,"my dataset")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, watermark)


def parallel_task(number_of_threads):
    image_tasks = []
    for folder in os.listdir(input_dir):
        input_subdir = os.path.join(input_dir, folder)
        output_subdir = os.path.join(output_dir, folder)
        os.makedirs(output_subdir, exist_ok=True)

        if os.path.isdir(input_subdir):
            for filename in os.listdir(input_subdir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(input_subdir, filename)
                    out_path = os.path.join(output_subdir, filename)
                    image_tasks.append((img_path, out_path))

    start_time = time.time()
    with ProcessPoolExecutor(max_workers=number_of_threads) as executor:
        futures = [executor.submit(process_single_img, args) for args in image_tasks]
        for _ in as_completed(futures):
            pass 

    end_time = time.time()
    total_time = end_time - start_time
    return total_time

def main():
    workers_list = [1, 2, 4, 8]
    times = []

    print("Processing images in parallel...\n")

    for n in workers_list:
        print(f"Running with {n} workers...")
        t = parallel_task(n)
        times.append(t)
        print(f"Time with {n} workers: {t:.2f} seconds\n")
    base_time = times[0]
    print("\nWorkers | Time (s) | Speedup")
    print("-------- | -------- | -------")
    for n, t in zip(workers_list, times):
        speedup = base_time / t
        print(f"{n:<8} | {t:<8.2f} | {speedup:.2f}x")


if __name__ == "__main__":
    main()