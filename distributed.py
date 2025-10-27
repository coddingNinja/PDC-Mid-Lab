import os
import cv2
import time
import multiprocessing as mp

input_dir = "pictures_dataset"
output_dir = "output_task_3_parallel"

os.makedirs(output_dir, exist_ok=True)

def add_watermark(image, text):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale, thickness = 0.6, 2
    color = (255, 255, 255)
    (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = image.shape[1] - w - 10, image.shape[0] - 10
    overlay = image.copy()
    cv2.putText(overlay, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
    return image

def process_images(node_id, task_list, output_dir, q):
    start = time.time()
    for img_path, out_path in task_list:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        img = add_watermark(img, "My Dataset")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, img)
    end = time.time()
    elapsed = end - start
    q.put((node_id, len(task_list), elapsed))

def main():
    all_images = []
    for folder in os.listdir(input_dir):
        input_subdir = os.path.join(input_dir, folder)
        output_subdir = os.path.join(output_dir, folder)
        if os.path.isdir(input_subdir):
            for filename in os.listdir(input_subdir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    all_images.append((
                        os.path.join(input_subdir, filename),
                        os.path.join(output_subdir, filename)
                    ))

    mid = len(all_images) // 2
    node1_images = all_images[:mid]
    node2_images = all_images[mid:]

    q = mp.Queue()

    p1 = mp.Process(target=process_images, args=(1, node1_images, output_dir, q))
    p2 = mp.Process(target=process_images, args=(2, node2_images, output_dir, q))

    start_total = time.time()
    p1.start(); p2.start()
    p1.join(); p2.join()
    end_total = time.time()

    results = [q.get() for _ in range(2)]

    for node_id, count, t in results:
        print(f"Node {node_id} processed {count} images in {t:.2f}s")

    total_time = end_total - start_total
    print(f"Total distributed time: {total_time:.2f}s")

    sequential_time = 18.24 
    efficiency = sequential_time / total_time
    print(f"Efficiency: {efficiency:.2f}x over sequential")

if __name__ == "__main__":
    main()
